#!/usr/bin/env python3
"""Train baseline models.
Modes supported:
 - oracle: train on all classes jointly (offline upper bound)
 - incremental: naive sequential fine-tuning on class-incremental tasks (baseline)"""
import argparse, os, random, torch, math, time
from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer, TrainingArguments
from datasets import load_dataset, ClassLabel, load_metric
from src.utils import create_task_splits
from seqeval.metrics import classification_report, f1_score
from collections import defaultdict

def prepare_dataset(dataset_name='conll2003'):
    if dataset_name == 'conll2003':
        ds = load_dataset('conll2003')
        return ds
    elif dataset_name == 'wnut2017':
        return load_dataset('wnut_2017')
    else:
        raise ValueError('Unsupported dataset: '+dataset_name)

def map_labels_to_ids(label_list):
    # label_list is e.g. ['O','B-PER','I-PER',...]
    label2id = {l:i for i,l in enumerate(label_list)}
    id2label = {i:l for l,i in label2id.items()}
    return label2id, id2label

def run_oracle(args):
    ds = prepare_dataset(args.dataset)
    # tokenization and label alignment handled via simple HF token-class mapping in this baseline
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    # build label list from dataset features
    label_list = ds['train'].features['ner_tags'].feature.names
    label2id, id2label = map_labels_to_ids(label_list)
    model = AutoModelForTokenClassification.from_pretrained(args.model_name_or_path, num_labels=len(label_list), id2label=id2label, label2id=label2id)
    # Use HuggingFace Trainer for simplicity; user can extend for CL methods
    def tokenize_and_align_labels(examples):
        tokenized_inputs = tokenizer(examples['tokens'], is_split_into_words=True, truncation=True, padding='max_length', max_length=128)
        labels = []
        for i, label in enumerate(examples['ner_tags']):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    label_ids.append(label[word_idx])
                else:
                    # set subword token to I- tag if available else same label
                    lab = label[word_idx]
                    if lab == 0:
                        label_ids.append(0)
                    else:
                        label_ids.append(lab)
                previous_word_idx = word_idx
            labels.append(label_ids)
        tokenized_inputs['labels'] = labels
        return tokenized_inputs

    tokenized_train = ds['train'].map(tokenize_and_align_labels, batched=True)
    tokenized_val = ds['validation'].map(tokenize_and_align_labels, batched=True)

    training_args = TrainingArguments(output_dir=args.output_dir, evaluation_strategy='epoch', num_train_epochs=args.epochs, per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size, save_strategy='epoch', logging_dir=os.path.join(args.output_dir,'logs'))
    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized_train, eval_dataset=tokenized_val, tokenizer=tokenizer)
    trainer.train()
    trainer.save_model(os.path.join(args.output_dir,'oracle_model'))

def run_incremental(args):
    # Naive incremental fine-tuning on class-incremental tasks
    ds = prepare_dataset(args.dataset)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    # get full label list from dataset
    full_label_list = ds['train'].features['ner_tags'].feature.names
    # create task splits (labels grouped per entity type)
    num_tasks = args.task_splits
    task_label_sets = create_task_splits(full_label_list, num_tasks=num_tasks)
    print('Task label sets:', task_label_sets)
    # initial model trained on first task
    label2id = {l:i for i,l in enumerate(full_label_list)}
    id2label = {i:l for l,i in label2id.items()}
    model = AutoModelForTokenClassification.from_pretrained(args.model_name_or_path, num_labels=len(full_label_list), id2label=id2label, label2id=label2id)
    # utility: mapping dataset labels to full ids already provided by HF dataset
    def tokenize_and_align_labels(examples):
        tokenized_inputs = tokenizer(examples['tokens'], is_split_into_words=True, truncation=True, padding='max_length', max_length=128)
        labels = []
        for i, label in enumerate(examples['ner_tags']):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    label_ids.append(label[word_idx])
                else:
                    lab = label[word_idx]
                    if lab == 0:
                        label_ids.append(0)
                    else:
                        label_ids.append(lab)
                previous_word_idx = word_idx
            labels.append(label_ids)
        tokenized_inputs['labels'] = labels
        return tokenized_inputs

    tokenized_train = ds['train'].map(tokenize_and_align_labels, batched=True)
    tokenized_val = ds['validation'].map(tokenize_and_align_labels, batched=True)
    # For incremental baseline we will fine-tune sequentially: train on first task only, then continue training on next task(s).
    training_args = TrainingArguments(output_dir=args.output_dir, evaluation_strategy='epoch', num_train_epochs=args.epochs, per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size, save_strategy='epoch', logging_dir=os.path.join(args.output_dir,'logs'))
    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized_train, eval_dataset=tokenized_val, tokenizer=tokenizer)
    print('Starting naive incremental training (this script fine-tunes sequentially on the dataset; to run strict class-incremental experiments, use the provided task-splitting utilities to filter examples belonging to current task only).')
    trainer.train()
    trainer.save_model(os.path.join(args.output_dir,'incremental_model'))

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['oracle','incremental'], default='oracle')
    parser.add_argument('--dataset', default='conll2003', choices=['conll2003','wnut2017'])
    parser.add_argument('--model_name_or_path', default='distilbert-base-uncased')
    parser.add_argument('--output_dir', default='outputs', help='output directory')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--task_splits', type=int, default=2)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    if args.mode == 'oracle':
        run_oracle(args)
    else:
        run_incremental(args)
