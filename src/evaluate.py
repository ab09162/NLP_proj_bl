#!/usr/bin/env python3
"""Evaluation utilities for token-classification NER outputs."""
import argparse, os, json
from seqeval.metrics import classification_report, f1_score
from transformers import AutoTokenizer, AutoModelForTokenClassification
from datasets import load_dataset
from collections import defaultdict

def align_predictions(predictions, label_ids, id2label):
    preds = predictions.argmax(-1)
    batch_size, seq_len = preds.shape
    out_labels = []
    out_preds = []
    for i in range(batch_size):
        example_labels = []
        example_preds = []
        for j in range(seq_len):
            if label_ids[i,j] != -100:
                example_labels.append(id2label[label_ids[i,j]])
                example_preds.append(id2label[preds[i,j]])
        out_labels.append(example_labels)
        out_preds.append(example_preds)
    return out_preds, out_labels

def evaluate_model(model_dir, dataset='conll2003'):
    ds = load_dataset(dataset)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir)
    id2label = model.config.id2label
    # use validation split for evaluation by default
    split = 'validation' if 'validation' in ds else 'dev'
    ds_split = ds[split]
    # tokenize and run predictions in batches
    texts = ds_split['tokens']
    true_labels = ds_split['ner_tags']
    # build predictions in batches (simple, may be slow)
    preds = []
    golds = []
    for i in range(len(texts)):
        tokens = texts[i]
        inputs = tokenizer(tokens, is_split_into_words=True, return_tensors='pt', truncation=True, padding=True)
        outputs = model(**inputs)
        logits = outputs.logits.detach().numpy()
        # naive: take argmax per token and map (this will not perfectly align due to subwords; HF Trainer is recommended)
    print('Evaluation script placeholder. Use `src/train_baseline.py` with Trainer to produce proper evaluation logs (Trainer produces eval metrics).')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', required=True)
    parser.add_argument('--dataset', default='conll2003')
    args = parser.parse_args()
    evaluate_model(args.model_dir, args.dataset)
