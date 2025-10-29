#!/usr/bin/env python3
"""Download public datasets (CoNLL-2003, WNUT-17) using HuggingFace `datasets` library."""
import argparse, os
from datasets import load_dataset

def save_conll(dataset, split, outpath):
    # Save as simple CONLL-like .txt
    os.makedirs(outpath, exist_ok=True)
    with open(os.path.join(outpath, f"{split}.txt"), 'w', encoding='utf8') as fw:
        for item in dataset:
            tokens = item['tokens']
            tags = item.get('ner_tags_str', item.get('ner_tags', None))
            if isinstance(tags, list):
                # if tags are integers, skip (caller should map)
                tags = [str(t) for t in tags]
            for t, tag in zip(tokens, tags):
                fw.write(f"{t} {tag}\n")
            fw.write("\n")

def main(out_dir):
    print('Downloading CoNLL-2003...')
    conll = load_dataset('conll2003')
    # convert ner_tags int to string labels using features mapping
    label_list = conll['train'].features['ner_tags'].feature.names
    for split in ['train','validation','test']:
        ds = conll[split]
        # produce tokens + label strings
        def map_labels(example):
            example['ner_tags_str'] = [label_list[i] for i in example['ner_tags']]
            return example
        ds2 = ds.map(map_labels)
        save_conll(ds2, split, os.path.join(out_dir, 'conll2003'))

    print('Downloading WNUT-17 (small) ...')
    try:
        wnut = load_dataset('wnut_2017')
        for split in ['train','validation','test']:
            ds = wnut[split]
            # wnut uses 'ner_tags' as strings already in some versions; handle gracefully
            def ensure_str(example):
                if 'ner_tags' in example and isinstance(example['ner_tags'][0], int):
                    label_list = ds.features['ner_tags'].feature.names
                    example['ner_tags_str'] = [label_list[i] for i in example['ner_tags']]
                else:
                    example['ner_tags_str'] = example.get('ner_tags', [])
                return example
            ds2 = ds.map(ensure_str)
            save_conll(ds2, split, os.path.join(out_dir, 'wnut2017'))
    except Exception as e:
        print('WNUT download failed:', e)
        print('You can manually download WNUT and place it under data/wnut2017')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', default='data', help='Output directory to store datasets')
    args = parser.parse_args()
    main(args.out_dir)
