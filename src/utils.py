import os, json, random
from typing import List, Tuple, Dict

def create_task_splits(label_list, num_tasks=2):
    """Partition label_list (B- and I- labels grouped by entity type) into num_tasks buckets.
    Example: label_list = ['B-PER','I-PER','B-ORG','I-ORG','B-LOC','I-LOC','B-MISC','I-MISC']"""
    # extract entity types
    types = sorted(set([lab.split('-',1)[1] if '-' in lab else lab for lab in label_list if lab != 'O']))
    # round-robin or chunk
    chunks = [[] for _ in range(num_tasks)]
    for i,t in enumerate(types):
        chunks[i % num_tasks].append(t)
    # rebuild labels for each chunk
    task_labels = []
    for ch in chunks:
        labs = ['O']
        for t in ch:
            labs += [f'B-{t}', f'I-{t}']
        task_labels.append(labs)
    return task_labels

def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path,'w',encoding='utf8') as f:
        json.dump(obj,f,indent=2)
