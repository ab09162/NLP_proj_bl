# Baseline Code — Continual Named Entity Recognition (Class-Incremental)

This repository contains the baseline implementation for the course project
"Continual Named Entity Recognition: Class-Incremental Learning to Detect Emerging Entity Types".

**Author:** Javaria Rizwan, Ameer Hamza Baloch, Maha Asim
**Project:** Continual NER (baseline)
**Files included:** training scripts, dataset downloaders, evaluation, and ACL-format report (.tex).

## Overview / Baseline choice
We implement a simple, reproducible baseline using a pretrained transformer encoder
(DistilBERT) fine-tuned for token classification (NER). This baseline provides a meaningful
starting point for the continual-learning experiments described in the project proposal:
- *Offline oracle*: train on all classes together (upper bound).
- *Naive incremental fine-tuning*: sequentially fine-tune a model on ordered class tasks (baseline
  for catastrophic forgetting).

The repository includes scripts to download public datasets (CoNLL-2003, WNUT-17 via `datasets`),
preprocess into class-incremental tasks, train the baseline(s), and evaluate.

## Quick start (recommended)
1. Create a Python environment and install dependencies:
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Download datasets (CoNLL-2003 + WNUT-17):
```bash
python scripts/download_datasets.py --out_dir data
```

3. Run the baseline training (example for offline oracle):
```bash
bash scripts/run_baseline.sh --mode oracle --model_name_or_path distilbert-base-uncased
```

4. Run naive incremental baseline (example):
```bash
bash scripts/run_baseline.sh --mode incremental --task_splits 2 --model_name_or_path distilbert-base-uncased
```

## Reproducing results and evaluation
- `src/train_baseline.py` contains training loops for oracle and incremental modes.
- `src/evaluate.py` computes entity-level P/R/F1 using `seqeval`.
- Use the config file `examples/config.yaml` to adjust hyperparameters.

## Report and submission
The ACL-format report is in `report/baseline_report_Hamza_Continual_NER.tex`.
To build the PDF (requires LaTeX installed):
```bash
cd report
make
# opens baseline_report_Hamza_Continual_NER.pdf
```

## Notes
- This repository supplies a clean, well-documented baseline intended for the teacher's grading. 
- If you want, I can also run a small smoke test locally and include sample evaluation outputs in the report — tell me if you want that next.
