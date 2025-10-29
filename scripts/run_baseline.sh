#!/usr/bin/env bash
MODE=oracle
DATASET=conll2003
MODEL=distilbert-base-uncased
OUTPUT=outputs
EPOCHS=3
BATCH=16
TASK_SPLITS=2

while [[ "$#" -gt 0 ]]; do
  key="$1"; shift
  case $key in
    --mode) MODE="$1"; shift ;;
    --dataset) DATASET="$1"; shift ;;
    --model_name_or_path) MODEL="$1"; shift ;;
    --output_dir) OUTPUT="$1"; shift ;;
    --epochs) EPOCHS="$1"; shift ;;
    --batch_size) BATCH="$1"; shift ;;
    --task_splits) TASK_SPLITS="$1"; shift ;;
    *) echo "Unknown arg $key" ;;
  esac
done

python src/train_baseline.py --mode $MODE --dataset $DATASET --model_name_or_path $MODEL --output_dir $OUTPUT --epochs $EPOCHS --batch_size $BATCH --task_splits $TASK_SPLITS
