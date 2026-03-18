#!/usr/bin/env bash
# run.sh — Reproduce the AutoInt MovieLens-1M experiment (paper Table 2).
#
# Paper target (avg over 10 runs): AUC 0.8258, Logloss 0.4092
# Hyperparameters follow the upstream movielens config:
#   field_size=7, blocks=3, heads=2, block_shape=[64,64,64],
#   dropout_keep_prob=[0.6,0.9], epoch=50, batch_size=1024

set -euo pipefail
cd "$(dirname "$0")"

echo "=== Step 1: Preprocess MovieLens-1M ==="
python preprocess.py

echo ""
echo "=== Step 2: Train & Evaluate AutoInt ==="
python -m autoint.train \
    --data_path data \
    --blocks 3 --heads 2 --block_shape "64,64,64" \
    --is_save --has_residual \
    --save_path ./models/movielens/ \
    --field_size 7 \
    --dropout_keep_prob "0.6,0.9" \
    --epoch 50 --batch_size 1024 \
    --run_times 10
