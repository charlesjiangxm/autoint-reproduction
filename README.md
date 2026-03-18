# AutoInt — PyTorch Reproduction (MovieLens-1M)

A modern **PyTorch** reproduction of the AutoInt paper:

> *Song et al., "AutoInt: Automatic Feature Interaction Learning via Self-Attentive Neural Networks", CIKM 2019.*
> [arXiv:1810.11921](https://arxiv.org/abs/1810.11921)

This project faithfully reimplements the AutoInt model and replicates the MovieLens-1M CTR prediction experiment from Table 2 of the paper, using the same hyperparameters and preprocessing as the [upstream TensorFlow 1.x reference code](https://github.com/DeepGraphLearning/RecommenderSystems/tree/master/featureRec).

---

## Results

### Per-Run Test Metrics (10 runs)

| Run | AUC    | Logloss |
|-----|--------|---------|
| 1   | 0.8386 | 0.3856  |
| 2   | 0.8390 | 0.3846  |
| 3   | 0.8353 | 0.3880  |
| 4   | 0.8387 | 0.3857  |
| 5   | 0.8367 | 0.3867  |
| 6   | 0.8383 | 0.3858  |
| 7   | 0.8392 | 0.3864  |
| 8   | 0.8401 | 0.3836  |
| 9   | 0.8399 | 0.3841  |
| 10  | 0.8344 | 0.3888  |

### Aggregate Comparison

| Metric       | Ours (PyTorch)       | Paper (TF 1.x) | Δ        |
|-------------|----------------------|-----------------|----------|
| **AUC**     | **0.8380 ± 0.0018** | 0.8258          | **+0.0122** |
| **Logloss** | **0.3859 ± 0.0015** | 0.4092          | **−0.0233** |

Our PyTorch reproduction **exceeds** the paper's reported metrics on both AUC (+1.5%) and Logloss (−5.7% relative), likely due to differences in PyTorch vs TF 1.x optimizer behavior, weight initialization, and numerical precision.

---

## Project Structure

```
.
├── README.md                # This file
├── requirements.txt         # Python dependencies
├── run.sh                   # One-command full reproduction script
├── preprocess.py            # MovieLens-1M download & feature engineering
├── autoint/
│   ├── __init__.py
│   ├── model.py             # AutoInt model (multi-head self-attention + residual)
│   ├── dataset.py           # PyTorch Dataset for preprocessed arrays
│   └── train.py             # Training loop, evaluation, CLI entry point
├── data/                    # Auto-created by preprocess.py
│   ├── ratings.dat          # Raw ML-1M files
│   ├── movies.dat
│   ├── users.dat
│   ├── train_*.npy          # Preprocessed train/valid/test splits
│   ├── valid_*.npy
│   ├── test_*.npy
│   └── feature_size.npy
└── models/                  # Saved model checkpoints
    └── movielens/
        ├── 1/best.pt
        ├── ...
        └── 10/best.pt
```

### Key Files

| File | Description |
|------|-------------|
| `preprocess.py` | Downloads MovieLens-1M, engineers 7 feature fields (Gender, Age, Occupation, Zipcode, ReleaseYear, Timestamp, Genre), binarizes labels (rating > 3 → positive, < 3 → negative, == 3 → dropped), and splits 80/10/10 into `.npy` arrays. Faithfully mirrors the [upstream preprocessing](https://github.com/DeepGraphLearning/RecommenderSystems/blob/master/featureRec/movielens/data/preprocess.py). |
| `autoint/model.py` | PyTorch `AutoInt` model with `MultiHeadSelfAttention` interacting layers. Supports multi-value fields (genres with variable-length lists), residual connections, LayerNorm, and configurable attention/embedding dropout. Architecture matches the upstream TF implementation exactly. |
| `autoint/dataset.py` | Lightweight `torch.utils.data.Dataset` that loads the preprocessed `.npy` arrays and returns `(feat_index, feat_value, genre_index, genre_value, label)` tuples. |
| `autoint/train.py` | Full training pipeline: argument parsing, seed control, per-epoch training + validation, early stopping (patience=5 on validation logloss), best-model checkpointing, test evaluation, and multi-run aggregation with mean ± std. |
| `run.sh` | Convenience script that runs preprocessing then training with the paper's exact hyperparameters. |

---

## Quick Start

### Prerequisites

- Python ≥ 3.9
- CUDA-capable GPU (recommended; CPU also works but much slower)

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Full reproduction (one command)

```bash
bash run.sh
```

This will:
1. Download MovieLens-1M (~6 MB) and preprocess it into `data/`
2. Train AutoInt for 10 runs × 50 epochs (with early stopping) using paper hyperparameters
3. Print per-run and aggregate test AUC / Logloss

**Expected runtime:** ~30 minutes on a modern GPU (RTX 4080), ~4 sec/epoch.

### 3. Step-by-step usage

```bash
# Step 1: Preprocess (only needed once)
python preprocess.py

# Step 2: Train with paper defaults
python -m autoint.train \
    --data_path data \
    --blocks 3 --heads 2 --block_shape "64,64,64" \
    --is_save --has_residual \
    --save_path ./models/movielens/ \
    --field_size 7 \
    --dropout_keep_prob "0.6,0.9" \
    --epoch 50 --batch_size 1024 \
    --run_times 10
```

### 4. Quick smoke test (2 epochs, 1 run)

```bash
python -m autoint.train --data_path data --epoch 2 --run_times 1
```

---

## Training Configuration

All hyperparameters match the upstream reference (Table 2 / `do.sh`):

| Parameter | Value | Description |
|-----------|-------|-------------|
| `embedding_size` | 16 | Feature embedding dimension |
| `blocks` | 3 | Number of interacting (self-attention) layers |
| `heads` | 2 | Attention heads per layer |
| `block_shape` | [64, 64, 64] | Hidden units per layer (per-head dim = 32 = paper's d′) |
| `has_residual` | True | Residual connections in attention |
| `dropout_keep_prob` | [0.6, 0.9] | Attention keep=0.6 (drop=0.4), embedding keep=0.9 (drop=0.1) |
| `batch_size` | 1024 | Mini-batch size |
| `epoch` | 50 | Maximum training epochs |
| `learning_rate` | 0.001 | Adam optimizer learning rate |
| `run_times` | 10 | Number of independent runs for averaging |
| Early stopping | patience=5 | Stop if validation logloss doesn't improve for 5 epochs |

---

## Model Architecture

```
Input features (7 fields)
    │
    ▼
Embedding Layer (shared, dim=16)
    │
    ├── Single-value fields (6): embed[index] × value
    └── Multi-value field (Genre, 6 slots): sum-pool masked embeddings / count
    │
    ▼
Concatenate → (batch, 7, 16)
    │
    ▼
Embedding Dropout (p=0.1)
    │
    ▼
┌─ Interacting Layer 1 (64 units, 2 heads) ─┐
│   Q, K, V = Linear+ReLU(input)             │
│   Attention = softmax(QKᵀ/√d) · V          │
│   Residual = Linear+ReLU(input)             │
│   Output = LayerNorm(ReLU(Attn + Residual)) │
└─────────────────────────────────────────────┘
    │
    ▼
┌─ Interacting Layer 2 (64 units, 2 heads) ─┐
│   (same structure)                          │
└─────────────────────────────────────────────┘
    │
    ▼
┌─ Interacting Layer 3 (64 units, 2 heads) ─┐
│   (same structure)                          │
└─────────────────────────────────────────────┘
    │
    ▼
Flatten → (batch, 448)
    │
    ▼
Linear → 1 logit → BCEWithLogitsLoss
```

---

## CLI Arguments Reference

```
python -m autoint.train --help
```

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--data_path` | str | `data` | Directory containing preprocessed `.npy` files |
| `--save_path` | str | `./models/movielens/` | Directory to save model checkpoints |
| `--is_save` | flag | False | Enable model checkpointing |
| `--has_residual` | flag | False | Use residual connections in attention layers |
| `--field_size` | int | 7 | Number of feature fields |
| `--embedding_size` | int | 16 | Embedding dimension |
| `--blocks` | int | 3 | Number of attention blocks |
| `--heads` | int | 2 | Number of attention heads |
| `--block_shape` | str | `64,64,64` | Comma-separated hidden units per block |
| `--deep_layers` | str | None | Optional DNN layers after attention (e.g., `256,128`) |
| `--dropout_keep_prob` | str | `0.6,0.9` | Keep probabilities: [attention, embedding] |
| `--learning_rate` | float | 0.001 | Adam learning rate |
| `--batch_size` | int | 1024 | Training batch size |
| `--epoch` | int | 50 | Maximum epochs |
| `--random_seed` | int | 2018 | Base random seed |
| `--run_times` | int | 10 | Number of independent runs |

---

## Preprocessing Details

The preprocessing pipeline (`preprocess.py`) mirrors the upstream TF reference exactly:

- **Dataset:** MovieLens-1M (1M ratings from 6040 users on 3706 movies)
- **Label binarization:** rating > 3 → 1, rating < 3 → 0, rating == 3 → dropped
- **Valid samples after filtering:** 739,012 (575,281 positive)
- **Split:** 80/10/10 train/valid/test with `random.seed(2019)`
- **Feature fields (7 total):**
  1. **Gender** — 2 categories
  2. **Age** — 7 categories
  3. **Occupation** — 21 categories
  4. **Zipcode** — ~3,400+ unique 5-digit codes
  5. **ReleaseYear** — 36 buckets (decades 1919–1969 grouped by 10s; individual years 1970–2000)
  6. **Timestamp** — MinMaxScaler normalized to [0, 1]
  7. **Genre** — Multi-value field (1–6 genres per movie, padded to 6 slots)
- **Total feature count:** 3,529 (1-indexed)

---

## License

This is a research reproduction for educational purposes. The original AutoInt paper is by Song et al. (CIKM 2019). MovieLens-1M is provided by [GroupLens Research](https://grouplens.org/datasets/movielens/1m/).
