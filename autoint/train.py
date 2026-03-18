#!/usr/bin/env python3
"""
Training / evaluation entry-point for AutoInt on MovieLens-1M.

Usage:
    python -m autoint.train --data_path data [--options]

See run.sh for the paper-matched defaults.
"""

import argparse
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, log_loss

from .model import AutoInt
from .dataset import MovieLensDataset


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def str2list_int(v):
    return [int(x.strip("[] ")) for x in v.split(",")]


def str2list_float(v):
    return [float(x.strip("[] ")) for x in v.split(",")]


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for fi, fv, gi, gv, y in loader:
        fi, fv, gi, gv = fi.to(device), fv.to(device), gi.to(device), gv.to(device)
        logits = model(fi, fv, gi, gv)
        preds = torch.sigmoid(logits).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(y.numpy())
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    all_preds = np.clip(all_preds, 1e-6, 1 - 1e-6)
    auc = roc_auc_score(all_labels, all_preds)
    logloss = log_loss(all_labels, all_preds)
    return auc, logloss


# ---------------------------------------------------------------------------
# Single training run
# ---------------------------------------------------------------------------

def train_once(args, run_id):
    set_seed(args.random_seed + run_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Data ----------------------------------------------------------
    train_ds = MovieLensDataset(args.data_path, "train")
    valid_ds = MovieLensDataset(args.data_path, "valid")
    test_ds  = MovieLensDataset(args.data_path, "test")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)

    # ---- Feature size --------------------------------------------------
    feature_size = int(np.load(os.path.join(args.data_path, "feature_size.npy"))[0])
    # Add +1 because feature indices are 1-based
    feature_size += 1

    # ---- Model ---------------------------------------------------------
    deep_layers = args.deep_layers if args.deep_layers else None
    model = AutoInt(
        feature_size=feature_size,
        field_size=args.field_size,
        embedding_size=args.embedding_size,
        num_blocks=args.blocks,
        num_heads=args.heads,
        block_shape=args.block_shape,
        has_residual=args.has_residual,
        attn_dropout=1.0 - args.dropout_keep_prob[0],
        embed_dropout=1.0 - args.dropout_keep_prob[1],
        deep_layers=deep_layers,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    embed_params = model.embeddings.weight.numel()
    print(f"[run {run_id}] total params: {total_params}  "
          f"extra params (excl embedding): {total_params - embed_params}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.BCEWithLogitsLoss()

    # ---- Training loop -------------------------------------------------
    best_valid_loss = float("inf")
    patience_counter = 0
    save_dir = os.path.join(args.save_path, str(run_id))
    if args.is_save:
        os.makedirs(save_dir, exist_ok=True)

    for epoch in range(1, args.epoch + 1):
        model.train()
        t0 = time.time()
        epoch_loss = 0.0
        n_batches = 0

        for fi, fv, gi, gv, y in train_loader:
            fi = fi.to(device)
            fv = fv.to(device)
            gi = gi.to(device)
            gv = gv.to(device)
            y = y.to(device)

            logits = model(fi, fv, gi, gv)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        train_loss_avg = epoch_loss / n_batches
        valid_auc, valid_loss = evaluate(model, valid_loader, device)
        elapsed = time.time() - t0

        print(f"  epoch {epoch:3d}  train_loss={train_loss_avg:.4f}  "
              f"valid_auc={valid_auc:.4f}  valid_logloss={valid_loss:.4f}  "
              f"[{elapsed:.1f}s]")

        # Checkpoint on best validation loss
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            patience_counter = 0
            if args.is_save:
                torch.save(model.state_dict(), os.path.join(save_dir, "best.pt"))
        else:
            patience_counter += 1

        # Early stopping (5 consecutive epochs of no improvement)
        if patience_counter >= 5:
            print(f"  early stopping at epoch {epoch}")
            break

    # ---- Test ----------------------------------------------------------
    if args.is_save and os.path.exists(os.path.join(save_dir, "best.pt")):
        model.load_state_dict(torch.load(os.path.join(save_dir, "best.pt"),
                                         weights_only=True))
    test_auc, test_loss = evaluate(model, test_loader, device)
    print(f"[run {run_id}] test_auc={test_auc:.4f}  test_logloss={test_loss:.4f}")
    return test_auc, test_loss


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="AutoInt – MovieLens-1M")
    p.add_argument("--data_path", type=str, default="data")
    p.add_argument("--save_path", type=str, default="./models/movielens/")
    p.add_argument("--is_save", action="store_true")
    p.add_argument("--has_residual", action="store_true")

    # Architecture
    p.add_argument("--field_size", type=int, default=7)
    p.add_argument("--embedding_size", type=int, default=16)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--block_shape", type=str2list_int, default=[64, 64, 64])
    p.add_argument("--deep_layers", type=str2list_int, default=None)

    # Regularisation
    p.add_argument("--dropout_keep_prob", type=str2list_float, default=[0.6, 0.9])

    # Optimisation
    p.add_argument("--learning_rate", type=float, default=0.001)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--epoch", type=int, default=50)

    # Reproducibility
    p.add_argument("--random_seed", type=int, default=2018)
    p.add_argument("--run_times", type=int, default=10)

    return p.parse_args()


def main():
    args = parse_args()
    print("Config:", vars(args))

    test_aucs, test_losses = [], []
    for run_id in range(1, args.run_times + 1):
        print(f"\n{'='*60}")
        print(f"  Run {run_id}/{args.run_times}")
        print(f"{'='*60}")
        auc, logloss = train_once(args, run_id)
        test_aucs.append(auc)
        test_losses.append(logloss)

    print(f"\n{'='*60}")
    print(f"Results over {args.run_times} runs:")
    print(f"  test_auc:     {test_aucs}")
    print(f"  test_logloss: {test_losses}")
    print(f"  avg_auc:      {np.mean(test_aucs):.4f} ± {np.std(test_aucs):.4f}")
    print(f"  avg_logloss:  {np.mean(test_losses):.4f} ± {np.std(test_losses):.4f}")
    print(f"  Paper target: AUC 0.8258, Logloss 0.4092")


if __name__ == "__main__":
    main()
