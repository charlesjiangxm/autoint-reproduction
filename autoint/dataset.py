"""
PyTorch Dataset for preprocessed MovieLens-1M data (AutoInt format).
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset


class MovieLensDataset(Dataset):
    """Loads the {split}_{i_other,x_other,i_genre,x_genre,y}.npy files."""

    def __init__(self, data_dir, split="train"):
        prefix = os.path.join(data_dir, split)
        self.feat_index = np.load(f"{prefix}_i_other.npy").astype(np.int64)
        self.feat_value = np.load(f"{prefix}_x_other.npy").astype(np.float32)
        self.genre_index = np.load(f"{prefix}_i_genre.npy").astype(np.int64)
        self.genre_value = np.load(f"{prefix}_x_genre.npy").astype(np.float32)
        self.labels = np.load(f"{prefix}_y.npy").astype(np.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.feat_index[idx]),
            torch.from_numpy(self.feat_value[idx]),
            torch.from_numpy(self.genre_index[idx]),
            torch.from_numpy(self.genre_value[idx]),
            self.labels[idx],
        )
