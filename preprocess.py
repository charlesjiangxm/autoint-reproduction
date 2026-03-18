#!/usr/bin/env python3
"""
Preprocess MovieLens-1M dataset for AutoInt experiments.

Faithfully replicates the feature-engineering logic from the upstream TF repo:
  DeepGraphLearning/RecommenderSystems/featureRec/movielens/data/preprocess.py

Key preprocessing steps:
  - Binarize ratings: >3 → 1, <3 → 0, ==3 → dropped
  - Feature fields (7 total): Gender, Age, Occupation, Zipcode,
    ReleaseTime (year buckets), RequestTime (scaled timestamp),
    Genre (multi-value, padded to 6 slots)
  - 80/10/10 train/valid/test random split (seed=2019)
"""

import os
import random
import zipfile
import urllib.request
import numpy as np
from sklearn.preprocessing import MinMaxScaler

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def download_ml1m():
    """Download and extract MovieLens-1M .dat files if not already present."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(os.path.join(DATA_DIR, "ratings.dat")):
        print("MovieLens-1M data already exists, skipping download.")
        return
    zip_path = os.path.join(DATA_DIR, "ml-1m.zip")
    print(f"Downloading MovieLens-1M from {ML1M_URL} ...")
    urllib.request.urlretrieve(ML1M_URL, zip_path)
    print("Extracting ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if member.endswith(".dat"):
                fname = os.path.basename(member)
                with zf.open(member) as src, open(os.path.join(DATA_DIR, fname), "wb") as dst:
                    dst.write(src.read())
    os.remove(zip_path)
    print("Download complete.")


def preprocess():
    """Build feature matrices and save numpy arrays to DATA_DIR."""
    download_ml1m()

    feature_size = 0

    # ---- Gender (2 values) ----
    gender_map = {"M": 1, "F": 2}
    feature_size = 2

    # ---- Age (7 buckets) ----
    age_map = {"1": 3, "18": 4, "25": 5, "35": 6, "45": 7, "50": 8, "56": 9}
    feature_size = 9

    # ---- Occupation (21 values) ----
    occ_map = {}
    for i in range(21):
        feature_size += 1
        occ_map[str(i)] = feature_size
    # feature_size == 30

    # ---- Zipcode (variable) ----
    users_path = os.path.join(DATA_DIR, "users.dat")
    zipcode_map = {}
    with open(users_path, "r") as f:
        for line in f:
            parts = line.strip().split("::")
            zc = parts[4]
            if zc not in zipcode_map:
                feature_size += 1
                zipcode_map[zc] = feature_size

    # ---- Read user features (1-indexed by user-id) ----
    user_i = [[]]  # placeholder at index 0
    user_v = [[]]
    with open(users_path, "r") as f:
        for line in f:
            parts = line.strip().split("::")
            user_i.append([gender_map[parts[1]], age_map[parts[2]],
                           occ_map[parts[3]], zipcode_map[parts[4]]])
            user_v.append([1, 1, 1, 1])
    print(f"Users loaded: {len(user_i) - 1}")

    # ---- Genre vocabulary ----
    movies_path = os.path.join(DATA_DIR, "movies.dat")
    genre_map = {}
    with open(movies_path, "r", encoding="ISO-8859-1") as f:
        for line in f:
            parts = line.strip().split("::")
            for g in parts[2].split("|"):
                if g not in genre_map:
                    feature_size += 1
                    genre_map[g] = feature_size
    print(f"Genre vocabulary: {len(genre_map)} genres")

    # ---- Release-year buckets ----
    year_map = {}
    for y in range(1919, 1930):
        year_map[y] = 1
    for y in range(1930, 1940):
        year_map[y] = 2
    for y in range(1940, 1950):
        year_map[y] = 3
    for y in range(1950, 1960):
        year_map[y] = 4
    for y in range(1960, 1970):
        year_map[y] = 5
    for y in range(1970, 2001):
        year_map[y] = 6 + y - 1970

    # Save feature_size snapshot after genres (before NULL / release / ts)
    fs_after_genres = feature_size

    # NULL-padding indices for genre slots (up to 5 padding slots)
    genre_null_start = fs_after_genres + 1
    feature_size += 5  # indices fs+1 .. fs+5

    # Release-year feature indices (year_map values 1..36)
    # Index = fs_after_genres + 5 + year_map[year]
    num_year_buckets = max(year_map.values())  # 36
    feature_size += num_year_buckets

    # Timestamp feature index
    feature_size += 1
    ts_feature_idx = feature_size

    # ---- Read movie features (keyed by movie-id) ----
    max_genre_slots = 6
    movie_i = {}
    movie_v = {}
    with open(movies_path, "r", encoding="ISO-8859-1") as f:
        for line in f:
            parts = line.strip().split("::")
            mid = int(parts[0])
            year = int(parts[1][-5:-1])
            genres = parts[2].split("|")

            gi = [genre_map[g] for g in genres]
            gv = [1] * len(genres)

            # Pad genre to 6 slots
            pad = max_genre_slots - len(genres)
            for j in range(pad):
                gi.append(genre_null_start + j)
                gv.append(0)

            # Release year
            gi.append(fs_after_genres + 5 + year_map[year])
            gv.append(1)

            movie_i[mid] = gi
            movie_v[mid] = gv
    print(f"Movies loaded: {len(movie_i)}")

    # ---- Build rating samples ----
    ratings_path = os.path.join(DATA_DIR, "ratings.dat")
    data_i, data_v, labels = [], [], []
    with open(ratings_path, "r") as f:
        for line in f:
            parts = line.strip().split("::")
            uid, mid, rating, ts = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
            if rating == 3:
                continue
            label = 1 if rating > 3 else 0

            si = user_i[uid].copy()   # 4 items
            sv = user_v[uid].copy()
            si.extend(movie_i[mid])   # 7 items (6 genre + 1 release)
            sv.extend(movie_v[mid])
            si.append(ts_feature_idx) # 1 item
            sv.append(ts)             # raw timestamp (scaled later)

            data_i.append(si)
            data_v.append(sv)
            labels.append(label)

    num_samples = len(labels)
    print(f"Valid samples: {num_samples}  (positive: {sum(labels)})")

    # ---- Scale timestamp with MinMaxScaler ----
    scaler = MinMaxScaler()
    raw_ts = np.array([[v[-1]] for v in data_v])
    scaled_ts = scaler.fit_transform(raw_ts)
    for i in range(num_samples):
        data_v[i][-1] = float(scaled_ts[i][0])

    # ---- 80/10/10 split (seed 2019, matching upstream) ----
    perm = list(range(num_samples))
    random.seed(2019)
    random.shuffle(perm)

    train_end = int(num_samples * 0.8)
    valid_end = int(num_samples * 0.9)

    data_i = np.array(data_i)
    data_v = np.array(data_v, dtype=np.float32)
    labels = np.array(labels)

    for split_name, start, end in [
        ("train", 0, train_end),
        ("valid", train_end, valid_end),
        ("test", valid_end, num_samples),
    ]:
        idx = perm[start:end]
        Xi = data_i[idx]
        Xv = data_v[idx]
        Y = labels[idx]

        # Columns: [gender, age, occ, zip, g0..g5, release_year, timestamp]
        #           0       1    2    3    4..9    10            11
        i_single = np.concatenate([Xi[:, 0:4], Xi[:, 10:]], axis=1)  # (N,6)
        x_single = np.concatenate([Xv[:, 0:4], Xv[:, 10:]], axis=1)
        i_genre = Xi[:, 4:10]   # (N,6)
        x_genre = Xv[:, 4:10]

        np.save(os.path.join(DATA_DIR, f"{split_name}_i_other.npy"), i_single)
        np.save(os.path.join(DATA_DIR, f"{split_name}_x_other.npy"), x_single)
        np.save(os.path.join(DATA_DIR, f"{split_name}_i_genre.npy"), i_genre)
        np.save(os.path.join(DATA_DIR, f"{split_name}_x_genre.npy"), x_genre)
        np.save(os.path.join(DATA_DIR, f"{split_name}_y.npy"), Y)
        print(f"  {split_name}: {len(Y)} samples")

    # Persist feature_size so the model can read it
    np.save(os.path.join(DATA_DIR, "feature_size.npy"), np.array([feature_size]))
    print(f"Feature size: {feature_size}")
    print("Preprocessing complete.")
    return feature_size


if __name__ == "__main__":
    preprocess()
