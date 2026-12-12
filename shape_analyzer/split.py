"""Build the two partitions from the same per-class permutation."""
import hashlib
from pathlib import Path

import numpy as np

from .config import cfg


def partition(bitmap, class_id, seed=cfg.RNG_SEED):
    if bitmap.dtype != np.uint8 or bitmap.ndim != 2 or bitmap.shape[1] != 784:
        raise ValueError("Expected QuickDraw uint8 bitmaps with 784 pixels")
    n = cfg.N_PER_SHAPE
    m = cfg.HOLD_QD_PER_SHAPE
    if len(bitmap) < n + m:
        raise ValueError("Too few rows for two disjoint partitions")
    perm = np.random.default_rng([seed, class_id]).permutation(len(bitmap))
    return perm[:n], perm[n:n + m]


def examples(cache, train_limit, hold_limit):
    """Small offline benchmark, including source identity and overlap checks."""
    if not (0 < train_limit <= cfg.N_PER_SHAPE and 0 < hold_limit <= cfg.HOLD_QD_PER_SHAPE):
        raise ValueError("Requested subset is outside its partition")
    files, train, test = {}, [], []
    for idx, name in enumerate(cfg.CLASSES):
        path = Path(cache) / (name + ".npy")
        with path.open("rb") as source:
            files[name] = hashlib.file_digest(source, "sha256").hexdigest()
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        tr, te = partition(x, idx)
        train.append(x[tr[:train_limit]])
        test.append(x[te[:hold_limit]])
    train, test = np.vstack(train), np.vstack(test)
    if set(map(bytes, train)).intersection(map(bytes, test)):
        raise ValueError("Exact image duplicates cross the benchmark partitions")
    return train, test, files
