from pathlib import Path
from typing import Tuple, List
import numpy as np


def load_npy_dir(dir_path: Path) -> Tuple[np.ndarray, List[str], List[str]]:
    """Load all .npy files from a directory.

    Returns (X, y, keys) where:
    - X is numpy array of shape (N, D) (pads to max length if necessary)
    - y is list of string labels inferred from the filename (suffix before .npy)
    - keys is list of sample keys (filename without label suffix)
    """
    files = sorted(Path(dir_path).glob("*.npy"))
    data = []
    labels = []
    keys = []
    max_len = 0
    for f in files:
        arr = np.load(f)
        if arr.ndim > 1:
            arr = arr.reshape(-1)
        data.append(arr)
        if arr.size > max_len:
            max_len = arr.size
        name = f.stem
        # assume label is last underscore-separated token
        if "_" in name:
            base, label = name.rsplit("_", 1)
        else:
            base, label = name, "unknown"
        labels.append(label)
        keys.append(base)

    # pad
    X = np.zeros((len(data), max_len), dtype=float)
    for i, arr in enumerate(data):
        X[i, : arr.size] = arr

    return X, labels, keys
