"""CIFAR-10 from the python pickle batches -> uint8 NHWC arrays. No download."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def _batch_dir(root: str | Path) -> Path:
    d = Path(root) / "cifar-10-batches-py"
    if not d.is_dir():
        raise FileNotFoundError(f"CIFAR-10 not found: expected {d}/ (python version of the dataset)")
    return d


def _read(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    y = np.asarray(d[b"labels"], dtype=np.int64)
    return np.ascontiguousarray(x, dtype=np.uint8), y


def load_cifar10(root: str | Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """split='train' -> 50k, split='test' -> 10k. Returns (x uint8 [N,32,32,3], y int64 [N])."""
    d = _batch_dir(root)
    if split == "train":
        parts = [_read(d / f"data_batch_{i}") for i in range(1, 6)]
        x = np.concatenate([p[0] for p in parts])
        y = np.concatenate([p[1] for p in parts])
    elif split == "test":
        x, y = _read(d / "test_batch")
    else:
        raise ValueError(split)
    assert x.shape[1:] == (32, 32, 3) and x.dtype == np.uint8
    return x, y
