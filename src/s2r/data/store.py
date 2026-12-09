"""Cached arrays every run reads: JPEG-matched real train pool, raw test set, corruptions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from s2r.config import RunConfig
from s2r.data.cifar import load_cifar10


def jpeg_info(artifacts: str | Path) -> dict:
    p = Path(artifacts) / "jpeg_quality.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run scripts/jpeg_quality.py first")
    return json.loads(p.read_text())


def real_train_path(artifacts: str | Path, q: int) -> Path:
    return Path(artifacts) / f"real_train_jpeg_q{q}.npz"


def real_train(cfg: RunConfig) -> tuple[np.ndarray, np.ndarray]:
    """All 50k CIFAR-10 train images, re-encoded at CIFAKE's JPEG quality. Folds index into this."""
    q = jpeg_info(cfg.paths.artifacts)["quality"]
    p = real_train_path(cfg.paths.artifacts, q)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run scripts/prep_real.py first")
    d = np.load(p)
    return d["x"], d["y"]


def test_set(cfg: RunConfig) -> tuple[np.ndarray, np.ndarray]:
    """Raw CIFAR-10 test set (never re-encoded)."""
    return load_cifar10(cfg.paths.cifar10, "test")


def split_dir(cfg: RunConfig) -> Path:
    return Path(cfg.paths.artifacts) / "splits"
