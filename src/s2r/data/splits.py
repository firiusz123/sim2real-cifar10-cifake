"""Fixed index files: nested stratified subsets, n_folds stratified folds per subset, Test-A/Test-B halves.

All randomness comes from `split_seed`, never from the run seed.
Subsets are nested (0% ⊂ 20% ⊂ ... ⊂ 100%), and so are the folds: every image keeps the fold it has
in the 100% split. Students train on the fold-k train part of their level and validate on the fold-k val
part of the **100%** split (`load_train_val`), which the fold-k UB teacher never trained on.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

N_CLASSES = 10


def nested_splits(y: np.ndarray, levels, n_folds: int, seed: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """{level: (indices, fold ids)}. 100% folds come from `assign_folds` over the full set; smaller levels
    take a per-class prefix of one fixed fold-interleaved order, so they are nested, keep their 100% fold,
    have exact per-class counts, and per-class fold sizes differ by at most 1."""
    all_idx = np.arange(len(y))
    top = assign_folds(y, all_idx, n_folds, seed)
    rng = np.random.default_rng(seed + 3)
    order = []                                          # per class: indices in take-order
    for c in range(N_CLASSES):
        per_fold = [rng.permutation(np.flatnonzero((y == c) & (top == k))) for k in range(n_folds)]
        start = c % n_folds                             # rotate so no fold always gets the extra image
        per_fold = per_fold[start:] + per_fold[:start]
        n_max = max(len(p) for p in per_fold)
        order.append(np.array([p[i] for i in range(n_max) for p in per_fold if i < len(p)], dtype=np.int64))
    out = {}
    for lv in levels:
        idx = np.sort(np.concatenate([o[:int(round(len(o) * lv / 100))] for o in order]))
        out[lv] = (idx, top[idx])
    return out


def assign_folds(y: np.ndarray, idx: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Fold id per entry of idx, stratified by class (counts per class differ by at most 1 across folds)."""
    rng = np.random.default_rng(seed + 1)
    folds = np.empty(len(idx), dtype=np.int64)
    for c in range(N_CLASSES):
        pos = np.flatnonzero(y[idx] == c)
        pos = pos[rng.permutation(len(pos))]
        folds[pos] = np.arange(len(pos)) % n_folds
    return folds


def split_test_halves(y_test: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + 2)
    a, b = [], []
    for c in range(N_CLASSES):
        idx = np.flatnonzero(y_test == c)
        idx = idx[rng.permutation(len(idx))]
        h = len(idx) // 2
        a.append(idx[:h])
        b.append(idx[h:])
    return np.sort(np.concatenate(a)), np.sort(np.concatenate(b))


def make_all(y_train: np.ndarray, y_test: np.ndarray, out_dir: Path, levels, n_folds: int, seed: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = {f"p{lv}.json" for lv in levels}
    for old in out_dir.glob("p*.json"):                 # levels from an older design
        if old.name not in keep:
            old.unlink()
    for lv, (idx, folds) in nested_splits(y_train, levels, n_folds, seed).items():
        (out_dir / f"p{lv}.json").write_text(json.dumps({
            "level": lv, "split_seed": seed, "n_folds": n_folds,
            "indices": idx.tolist(), "fold": folds.tolist(),
        }))
    a, b = split_test_halves(y_test, seed)
    (out_dir / "test_ab.json").write_text(json.dumps({"split_seed": seed, "test_a": a.tolist(), "test_b": b.tolist()}))


def load_fold(split_dir: Path, level: int, fold: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns (train_idx, val_idx) into the 50k CIFAR-10 train set."""
    d = json.loads((Path(split_dir) / f"p{level}.json").read_text())
    idx, f = np.asarray(d["indices"], dtype=np.int64), np.asarray(d["fold"], dtype=np.int64)  # p0 is empty
    assert 0 <= fold < d["n_folds"]
    return idx[f != fold], idx[f == fold]


def load_train_val(split_dir: Path, level: int, fold: int, top: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Student view: (train_idx, val_idx). Train = fold-train part of `level` (empty at level 0);
    val = fold-k val of the `top` (100%) split, the same for every level and never seen by the fold-k teacher."""
    tr, _ = load_fold(split_dir, level, fold)
    _, va = load_fold(split_dir, top, fold)
    return tr, va


def load_test_half(split_dir: Path, name: str) -> np.ndarray:
    assert name in ("test_a", "test_b"), name
    return np.asarray(json.loads((Path(split_dir) / "test_ab.json").read_text())[name])
