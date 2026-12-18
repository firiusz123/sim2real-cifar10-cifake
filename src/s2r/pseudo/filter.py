"""Confidence filter (tau) + per-class cap, and the student's view of the pseudo-labelled pool."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

N_CLASSES = 10


def class_counts(pred: np.ndarray) -> list[int]:
    return np.bincount(np.asarray(pred, dtype=np.int64), minlength=N_CLASSES).tolist()


def select(conf: np.ndarray, pred: np.ndarray, tau: float, cap: bool, seed: int) -> np.ndarray:
    """Indices kept: conf >= tau; with cap, every class subsampled to the smallest class count."""
    keep = np.flatnonzero(conf >= tau)
    if not cap:
        return keep
    counts = np.bincount(pred[keep], minlength=N_CLASSES)
    n = int(counts.min())
    if n == 0:
        empty = [c for c in range(N_CLASSES) if counts[c] == 0]
        raise ValueError(f"per-class cap = 0: no pseudo-label with conf >= {tau} for classes {empty}")
    rng = np.random.default_rng(seed)
    out = [rng.choice(keep[pred[keep] == c], size=n, replace=False) for c in range(N_CLASSES)]
    return np.sort(np.concatenate(out))


def load_student_pool(cfg) -> tuple[np.ndarray, np.ndarray, dict]:
    """FAKE images + hard pseudo-labels from the teacher, after tau + cap. Teacher = the backbone's best-fold UB
    (main grid) or V1 at the student's level (leakage control). Same fold is required: the student's val (fold k
    of the 100 % split) is then held out from the teacher too, at every level (nested splits)."""
    from s2r.data.cifake import load_pool
    from s2r.pseudo.label import POOL_FILE

    teacher = Path(cfg.teacher_run)
    tcfg = yaml.safe_load((teacher / "config.yaml").read_text())
    # teacher of the same backbone and fold; shared by all real levels and tau
    for k in ("backbone", "fold"):
        if tcfg[k] != getattr(cfg, k):
            raise ValueError(f"teacher {k}={tcfg[k]} but student {k}={getattr(cfg, k)}: teacher must match")
    d = np.load(teacher / POOL_FILE)
    x, ids = load_pool(cfg.paths.artifacts, drop_flagged=True)
    if not np.array_equal(ids, d["ids"]):
        raise ValueError("FAKE pool changed since the teacher labelled it (audit re-run?): re-label")
    keep = select(d["conf"], d["pred"], cfg.tau, cfg.class_cap, seed=cfg.seed)
    info = {"teacher_run": str(teacher), "tau": cfg.tau, "class_cap": cfg.class_cap,
            "pool_size": int(len(ids)), "kept": int(len(keep)), "class_counts": class_counts(d["pred"][keep])}
    return x[keep], d["pred"][keep].astype(np.int64), info
