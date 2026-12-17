"""Paired bootstrap for the rescue/trap verdict (one run per cell, so no fold-to-fold spread)."""
from __future__ import annotations

import numpy as np


def paired_bootstrap(correct_a: np.ndarray, correct_b: np.ndarray, n_boot: int = 2000, seed: int = 0,
                     ci: float = 0.95) -> dict:
    """Accuracy difference a - b on the SAME test images, with a percentile CI from resampling images.
    correct_*: bool/0-1 per image."""
    a = np.asarray(correct_a, dtype=np.float64)
    b = np.asarray(correct_b, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1, (a.shape, b.shape)
    d = a - b
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        boots[i] = d[rng.integers(0, len(d), len(d))].mean()
    lo, hi = np.quantile(boots, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"acc_a": float(a.mean()), "acc_b": float(b.mean()), "diff": float(d.mean()),
            "ci_low": float(lo), "ci_high": float(hi), "n": int(len(d)), "n_boot": n_boot}


def verdict(diff: float, ci_low: float, ci_high: float, margin: float = 0.01) -> str:
    """Plan §6.4: rescue = gain >= 1 pp and CI above 0; trap = loss >= 1 pp and CI below 0."""
    if diff >= margin and ci_low > 0:
        return "rescue"
    if diff <= -margin and ci_high < 0:
        return "trap"
    return "no effect"


def gap_closed(student: float, baseline: float, teacher: float) -> float | None:
    """Share of the baseline -> teacher gap the student recovers (None if there is no gap)."""
    gap = teacher - baseline
    return None if abs(gap) < 1e-9 else (student - baseline) / gap
