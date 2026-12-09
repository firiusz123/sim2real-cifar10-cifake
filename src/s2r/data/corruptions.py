"""Deterministic corruption suite. Output depends only on (image, image index, condition): no global RNG.

Test set: generated once and cached (`artifacts/corruptions/test_<cond>.npy`, all 10k; Test-A/B pick by index).
Validation folds: computed on the fly with the same function (same index -> same noise).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.v2.functional as TF

from s2r.data.jpeg import reencode

CORRUPTION_SEED = 20261209
SEVERITIES = {
    "noise": (0.05, 0.10, 0.20),   # gaussian sigma on [0,1] scale
    "jpeg": (50, 30, 15),          # quality
    "blur": (0.5, 1.0, 1.5),       # gaussian sigma in pixels
}
TYPE_ID = {"noise": 1, "jpeg": 2, "blur": 3}


def conditions() -> list[str]:
    return ["clean"] + [f"{t}_{s}" for t, sev in SEVERITIES.items() for s in sev]


def parse(cond: str) -> tuple[str, float]:
    t, s = cond.split("_")
    return t, float(s)


def _noise(x: np.ndarray, idx: np.ndarray, sigma: float) -> np.ndarray:
    out = np.empty_like(x)
    sev_id = SEVERITIES["noise"].index(sigma)
    for k, (img, i) in enumerate(zip(x, idx)):
        rng = np.random.default_rng([CORRUPTION_SEED, TYPE_ID["noise"], sev_id, int(i)])
        f = img.astype(np.float32) / 255.0 + rng.normal(0.0, sigma, img.shape).astype(np.float32)
        out[k] = np.clip(np.rint(f * 255.0), 0, 255).astype(np.uint8)
    return out


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    k = 2 * int(np.ceil(3 * sigma)) + 1
    t = torch.from_numpy(x).permute(0, 3, 1, 2).float()
    t = TF.gaussian_blur(t, kernel_size=[k, k], sigma=[sigma, sigma])
    return t.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()


def corrupt(x: np.ndarray, idx: np.ndarray, cond: str) -> np.ndarray:
    """x uint8 [N,32,32,3]; idx = global image ids (for per-image noise seeds)."""
    assert len(x) == len(idx)
    if cond == "clean":
        return x
    t, s = parse(cond)
    if t == "noise":
        return _noise(x, idx, s)
    if t == "jpeg":
        return reencode(x, int(s), subsampling=2)
    if t == "blur":
        return _blur(x, s)
    raise ValueError(cond)


def test_cache(artifacts: str | Path, cond: str) -> Path:
    return Path(artifacts) / "corruptions" / f"test_{cond}.npy"


def build_test_cache(x_test: np.ndarray, artifacts: str | Path) -> list[Path]:
    out = []
    idx = np.arange(len(x_test))
    for c in conditions()[1:]:
        p = test_cache(artifacts, c)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, corrupt(x_test, idx, c))
        out.append(p)
    return out


def load_test(artifacts: str | Path, x_test: np.ndarray, cond: str) -> np.ndarray:
    if cond == "clean":
        return x_test
    p = test_cache(artifacts, cond)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run scripts/make_corruptions.py")
    return np.load(p)
