"""JPEG matching: estimate CIFAKE's encoder quality + chroma subsampling, re-encode real images the same way."""
from __future__ import annotations

import io
from collections import Counter

import numpy as np
from PIL import Image, JpegImagePlugin

# IJG standard luminance table (natural order). Order does not matter below: we compare sorted values.
STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
])

SUBSAMPLING_NAME = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0", -1: "unknown"}


def ijg_table(q: int) -> np.ndarray:
    s = 5000 // q if q < 50 else 200 - 2 * q   # libjpeg uses an integer scale
    return np.clip(np.floor((STD_LUMA * s + 50) / 100), 1, 255)


def estimate_quality(path) -> tuple[int, bool, int]:
    """Returns (quality, exact_match, subsampling code). Inexact -> encoder did not use IJG scaling."""
    with Image.open(path) as im:
        if im.format != "JPEG":
            raise ValueError(f"{path} is {im.format}, not JPEG")
        luma = np.sort(np.asarray(im.quantization[0], dtype=float))
        sub = JpegImagePlugin.get_sampling(im)
    errs = [np.abs(np.sort(ijg_table(q)) - luma).sum() for q in range(1, 101)]
    q = int(np.argmin(errs)) + 1
    return q, errs[q - 1] == 0, sub


def summarize(paths) -> dict:
    res = [estimate_quality(p) for p in paths]
    qs = Counter(r[0] for r in res)
    subs = Counter(r[2] for r in res)
    q_mode, n_mode = qs.most_common(1)[0]
    return {
        "quality": q_mode,
        "share_at_mode": n_mode / len(res),
        "exact_ijg_share": float(np.mean([r[1] for r in res])),
        "quality_counts": dict(sorted(qs.items())),
        "subsampling": SUBSAMPLING_NAME[subs.most_common(1)[0][0]],
        "subsampling_code": subs.most_common(1)[0][0],
        "n_files": len(res),
    }


def reencode(x: np.ndarray, quality: int, subsampling: int = 2) -> np.ndarray:
    """x: uint8 [N,H,W,3] -> same shape after a JPEG round trip."""
    out = np.empty_like(x)
    for i, img in enumerate(x):
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=quality, subsampling=subsampling)
        buf.seek(0)
        out[i] = np.asarray(Image.open(buf).convert("RGB"))
    return out
