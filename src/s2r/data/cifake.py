"""CIFAKE FAKE pool. CIFAKE REAL *is* CIFAR-10 (incl. test set) -> never read it."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png"}


def assert_not_real(path: str | Path) -> None:
    parts = {p.upper() for p in Path(path).parts}
    if "REAL" in parts:
        raise AssertionError(f"refusing to read CIFAKE REAL file (it is CIFAR-10): {path}")


def list_fake(root: str | Path) -> list[Path]:
    root = Path(root)
    files = []
    for split in ("train", "test"):
        d = root / split / "FAKE"
        if not d.is_dir():
            raise FileNotFoundError(f"CIFAKE FAKE folder missing: {d}")
        files += sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)
    for f in files:
        assert_not_real(f)
    if not files:
        raise FileNotFoundError(f"no FAKE images under {root}")
    return files


def load_images(files: list[Path]) -> np.ndarray:
    x = np.empty((len(files), 32, 32, 3), dtype=np.uint8)
    for i, f in enumerate(files):
        assert_not_real(f)
        with Image.open(f) as im:
            a = np.asarray(im.convert("RGB"))
        if a.shape != (32, 32, 3):
            raise ValueError(f"{f}: expected 32x32 RGB, got {a.shape}")
        x[i] = a
    return x


def cache_path(artifacts: str | Path) -> Path:
    return Path(artifacts) / "fake_pool.npz"


def build_cache(cifake_root: str | Path, artifacts: str | Path) -> Path:
    files = list_fake(cifake_root)
    x = load_images(files)
    ids = np.array([str(f.relative_to(cifake_root)) for f in files])
    out = cache_path(artifacts)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, x=x, ids=ids)
    return out


def load_pool(artifacts: str | Path, drop_flagged: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Returns (x uint8 [N,32,32,3], ids). Drops images the leakage audit flagged and the ones the
    quality check dropped (repeats, twins of CIFAR-10 images, degenerate images)."""
    d = np.load(cache_path(artifacts))
    x, ids = d["x"], d["ids"]
    for i in ids:
        assert_not_real(i)
    if drop_flagged:
        flag_file = Path(artifacts) / "audit" / "flagged.txt"
        qc_file = Path(artifacts) / "quality" / "fake_drop.txt"
        for f, script in ((flag_file, "audit.py"), (qc_file, "quality.py")):
            if not f.exists():
                raise FileNotFoundError(f"{f} missing: run scripts/{script} first (or pass drop_flagged=False)")
        # ids can hold spaces; fake_drop.txt is "<id>\t<reason>"
        flagged = {ln.strip() for ln in flag_file.read_text().splitlines() if ln.strip()}
        flagged |= {ln.split("\t")[0] for ln in qc_file.read_text().splitlines() if ln.strip()}
        keep = np.array([i not in flagged for i in ids])
        x, ids = x[keep], ids[keep]
    return x, ids
