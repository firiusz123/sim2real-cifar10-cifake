"""Write a tiny synthetic CIFAR-10 + CIFAKE look-alike so the pipeline can be smoke-tested without real data.
Images = class-coloured blobs + noise (learnable). Includes a CIFAKE REAL folder that must never be read."""
import argparse
import pickle
from pathlib import Path

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("out")
ap.add_argument("--n-train", type=int, default=5000)
ap.add_argument("--n-test", type=int, default=1000)
ap.add_argument("--n-fake", type=int, default=2000)
ap.add_argument("--jpeg-q", type=int, default=85)
a = ap.parse_args()
rng = np.random.default_rng(0)
PALETTE = rng.integers(0, 256, size=(10, 3))


def images(n):
    y = np.arange(n) % 10
    rng.shuffle(y)
    x = rng.normal(0, 40, size=(n, 32, 32, 3))
    for i, c in enumerate(y):
        r, cc = rng.integers(4, 20, size=2)
        x[i, r:r + 12, cc:cc + 12] += PALETTE[c]
        x[i] += PALETTE[c] * 0.3
    return np.clip(x, 0, 255).astype(np.uint8), y


out = Path(a.out)
bdir = out / "cifar10" / "cifar-10-batches-py"
bdir.mkdir(parents=True, exist_ok=True)
xtr, ytr = images(a.n_train)
for k, (xs, ys) in enumerate(zip(np.array_split(xtr, 5), np.array_split(ytr, 5)), 1):
    pickle.dump({b"data": xs.transpose(0, 3, 1, 2).reshape(len(xs), -1), b"labels": ys.tolist()},
                open(bdir / f"data_batch_{k}", "wb"))
xte, yte = images(a.n_test)
pickle.dump({b"data": xte.transpose(0, 3, 1, 2).reshape(len(xte), -1), b"labels": yte.tolist()},
            open(bdir / "test_batch", "wb"))
xf, _ = images(a.n_fake)
for split, part in (("train", xf[: a.n_fake // 2]), ("test", xf[a.n_fake // 2:])):
    for kind in ("FAKE", "REAL"):
        d = out / "cifake" / split / kind
        d.mkdir(parents=True, exist_ok=True)
        imgs = part if kind == "FAKE" else part[:20]
        for i, img in enumerate(imgs):
            name = f"{i} ({i % 3 + 2}).jpg" if i % 2 else f"{i}.jpg"   # CIFAKE-style names with spaces
            Image.fromarray(img).save(d / name, quality=a.jpeg_q)
print("dummy data in", out)
