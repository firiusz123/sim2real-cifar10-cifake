"""Re-encode all 50k CIFAR-10 train images at CIFAKE's JPEG quality (test set untouched)."""
import numpy as np
from _cli import parse

from s2r.data.cifar import load_cifar10
from s2r.data.jpeg import reencode
from s2r.data.store import jpeg_info, real_train_path

cfg, _ = parse(__doc__)
info = jpeg_info(cfg.paths.artifacts)
sub = info["subsampling_code"] if info["subsampling_code"] >= 0 else 2
x, y = load_cifar10(cfg.paths.cifar10, "train")
xj = reencode(x, info["quality"], subsampling=sub)
p = real_train_path(cfg.paths.artifacts, info["quality"])
np.savez(p, x=xj, y=y)
diff = np.abs(xj.astype(int) - x.astype(int)).mean()
print(f"wrote {p} | q={info['quality']} subsampling={info['subsampling']} | mean |Δpixel| = {diff:.2f}")
