"""Nested stratified subsets (5/10/25/100 %), 5 stratified folds each, Test-A/Test-B halves."""
import numpy as np
from _cli import parse

from s2r.config import LEVELS
from s2r.data.cifar import load_cifar10
from s2r.data.splits import load_fold, load_test_half, make_all
from s2r.data.store import split_dir

cfg, _ = parse(__doc__)
_, y_tr = load_cifar10(cfg.paths.cifar10, "train")
_, y_te = load_cifar10(cfg.paths.cifar10, "test")
make_all(y_tr, y_te, split_dir(cfg), LEVELS, cfg.n_folds, cfg.split_seed)
for lv in LEVELS:
    tr, va = load_fold(split_dir(cfg), lv, 0)
    print(f"p{lv}: train {len(tr)} / val {len(va)} (fold 0) | val per class {np.bincount(y_tr[va], minlength=10).tolist()}")
for h in ("test_a", "test_b"):
    idx = load_test_half(split_dir(cfg), h)
    print(f"{h}: {len(idx)} | per class {np.bincount(y_te[idx], minlength=10).tolist()}")
print(f"wrote {split_dir(cfg)}")
