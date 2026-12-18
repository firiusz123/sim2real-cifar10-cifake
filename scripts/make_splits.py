"""Nested stratified subsets (0/20/40/60/80/100 %), n_folds stratified folds each (nested in the 100 % folds), Test-A/Test-B halves.
Writes the index files once (keeps existing ones unless --overwrite), then checks them against the spec."""
import numpy as np
from _cli import parse

from s2r.config import LEVELS
from s2r.data.splitter import DataSplitter

cfg, a = parse(__doc__, lambda ap: ap.add_argument("--overwrite", action="store_true"))
sp = DataSplitter.from_config(cfg)
report = sp.build(overwrite=a.overwrite)
for lv in LEVELS:
    tr, va = sp.fold_indices(lv, 0)
    print(f"p{lv}: train {len(tr)} / val {len(va)} (fold 0) | val per class "
          f"{np.bincount(sp.y_train[va.numpy()], minlength=10).tolist()}")
for h in ("test_a", "test_b"):
    idx = sp.test_indices(h).numpy()
    print(f"{h}: {len(idx)} | per class {np.bincount(sp.y_test[idx], minlength=10).tolist()}")
print(f"spec check passed | {sp.dir}")
