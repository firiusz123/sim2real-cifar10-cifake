"""Data quality check: repeated images (exact + near), degenerate images, labels and class balance.
Report in docs/data_quality/. Reports on CIFAR-10 (never changed) and writes the FAKE drop list that load_pool applies.
Run after make_splits.py and prep_fake.py. Exits 1 on hard errors."""
import sys
from pathlib import Path

import torch
from _cli import parse

from s2r.data.quality import run_qc
from s2r.data.store import split_dir

cfg, a = parse(__doc__, lambda ap: ap.add_argument("--near-threshold", type=float, default=0.98,
                                                   help="Pearson r of 16x16 thumbnails; 0.98 = same photo by eye"))
dev = "cuda" if torch.cuda.is_available() else "cpu"
out = Path(cfg.paths.docs) / "data_quality"
s = run_qc(cfg.paths.cifar10, cfg.paths.artifacts, a.near_threshold, dev, split_dir(cfg), report_dir=out)
print(f"exact dup groups {s['exact_dup_groups']} | near dup pairs {s['near_dup_pairs']}")
print(f"across sets: exact {s['exact_cross']} | near {s['near_cross']}")
print(f"CIFAR split leaks: {s['cifar_split_leaks']}")
print(f"FAKE: dropped {s['fake_dropped']} {s['fake_drop_by_reason']} -> kept {s['fake_kept']}")
for w in s["warnings"]:
    print("WARNING:", w)
for e in s["errors"]:
    print("ERROR:", e)
print(f"report: {out / 'report.md'}")
sys.exit(1 if s["errors"] else 0)
