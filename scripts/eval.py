"""Evaluate one run on clean + all corruptions. Lab 1: --split val only."""
import argparse
from pathlib import Path

import torch

from s2r.data.corruptions import conditions
from s2r.evaluate import evaluate_run

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--run", required=True)
ap.add_argument("--split", default="val", choices=["val", "test_a", "test_b"])
ap.add_argument("--artifacts", default="artifacts")
a = ap.parse_args()
csv = Path(a.artifacts) / "results" / ("val_results.csv" if a.split == "val" else "master_results.csv")
dev = "cuda" if torch.cuda.is_available() else "cpu"
for r in evaluate_run(Path(a.run), a.split, conditions(), dev, csv):
    print(f"{r['condition']:>10}  acc {r['acc']:.4f}  f1 {r['macro_f1']:.4f}  auc {r['macro_auc']:.4f}  ece {r['ece']:.4f}  Δ {r['delta_acc']:+.4f}")
print("appended to", csv)
