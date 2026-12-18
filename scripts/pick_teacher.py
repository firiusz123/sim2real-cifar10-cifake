"""Pick one teacher per backbone: the UB run (100 % real) with the best val accuracy on its own fold.
Writes artifacts/teachers.json; every student of that backbone uses this teacher and its fold.

  python scripts/pick_teacher.py [--runs runs] [--artifacts artifacts]
"""
import argparse
import json
from pathlib import Path

import yaml

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--runs", default="runs")
ap.add_argument("--artifacts", default="artifacts")
a = ap.parse_args()

cands: dict[str, list[dict]] = {}
for s in sorted(Path(a.runs).glob("*_p100_UB_f*/summary.json")):
    cfg = yaml.safe_load((s.parent / "config.yaml").read_text())
    summ = json.loads(s.read_text())
    cands.setdefault(cfg["backbone"], []).append(
        {"run": str(s.parent), "fold": cfg["fold"], "val_acc": summ["best_val_acc"]})
if not cands:
    raise SystemExit(f"no finished UB runs under {a.runs}/: train the teachers first")

out = {}
for bb, c in sorted(cands.items()):
    best = max(c, key=lambda r: r["val_acc"])     # selection on val only, never on test
    out[bb] = {**best, "candidates": c}
    others = ", ".join(f"f{r['fold']} {r['val_acc']:.4f}" for r in c)
    print(f"{bb:<9} -> {best['run']} (fold {best['fold']}, val {best['val_acc']:.4f}) | all: {others}")
p = Path(a.artifacts) / "teachers.json"
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(out, indent=2))
print("wrote", p)
