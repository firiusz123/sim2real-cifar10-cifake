"""Lab 1 smoke test + M1 checklist. Runs the whole pipeline end to end on tiny budgets.

  python scripts/smoke.py                          # real data in dataset/
  python scripts/smoke.py --dummy                  # synthetic look-alike data (no dataset needed)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--dummy", action="store_true")
ap.add_argument("--root", default=None, help="working dir for artifacts/runs (default: smoke_out/ when --dummy)")
ap.add_argument("--backbones", default="cnn,resnet18")
ap.add_argument("--student-tau", type=float, default=0.5, help="smoke teachers are weak: lower tau so the cap is non-empty")
a = ap.parse_args()

if a.dummy:
    root = Path(a.root or "smoke_out")
    data = root / "data"
    if not data.exists():
        subprocess.run([sys.executable, "scripts/make_dummy_data.py", str(data)], check=True)
    paths = [f"paths.cifar10={data}/cifar10", f"paths.cifake={data}/cifake",
             f"paths.artifacts={root}/artifacts", f"paths.runs={root}/runs", f"paths.docs={root}/docs"]
    art, runs, docs = root / "artifacts", root / "runs", root / "docs"
else:
    paths, art, runs, docs = [], Path("artifacts"), Path("runs"), Path("docs")


def run(script, *args):
    cmd = [sys.executable, f"scripts/{script}", *args]
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


audit_args = ["--threshold", "0.995"] if a.dummy else []   # dummy images are near-identical blobs
run("make_splits.py", *paths)
run("jpeg_quality.py", *paths)
run("prep_real.py", *paths)
run("prep_fake.py", *paths)
run("quality.py", *paths)
run("audit.py", *audit_args, *paths)
run("make_corruptions.py", *paths)

shapes = {}
for bb in a.backbones.split(","):
    t_name = f"smoke_{bb}_UB"   # teacher = UB (100 % real data), as in the plan
    run("train.py", "--config", "configs/smoke.yaml", "variant=UB", "level=100", f"backbone={bb}",
        f"run_name={t_name}", *paths)
    run("eval.py", "--run", str(runs / t_name), "--split", "val", "--artifacts", str(art))
    run("pseudo_label.py", "--teacher", str(runs / t_name))
    s_name = f"smoke_{bb}_S"    # student = real 20 % + pseudo-labelled FAKE, pooled
    run("train.py", "--config", "configs/smoke.yaml", "variant=S", "synth=true", "class_cap=true",
        f"tau={a.student_tau}", f"teacher_run={runs / t_name}", f"backbone={bb}", f"run_name={s_name}",
        "steps={20: 50}", *paths)
    run("eval.py", "--run", str(runs / s_name), "--split", "val", "--artifacts", str(art))
    shapes[bb] = json.loads((runs / t_name / "summary.json").read_text())

# ---------- M1 checklist ----------
import csv  # noqa: E402
rows = list(csv.DictReader(open(art / "results" / "val_results.csv")))
jq = json.loads((art / "jpeg_quality.json").read_text())
norms = {bb: (s["mean"], s["std"]) for bb, s in shapes.items()}
checks = {
    "leakage audit report": (docs / "leakage_audit" / "report.md").exists(),
    "data quality report, no errors": (docs / "data_quality" / "report.md").exists()
    and not json.loads((art / "quality" / "summary.json").read_text())["errors"],
    f"JPEG quality fixed (q={jq['quality']}, {jq['share_at_mode']:.0%} of files)": jq["share_at_mode"] > 0.9,
    "same normalisation across backbones": len({json.dumps(v) for v in norms.values()}) == 1,
    "eval rows: clean + 9 corruptions per run, no NaN": len(rows) >= 10 and all(
        r[k] not in ("", "nan") for r in rows for k in ("acc", "macro_f1", "macro_auc", "ece")),
    "pseudo pool + diagnostics written": all((runs / f"smoke_{bb}_UB" / f).exists()
                                             for bb in shapes for f in ("pseudo_pool.npz", "pseudo_diagnostics.json")),
    "students saw real + synthetic images": all(
        (lambda s: s["seen_synth"] > 0 and s["seen_real"] > 0)(json.loads((runs / f"smoke_{bb}_S" / "summary.json").read_text()))
                                        for bb in shapes),
}
print("\n=== M1 checklist ===")
for k, ok in checks.items():
    print(f"[{'x' if ok else ' '}] {k}")
sys.exit(0 if all(checks.values()) else 1)
