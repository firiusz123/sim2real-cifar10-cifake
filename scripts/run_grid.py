"""Train (and optionally test-evaluate) the whole grid, one run after another. Skips finished runs.

Per backbone, with the teacher and fold from artifacts/teachers.json (scripts/pick_teacher.py):
  V1 (real only + aug)        real 20, 40, 60, 80 %       (100 % = the teacher itself)
  S  (real + FAKE, cap, CE)   real 0, 20, ..., 100 %  x  tau 0, 0.70, 0.90

  python scripts/run_grid.py                       # train everything that is missing
  python scripts/run_grid.py --dry-run             # list the runs only
  python scripts/run_grid.py --backbones cnn
  python scripts/run_grid.py --test                # after training: Test-A/B eval for the final report
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from s2r.config import LEVELS, TAUS

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--backbones", default="cnn,resnet18")
ap.add_argument("--runs", default="runs")
ap.add_argument("--artifacts", default="artifacts")
ap.add_argument("--logs", default="logs")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--test", action="store_true", help="evaluate finished runs on the test halves (final report only)")
a = ap.parse_args()

teachers = json.loads((Path(a.artifacts) / "teachers.json").read_text())
Path(a.logs).mkdir(exist_ok=True)


def grid(bb: str) -> list[tuple[str, list[str]]]:
    t = teachers[bb]
    base = [f"backbone={bb}", f"fold={t['fold']}"]
    out = [(f"{bb}_p{lv}_V1_f{t['fold']}", ["--config", "configs/v1.yaml", f"level={lv}", *base])
           for lv in LEVELS if 0 < lv < 100]
    out += [(f"{bb}_p{lv}_S_t{round(tau * 100):02d}_f{t['fold']}",
             ["--config", "configs/s.yaml", f"level={lv}", f"tau={tau}", f"teacher_run={t['run']}", *base])
            for lv in LEVELS for tau in TAUS]
    return out


def sh(args: list[str], log: Path) -> None:
    with open(log, "w") as f:
        r = subprocess.run([sys.executable, *args], stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        sys.exit(f"FAILED ({r.returncode}): {' '.join(args)}\n  see {log}")


for bb in a.backbones.split(","):
    t = teachers[bb]
    if not (Path(t["run"]) / "pseudo_pool.npz").exists():
        sys.exit(f"{t['run']}/pseudo_pool.npz missing: run scripts/pseudo_label.py --teacher {t['run']}")
    runs = grid(bb)
    todo = [(n, r) for n, r in runs if not (Path(a.runs) / n / "summary.json").exists()]
    print(f"{bb}: teacher {t['run']} | {len(runs)} runs, {len(todo)} to train")
    for n, r in todo:
        print("  train", n, flush=True)
        if not a.dry_run:
            sh(["scripts/train.py", *r], Path(a.logs) / f"train_{n}.log")
    if a.test:
        names = [t["run"].split("/")[-1]] + [n for n, _ in runs]      # teacher = real-only at 100 %
        for n in names:
            run = Path(a.runs) / n
            splits = ["test_b"] if "_S_" in n else ["test_a", "test_b"]
            for sp in splits:
                if (run / f"probs_{sp}_clean.npz").exists():
                    continue
                print("  eval ", n, sp, flush=True)
                if not a.dry_run:
                    sh(["scripts/eval.py", "--run", str(run), "--split", sp, "--artifacts", a.artifacts],
                       Path(a.logs) / f"eval_{n}_{sp}.log")
print("done")
