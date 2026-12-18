"""Teacher-leakage control. The main grid's teacher saw 100 % of real data, so a student at L % real also gets
knowledge of the other (100 - L) % through the pseudo-labels. Here the teacher is V1 at the SAME L % (same
fold, same real images as the student), so any gain over V1 comes from the FAKE images alone.

Per backbone (fold from artifacts/teachers.json), level L (default 20), tau in TAUS:
  1. label FAKE with runs/<bb>_pL_V1_f<k>         -> runs/<bb>_pL_V1_f<k>/pseudo_pool.npz
  2. train C = runs/<bb>_pL_S_tXX_f<k>_TL         (same config as S, only the teacher differs)
  3. Test-B eval of C
  4. table: C vs V1 (FAKE value, no leak) and S vs C (leak share)  -> docs/results/control.md + .json

  python scripts/run_control.py --dry-run
  python scripts/run_control.py                  # both backbones, level 20
  python scripts/run_control.py --backbones cnn --level 40
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from s2r.config import TAUS
from s2r.stats import paired_bootstrap, verdict

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--backbones", default="cnn,resnet18")
ap.add_argument("--level", type=int, default=20)
ap.add_argument("--runs", default="runs")
ap.add_argument("--artifacts", default="artifacts")
ap.add_argument("--logs", default="logs")
ap.add_argument("--out", default="docs/results")
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
assert 0 < a.level < 100, "control needs a V1 run at this level (20, 40, 60 or 80)"

teachers = json.loads((Path(a.artifacts) / "teachers.json").read_text())
runs, lv = Path(a.runs), a.level
Path(a.logs).mkdir(exist_ok=True)


def sh(args: list[str], log: Path) -> None:
    print("  ", " ".join(args), flush=True)
    if a.dry_run:
        return
    with open(log, "w") as f:
        r = subprocess.run([sys.executable, *args], stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        sys.exit(f"FAILED ({r.returncode}): {' '.join(args)}\n  see {log}")


def correct(run: Path) -> np.ndarray:
    d = np.load(run / "probs_test_b_clean.npz")
    return d["probs"].argmax(1) == d["y"]


tag = lambda tau: f"t{round(tau * 100):02d}"  # noqa: E731
rows = []
for bb in a.backbones.split(","):
    f = teachers[bb]["fold"]
    v1 = runs / f"{bb}_p{lv}_V1_f{f}"
    if not (v1 / "summary.json").exists():
        sys.exit(f"{v1} not trained: run scripts/run_grid.py first")
    print(f"{bb}: control teacher {v1}")
    if not (v1 / "pseudo_pool.npz").exists():
        sh(["scripts/pseudo_label.py", "--teacher", str(v1)], Path(a.logs) / f"label_{v1.name}.log")
    for sp in ("test_b",):
        if not (v1 / f"probs_{sp}_clean.npz").exists():
            sh(["scripts/eval.py", "--run", str(v1), "--split", sp], Path(a.logs) / f"eval_{v1.name}_{sp}.log")
    for tau in TAUS:
        name = f"{bb}_p{lv}_S_{tag(tau)}_f{f}_T{lv}"
        c = runs / name
        if not (c / "summary.json").exists():
            sh(["scripts/train.py", "--config", "configs/s.yaml", f"backbone={bb}", f"fold={f}", f"level={lv}",
                f"tau={tau}", f"teacher_run={v1}", f"run_name={name}"], Path(a.logs) / f"train_{name}.log")
        if not (c / "probs_test_b_clean.npz").exists():
            sh(["scripts/eval.py", "--run", str(c), "--split", "test_b"], Path(a.logs) / f"eval_{name}_test_b.log")
        if a.dry_run:
            continue
        s = runs / f"{bb}_p{lv}_S_{tag(tau)}_f{f}"          # main-grid student (UB teacher)
        c_c, c_v1 = correct(c), correct(v1)
        fake = paired_bootstrap(c_c, c_v1, a.n_boot, seed=0)
        row = {"backbone": bb, "real_pct": lv, "tau": tau, "control": name,
               "acc_control": fake["acc_a"], "acc_v1": fake["acc_b"],
               "fake_diff": fake["diff"], "fake_ci": [fake["ci_low"], fake["ci_high"]],
               "fake_verdict": verdict(fake["diff"], fake["ci_low"], fake["ci_high"]),
               "kept": json.loads((c / "summary.json").read_text())["pool"]["kept"]}
        if (s / "probs_test_b_clean.npz").exists():
            leak = paired_bootstrap(correct(s), c_c, a.n_boot, seed=0)
            row |= {"acc_s_ub": leak["acc_a"], "leak_diff": leak["diff"], "leak_ci": [leak["ci_low"], leak["ci_high"]]}
        rows.append(row)

if a.dry_run or not rows:
    sys.exit(0)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
prev = out / "control.json"     # keep rows of backbones/levels not run this time
done = {(r["backbone"], r["real_pct"]) for r in rows}
if prev.exists():
    rows = [r for r in json.loads(prev.read_text()) if (r["backbone"], r["real_pct"]) not in done] + rows
rows.sort(key=lambda r: (r["backbone"], r["real_pct"], r["tau"]))
prev.write_text(json.dumps(rows, indent=2))
pp = lambda v: f"{v * 100:+.2f}"  # noqa: E731
ci = lambda c: f"[{pp(c[0])}, {pp(c[1])}]"  # noqa: E731
lines = ["# Teacher-leakage control (clean Test-B, paired bootstrap)", "",
         "C = student whose FAKE labels come from V1 at the same real % (a teacher that saw only the student's own real "
         f"images). S = main-grid student, labels from the 100 % UB teacher. Same fold, config and steps. "
         f"CI = 95 %, {a.n_boot} resamples. Rescue/trap rule as in verdict.md.", "",
         "- **C − V1** = value of the FAKE images without teacher leakage.",
         "- **S − C** = extra gain that comes from the stronger teacher (knowledge of the unseen real data).", "",
         "| Backbone | Real % | τ | FAKE kept | V1 | C | C − V1 (pp) | 95 % CI | Verdict | S | S − C (pp) | 95 % CI |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    s_cols = (f"{r['acc_s_ub'] * 100:.2f} | {pp(r['leak_diff'])} | {ci(r['leak_ci'])}"
              if "acc_s_ub" in r else "— | — | —")
    lines.append(f"| {r['backbone']} | {r['real_pct']} | {r['tau']:.2f} | {r['kept']} | {r['acc_v1'] * 100:.2f} | "
                 f"{r['acc_control'] * 100:.2f} | {pp(r['fake_diff'])} | {ci(r['fake_ci'])} | "
                 f"**{r['fake_verdict']}** | {s_cols} |")
(out / "control.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print("wrote", out / "control.md")
