"""Rescue-or-trap table: every student S vs the real-only V1 at the same real % (0 % real: vs V1 at 20 %),
on clean Test-B, with a paired bootstrap CI. Needs the test evals (scripts/run_grid.py --test).

  python scripts/verdict.py [--n-boot 2000]   -> docs/results/verdict.md + verdict.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from s2r.config import LEVELS, TAUS
from s2r.stats import gap_closed, paired_bootstrap, verdict

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--runs", default="runs")
ap.add_argument("--artifacts", default="artifacts")
ap.add_argument("--out", default="docs/results")
ap.add_argument("--n-boot", type=int, default=2000)
a = ap.parse_args()

teachers = json.loads((Path(a.artifacts) / "teachers.json").read_text())


def correct(run: Path) -> np.ndarray:
    p = run / "probs_test_b_clean.npz"
    if not p.exists():
        raise SystemExit(f"{p} missing: run scripts/run_grid.py --test")
    d = np.load(p)
    return d["probs"].argmax(1) == d["y"]


rows = []
for bb, t in teachers.items():
    f, runs = t["fold"], Path(a.runs)
    c_teacher = correct(Path(t["run"]))
    for lv in LEVELS:
        ref_lv = lv if lv > 0 else min(x for x in LEVELS if x > 0)
        ref = Path(t["run"]) if ref_lv == 100 else runs / f"{bb}_p{ref_lv}_V1_f{f}"
        c_ref = correct(ref)
        for tau in TAUS:
            s = runs / f"{bb}_p{lv}_S_t{round(tau * 100):02d}_f{f}"
            if not (s / "summary.json").exists():
                continue
            c_s = correct(s)
            b = paired_bootstrap(c_s, c_ref, a.n_boot, seed=0)
            rows.append({"backbone": bb, "real_pct": lv, "tau": tau, "ref": ref.name, **b,
                         "verdict": verdict(b["diff"], b["ci_low"], b["ci_high"]),
                         "gap_closed": gap_closed(b["acc_a"], b["acc_b"], float(c_teacher.mean())),
                         "teacher_acc": float(c_teacher.mean())})

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
(out / "verdict.json").write_text(json.dumps(rows, indent=2))
pct = lambda v: f"{v * 100:.2f}"  # noqa: E731
lines = ["# Rescue or trap: students vs real-only (clean Test-B, paired bootstrap)", "",
         f"Student S (real subset + pseudo-labelled FAKE, per-class cap, CE) vs V1 (same real subset, no FAKE). "
         f"0 % real is compared with V1 at {min(x for x in LEVELS if x > 0)} %. CI = 95 % percentile, "
         f"{a.n_boot} resamples of the {rows[0]['n'] if rows else 0} Test-B images. "
         "Rescue = gain ≥ 1 pp and CI > 0; trap = loss ≥ 1 pp and CI < 0. "
         "Gap closed = (S − V1) / (teacher − V1).", "",
         "| Backbone | Real % | τ | S acc | V1 acc | Δ (pp) | 95 % CI (pp) | Verdict | Gap closed |",
         "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    g = "—" if r["gap_closed"] is None else f"{r['gap_closed'] * 100:.0f} %"
    lines.append(f"| {r['backbone']} | {r['real_pct']} | {r['tau']:.2f} | {pct(r['acc_a'])} | {pct(r['acc_b'])} | "
                 f"{r['diff'] * 100:+.2f} | [{r['ci_low'] * 100:+.2f}, {r['ci_high'] * 100:+.2f}] | "
                 f"**{r['verdict']}** | {g} |")
(out / "verdict.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print("wrote", out / "verdict.md")
