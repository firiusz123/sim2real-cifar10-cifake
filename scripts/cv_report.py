"""Cross-validation report for the UB teachers (CNN + ResNet-18): each fold's model on its own val fold,
clean + 9 corruptions -> docs/teacher_cv/ (report.md, figures, cv_folds.csv, summary.json);
per-image val probabilities -> artifacts/results/cv_teachers/."""
from pathlib import Path

import torch
from _cli import parse

from s2r.cv_report import LABEL, run

cfg, a = parse(__doc__, lambda ap: ap.add_argument("--out", default=None))
art = Path(cfg.paths.artifacts)
out = Path(a.out) if a.out else Path(cfg.paths.docs) / "teacher_cv"
dev = "cuda" if torch.cuda.is_available() else "cpu"
s = run(Path(cfg.paths.runs), out, dev, probs_dir=art / "results" / "cv_teachers", old_csv=art / "results" / "val_results.csv",
        quality_summary=art / "quality" / "summary.json")
for bb, a_ in s["aggregate"].items():
    c = a_["conds"]["clean"]
    print(f"{LABEL[bb]:22s} {a_['n_folds']} folds | acc {c['acc']['mean']:.4f} ± {c['acc']['std']:.4f} "
          f"[{c['acc']['min']:.4f}-{c['acc']['max']:.4f}] | F1 {c['macro_f1']['mean']:.4f} | ECE {c['ece']['mean']:.4f} "
          f"| tau0.9 keeps {a_['tau_0.9']['coverage']:.3f} @ {a_['tau_0.9']['sel_acc']:.4f}")
print(f"max |acc diff| vs val_results.csv: {s['csv_max_abs_diff']}")
print(f"report: {out / 'report.md'}")
