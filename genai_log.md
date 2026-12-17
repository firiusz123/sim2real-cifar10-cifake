# GenAI usage log

One entry per session where a GenAI tool shaped code, design or text.

| Date | Tool | What it did | What we checked / changed |
|---|---|---|---|
| 2026-12-09 | Claude Code | Reviewed C1 plan, wrote `plans/revised_plan.md` rev. 2 | Design choices agreed by the team (see §9 of the plan) |
| 2026-12-09 | Claude Code | Lab 1 code skeleton: data splits, JPEG matching, leakage audit, corruptions, models, train/eval harness, pseudo-label pipeline, tests | Smoke test + pytest; team to review every module before Lab 2 |
| 2026-12-16 | Claude Code | Plan rev. 3: full-data (UB) teacher, knowledge-leakage assumption in plan + README; teacher matching in code | Design change requested by the team; pytest passes |
| 2026-12-16 | Claude Code | Torch `DataSplitter` (spec checks on index files) and data quality check (exact/near duplicates, degenerate images, FAKE drop list); near-dup threshold 0.98 chosen by eye on sample pairs | pytest + dummy smoke pass; quality report on real data reviewed |
| 2026-12-16 | Claude Code | Leakage audit extended: FAKE vs CIFAR-10 train (val folds) as well as test; test vs train reported; `--reuse` | Ran on real data: 0 FAKE flagged at 0.95 (max 0.93); team to fill the visual verdict |
| 2026-12-16 | Claude Code | 3-fold cross-validation report for the 6 UB teachers (CNN, ResNet-18): val inference clean + corruptions, per-class, calibration, τ coverage, learning curves | Reproduces `val_results.csv` to < 0.0001 pp; data identity checked via train-fold normalisation; team to review findings |
| 2026-12-16 | Claude Code | Pseudo-labelled the FAKE pool (58,653 after audit + quality) with all 6 UB teachers; `pseudo_summary.py` (agreement, class balance, set sizes) | Student pool loading checked for V2 and V3; pseudo-label code unchanged |
| 2026-12-17 | Claude Code | Plan rev. 4: best-fold teacher per backbone, real share 0–100 %, τ ∈ {0, 0.7, 0.9} + cap, pooled real + FAKE stream, paired-bootstrap verdict; pick_teacher / run_grid / verdict scripts; tests | Design chosen by the team; pytest, dummy smoke test and three short real runs checked |
