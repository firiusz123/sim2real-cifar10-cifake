# Sim2Real: rescue or trap? (CIFAR-10 & CIFAKE)

Plan: [plans/revised_plan.md](plans/revised_plan.md). Code: `src/s2r/`, commands: `scripts/`, configs: `configs/`.

## Setup
```bash
uv sync
```
Data goes in `dataset/` (not committed):
```
dataset/cifar-10-batches-py/        # CIFAR-10, python pickle batches
dataset/cifake/{train,test}/FAKE/    # CIFAKE (REAL folders are never read)
```

## Data prep (run once, in this order)
| Command | Does |
|---|---|
| `uv run python scripts/make_splits.py` | Fixed subsets (5/10/25/100 %), 5 folds each, Test-A/Test-B halves → `artifacts/splits/` |
| `uv run python scripts/jpeg_quality.py` | Finds CIFAKE JPEG quality → `artifacts/jpeg_quality.json` |
| `uv run python scripts/prep_real.py` | Re-encodes CIFAR-10 train at that quality |
| `uv run python scripts/prep_fake.py` | Caches the FAKE pool as one array |
| `uv run python scripts/audit.py [--threshold 0.95]` | Leakage audit → `artifacts/audit/` (report, plots, `flagged.txt`) |
| `uv run python scripts/make_corruptions.py` | Caches noise / JPEG / blur versions of the test set |

## Train
```bash
uv run python scripts/train.py --config configs/<variant>.yaml backbone=<cnn|resnet18> level=<5|10|25> fold=<0-4> [key=value ...]
```
| Config | Variant |
|---|---|
| `v0.yaml` | Real only, no augmentation |
| `v1.yaml` | Real + augmentation (the **teacher**) |
| `v2.yaml` | V1 + all pseudo-labelled FAKE, 1:1. Needs `teacher_run=` |
| `v3.yaml` | V2 + τ ≥ 0.90 filter + per-class cap. Needs `teacher_run=` |
| `v4.yaml` | V3 + Symmetric CE. Needs `teacher_run=` |
| `ub.yaml` | 100 % real (upper bound) |

- `level` = % of real CIFAR-10 used. `fold` = which fifth is the val set (also the seed).
- Any config key can be overridden, e.g. `synth_ratio=4`, `steps="{5: 2000}"`, `run_name=test1`.
- Output: `runs/<backbone>_p<level>_<variant>_f<fold>/` (`best.pt`, `metrics.jsonl`, `summary.json`, `config.yaml`).

All 15 CNN teachers:
```bash
for lv in 5 10 25; do for f in 0 1 2 3 4; do uv run python scripts/train.py --config configs/v1.yaml backbone=cnn level=$lv fold=$f; done; done
```

## Pseudo-label (before V2–V4)
```bash
uv run python scripts/pseudo_label.py --teacher runs/cnn_p5_V1_f0 [--tau 0.90]
```
Writes `pseudo_pool.npz` + `pseudo_diagnostics.json` into the teacher's run folder. The student must use the same backbone, level and fold as its teacher.

## Evaluate
```bash
uv run python scripts/eval.py --run runs/cnn_p5_V1_f0 --split <val|test_a|test_b>
```
- Scores clean + 9 corruptions: acc, macro-F1, macro AUC, ECE, Δ.
- Saves `probs_<split>_<condition>.npz` in the run folder. Adds rows to `artifacts/results/val_results.csv` (val) or `master_results.csv` (test).
- `test_a` → V0, V1, UB. `test_b` → V1, V2–V4. **Use the test splits only for the final report.**

Per-class scores from a saved run:
```bash
uv run python -c "import numpy as np; from sklearn.metrics import classification_report; from s2r.data.cifar import CLASSES; d=np.load('runs/cnn_p5_V0_f0/probs_val_clean.npz'); print(classification_report(d['y'], d['probs'].argmax(1), target_names=CLASSES, digits=3))"
```

## Checks
| Command | Does |
|---|---|
| `uv run pytest` | Unit tests (splits, JPEG, corruptions, models, metrics, filter) |
| `uv run python scripts/smoke.py` | Whole pipeline on real data, tiny budget, prints M1 checklist |
| `uv run python scripts/smoke.py --dummy` | Same on fake look-alike data (no dataset needed) |
