# Sim2Real: rescue or trap? (CIFAR-10 & CIFAKE)

Plan: [plans/revised_plan.md](plans/revised_plan.md). Code: `src/s2r/`, commands: `scripts/`, configs: `configs/`.

> **⚠ Assumption: knowledge (context) leakage.** The pseudo-labelling teachers are the **UB models, trained on 100 % of CIFAR-10** (CNN and ResNet-18). Per backbone, the best of the 3 fold teachers labels the FAKE images once. The students train on a real subset (0–100 %) plus those FAKE images. The teacher's knowledge of all 50,000 labelled images therefore leaks into the students through the pseudo-labels: they are not truly label-scarce. Any gain over V1 mixes the effect of the synthetic images with distillation of the full-data teacher, and the two can't be separated. Read every result as *"synthetic images carry a stronger model's knowledge"*, not *"synthetic data rescues a data-scarce setting"*.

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
| `uv run python scripts/make_splits.py [--overwrite]` | Nested subsets (0/20/40/60/80/100 %), 3 folds each (nested in the 100 % folds), Test-A/Test-B halves → `artifacts/splits/` |
| `uv run python scripts/jpeg_quality.py` | Finds CIFAKE JPEG quality → `artifacts/jpeg_quality.json` |
| `uv run python scripts/prep_real.py` | Re-encodes CIFAR-10 train at that quality |
| `uv run python scripts/prep_fake.py` | Caches the FAKE pool as one array |
| `uv run python scripts/quality.py [--near-threshold 0.98]` | Data quality check → `artifacts/quality/` (report, plots, `fake_drop.txt`): exact + near-duplicate images inside and across sets, degenerate images, labels, class balance. CIFAR-10 is only reported; repeated / degenerate FAKE images are dropped |
| `uv run python scripts/audit.py [--threshold 0.95] [--reuse]` | Leakage audit: semantic near-copies (ResNet-50 embeddings) of FAKE vs CIFAR-10 **test** and **train** (CV val folds) → `artifacts/audit/` (report, plots, `flagged.txt` + reasons in `flagged.tsv`). Test vs train is reported only. `--reuse` re-cuts at a new threshold without re-embedding |
| `uv run python scripts/make_corruptions.py` | Caches noise / JPEG / blur versions of the test set |

Torch view of the splits (same index files as training uses):
```python
from s2r.data.splitter import DataSplitter
sp = DataSplitter.from_config(cfg)          # sp.verify() re-checks the spec
ds = sp.datasets(level=40, fold=1, train_tf=..., eval_tf=...)  # ds.train / ds.val (100 % fold) / ds.test_a / ds.test_b
pool = sp.fake_pool()                       # FAKE, after the audit + quality drop lists
```

## Experiment design (rev. 4)
- **Teachers:** UB (100 % real), 3 folds × 2 backbones. **One teacher per backbone** = best val accuracy (`pick_teacher.py`).
- **V1:** real subset + augmentation at 20, 40, 60, 80 % (100 % = the teacher).
- **S (student):** real subset (0–100 %) + teacher-labelled FAKE set at τ ∈ {0, 0.70, 0.90}, per-class cap, CE. Real and FAKE are **pooled** into one dataset.
- Every run uses the teacher's fold: trains on the fold-k part of its level, validates on fold k of the 100 % split. 20,000 steps each. 44 runs.

## Train
Teachers first (6 runs), then pick the best fold per backbone and label the FAKE pool with it:
```bash
for bb in cnn resnet18; do for f in 0 1 2; do uv run python scripts/train.py --config configs/ub.yaml backbone=$bb fold=$f; done; done
```
```bash
uv run python scripts/pick_teacher.py              # -> artifacts/teachers.json
```
```bash
uv run python scripts/pseudo_label.py --teacher runs/cnn_p100_UB_f1
uv run python scripts/pseudo_label.py --teacher runs/resnet18_p100_UB_f2
```
Then the whole grid (skips finished runs; logs in `logs/`):
```bash
uv run python scripts/run_grid.py [--dry-run] [--backbones cnn]
```
One run by hand:
```bash
uv run python scripts/train.py --config configs/s.yaml backbone=cnn level=40 fold=1 tau=0.7 teacher_run=runs/cnn_p100_UB_f1
```
| Config | Run |
|---|---|
| `v1.yaml` | Real subset + augmentation (reference for the rescue/trap verdict) |
| `s.yaml` | Real subset + pseudo-labelled FAKE, pooled, per-class cap. Needs `teacher_run=`, `tau=`, the teacher's `fold=` |
| `ub.yaml` | 100 % real (upper bound and the **teacher**) |

- `level` = % of real CIFAR-10 used (0, 20, 40, 60, 80, 100; 0 only for S). `fold` = the teacher's fold (also the seed).
- Any config key can be overridden, e.g. `steps="{40: 2000}"`, `run_name=test1`.
- Output: `runs/<backbone>_p<level>_V1_f<fold>/`, `runs/<backbone>_p<level>_S_t<τ×100>_f<fold>/` (`best.pt`, `metrics.jsonl`, `summary.json`, `config.yaml`).

## Cross-validation report (teachers)
```bash
uv run python scripts/cv_report.py
```
Scores every `*_p100_UB_f*` run (CNN and ResNet-18) on its own val fold, clean + 9 corruptions, and checks the
splits/JPEG pool are the ones used in training → `artifacts/results/cv_teachers/` (`report.md`, figures, `cv_folds.csv`).
Validation folds only; the test halves stay untouched.

## Pseudo-label diagnostics
Optional: label the FAKE pool with all 6 teachers and compare them (agreement, class balance, set sizes) → `artifacts/results/pseudo_labels/`:
```bash
uv run python scripts/pseudo_summary.py
```
```bash
uv run python scripts/pseudo_label.py --teacher runs/cnn_p100_UB_f0 [--tau 0.90]
```
Writes `pseudo_pool.npz` + `pseudo_diagnostics.json` into the teacher's run folder. Students only use the pool of their backbone's best-fold teacher, with that teacher's fold.

## Evaluate
```bash
uv run python scripts/eval.py --run runs/cnn_p40_V1_f1 --split <val|test_a|test_b>
```
- Scores clean + 9 corruptions: acc, macro-F1, macro AUC, ECE, Δ.
- Saves `probs_<split>_<condition>.npz` in the run folder. Adds rows to `artifacts/results/val_results.csv` (val) or `master_results.csv` (test).
- `test_a` → V1, UB. `test_b` → V1, UB, S. **Use the test splits only for the final report.**

Final report: test-evaluate the whole grid, then the rescue/trap table (paired bootstrap, S vs V1 at the same real %) → `docs/results/verdict.md`:
```bash
uv run python scripts/run_grid.py --test
```
```bash
uv run python scripts/verdict.py
```

Per-class scores from a saved run:
```bash
uv run python -c "import numpy as np; from sklearn.metrics import classification_report; from s2r.data.cifar import CLASSES; d=np.load('runs/cnn_p40_V1_f1/probs_val_clean.npz'); print(classification_report(d['y'], d['probs'].argmax(1), target_names=CLASSES, digits=3))"
```

## Checks
| Command | Does |
|---|---|
| `uv run pytest` | Unit tests (splits, JPEG, corruptions, models, metrics, filter, pooled stream, bootstrap) |
| `uv run python scripts/smoke.py` | Whole pipeline on real data, tiny budget, prints M1 checklist |
| `uv run python scripts/smoke.py --dummy` | Same on fake look-alike data (no dataset needed) |

## Results so far

### Teachers (UB, 100 % real CIFAR-10, 3-fold CV)
Scores are on each fold's **validation** set (16,660–16,670 images); the test halves are kept for the final report. Runs: `runs/<backbone>_p100_UB_f<fold>/`, full numbers in `artifacts/results/val_results.csv`.

| Backbone | Fold 0 | Fold 1 | Fold 2 | Mean | Train time / fold |
|---|---|---|---|---|---|
| Scratch CNN | 88.52 % | 88.90 % | 88.82 % | **88.75 %** | ~1.5 min |
| ResNet-18 (ImageNet, 3×3 stem) | 92.71 % | 92.92 % | 93.18 % | **92.93 %** | ~5 min |

Robustness (val accuracy, mean of 3 folds):

| Condition | CNN | ResNet-18 |
|---|---|---|
| clean | 88.8 % | 92.9 % |
| noise σ 0.05 / 0.10 / 0.20 | 84.1 / 66.3 / 25.0 % | 89.6 / 71.8 / 22.5 % |
| JPEG q 50 / 30 / 15 | 82.9 / 83.5 / 73.2 % | 87.9 / 87.3 / 72.4 % |
| blur σ 0.5 / 1.0 / 1.5 | 87.2 / 54.8 / 31.9 % | 92.0 / 57.5 / 24.8 % |

ResNet-18 is better on clean and mildly corrupted data; at the strongest level of each corruption the CNN holds up slightly better.

### Teacher confusion matrices (val, row-normalised, mean of 3 folds)

| Scratch CNN | ResNet-18 |
|---|---|
| ![CNN teacher confusion matrix](docs/figures/cm_cnn_teacher_val.png) | ![ResNet-18 teacher confusion matrix](docs/figures/cm_resnet18_teacher_val.png) |

Both teachers are weakest on **cat ↔ dog** (ResNet-18: dog→cat 8.6 %, cat→dog 8.0 %), then bird. Vehicles are near-perfect. Expect the pseudo-labels of FAKE cats and dogs to be the noisiest, and the τ ≥ 0.90 filter to keep the fewest of them.
