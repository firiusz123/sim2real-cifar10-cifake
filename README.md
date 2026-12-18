# Sim2Real: rescue or trap? (CIFAR-10 & CIFAKE)

**Question:** when real labelled images are scarce, do synthetic images help? We use the CIFAKE FAKE images (no labels), label them with a teacher network, and add them to a CIFAR-10 classifier's training set.

## TL;DR
- **On their own, FAKE images are a trap.** Training on FAKE images only costs 7–14 pp of accuracy against just 20 % of the real data. Frog and deer suffer most.
- **They help only a weak model, with strict filtering.** For a from-scratch CNN at 20 % real, adding confidently labelled FAKE images (τ ≥ 0.90) gives **+2.0 pp**. This holds even when the labelling teacher saw only those same 20 % real images.
- **They do not help a strong model.** For an ImageNet-pretrained ResNet-18, FAKE images give no gain at any real share. Without teacher leakage they slightly hurt it (−1.2 pp at τ 0).
- **Part of the apparent gains was leakage.** With a teacher trained on 100 % real data, the low-τ gains were knowledge of the unseen real images, passed on through the labels. The FAKE images themselves added nothing at low τ.

Full plan: [plans/revised_plan.md](plans/revised_plan.md). Detailed analysis: [docs/results/analysis.md](docs/results/analysis.md). Code: `src/s2r/`, commands: `scripts/`, configs: `configs/`.

## 1. Plan
| Step | What |
|---|---|
| Teachers | Train on **100 % of CIFAR-10** (3-fold CV), for two backbones: a scratch CNN and ResNet-18 (ImageNet weights, 3×3 stem for 32×32). Per backbone, the best fold labels all FAKE images. |
| Students | Train on a real subset (**0, 20, 40, 60, 80, 100 %**) plus the FAKE images, keeping only labels with teacher confidence ≥ **τ ∈ {0, 0.70, 0.90}**. A per-class cap keeps the FAKE set balanced. |
| Baseline | **V1:** the same real subset, without FAKE images. |
| Verdict | Compare S with V1 at the same real %, on clean Test-B, using a paired bootstrap. **Rescue** = gain ≥ 1 pp with a 95 % CI above 0. **Trap** = loss ≥ 1 pp with a CI below 0. Anything else is no effect. |
| Control | Added after the first verdict. The teacher is **V1 at 20 %**, which saw only the student's own real images. This removes teacher leakage (see below). |

> **⚠ Knowledge (context) leakage.** The main-grid teachers saw all 50,000 labelled images, and that knowledge reaches every student through the pseudo-labels. So a gain in the main grid means "synthetic images carry a stronger model's knowledge", not "synthetic data fixes scarcity". The control experiment (section 3.3) separates the two effects at 20 % real.

## 2. What was done
- **Data**
  - The FAKE pool goes from 60,000 to **58,653** images after removing 1,347 duplicates and degenerate images. The leakage audit (ResNet-50 embeddings) flagged 0 FAKE images as near-copies of CIFAR-10.
  - Real images are re-encoded as JPEG q75 to match CIFAKE.
  - The CIFAR-10 test set is split into Test-A and Test-B (5,000 images each).
- **Splits:** nested subsets in 3 folds. Every student validates on fold k of the 100 % split (16,670 images), which its teacher never trained on.
- **Training**
  - 6 teachers, 44 grid runs (V1 + S), and 6 control runs. Every run trains for 20,000 steps.
  - All runs on a backbone use the best teacher's fold: CNN fold 1 (val 88.90 %) and ResNet-18 fold 2 (val 93.18 %).
- **Evaluation:** Test-B (clean plus 9 corruptions) is used once, at the end. Checkpoints are picked on val.

## 3. Results

### 3.1 Teachers (val, 3-fold CV)
| Backbone | Fold 0 | Fold 1 | Fold 2 | Mean | Test-B (best fold) |
|---|---|---|---|---|---|
| Scratch CNN | 88.52 % | 88.90 % | 88.82 % | **88.75 %** | 89.58 % |
| ResNet-18 (ImageNet, 3×3 stem) | 92.71 % | 92.92 % | 93.18 % | **92.93 %** | 93.82 % |

| Scratch CNN | ResNet-18 |
|---|---|
| ![CNN teacher confusion matrix](docs/figures/cm_cnn_teacher_val.png) | ![ResNet-18 teacher confusion matrix](docs/figures/cm_resnet18_teacher_val.png) |

- Both teachers are weakest on **cat ↔ dog**, then bird. Vehicles are close to perfect.
- The teachers' confidence also decides how much FAKE data survives the filter:

  | FAKE images kept after τ and the per-class cap | τ 0 | τ 0.70 | τ 0.90 |
  |---|---|---|---|
  | CNN teacher (100 %) | 41,600 | 27,110 | 15,770 |
  | ResNet-18 teacher (100 %) | 44,970 | 39,480 | 32,190 |

- *Dog* is always the rarest class, so it sets the cap.

### 3.2 Experiment 1: real share × τ (teacher = 100 % real)
![Test-B accuracy vs real share](docs/figures/results_accuracy_vs_real.png)

![Accuracy change vs V1](docs/figures/results_delta_heatmap.png)

Test-B accuracy (%). In the V1 column, 100 % is the teacher and 0 % uses V1 at 20 %.

| Real % | CNN V1 | CNN S τ0 | CNN S τ0.70 | CNN S τ0.90 | ResNet V1 | ResNet S τ0 | ResNet S τ0.70 | ResNet S τ0.90 |
|---|---|---|---|---|---|---|---|---|
| 0 | (82.64) | 75.30 ▼ | 72.08 ▼ | 68.38 ▼ | (90.12) | 80.58 ▼ | 80.38 ▼ | 77.24 ▼ |
| 20 | 82.64 | 84.00 ▲ | **84.70** ▲ | 84.64 ▲ | 90.12 | 89.60 | 90.20 | **90.52** |
| 40 | 86.82 | 86.28 | 87.06 | **87.84** ▲ | 91.54 | 91.74 | **92.34** | 91.92 |
| 60 | **88.22** | 86.92 ▼ | 87.48 | 88.00 | **92.68** | 92.26 | 92.70 | 92.58 |
| 80 | 88.34 | 88.22 | 88.42 | **89.46** ▲ | 93.36 | 93.02 | **93.40** | 93.22 |
| 100 | **89.58** | 88.02 ▼ | 88.86 | 89.08 | **93.82** | 93.60 | 93.64 | 93.64 |

▲ rescue, ▼ trap (paired bootstrap, 95 % CI). Full table with CIs: [docs/results/verdict.md](docs/results/verdict.md).

**Conclusions**
- **0 % real is a trap for both backbones.** More FAKE data (τ 0) beats cleaner FAKE data when there is no real data.
- **CNN gains only where real data is scarce (20 %).** It closes about 30 % of the gap to the teacher. Only the τ 0.70 and τ 0.90 cells at 20 % stay significant after correcting for the 36 tests. The ▲ at 40 % and 80 % are weak evidence.
- **ResNet-18 shows no effect at any real share with real data.** ImageNet pretraining already gives 90 % at 20 % real.
- **High real share:** FAKE data dilutes the real images within the fixed step budget, and no student beats its teacher.
- **For the CNN, a higher τ is better whenever real data is present.** The CNN teacher is confident on only 57 % of the pool, so its low-confidence labels are noisy.

### 3.3 Experiment 2: leakage control (teacher = V1 at 20 % real)
Same students, but the FAKE labels come from a teacher that saw only the student's own 20 % real images. **C − V1** = what the FAKE images add on their own. **S − C** = what the full-data teacher adds.

| Backbone | τ | V1 | C (20 % teacher) | S (100 % teacher) | C − V1 | S − C |
|---|---|---|---|---|---|---|
| CNN | 0.00 | 82.64 | 82.66 | 84.00 | +0.0 | **+1.3** |
| CNN | 0.70 | 82.64 | 83.44 | 84.70 | +0.8 | **+1.3** |
| CNN | 0.90 | 82.64 | **84.64** | 84.64 | **+2.0 ▲** | +0.0 |
| ResNet-18 | 0.00 | 90.12 | 88.88 | 89.60 | **−1.2 ▼** | +0.7 |
| ResNet-18 | 0.70 | 90.12 | 89.28 | 90.20 | −0.8 | **+0.9** |
| ResNet-18 | 0.90 | 90.12 | 89.86 | 90.52 | −0.3 | +0.7 |

Bold S − C values have a 95 % CI above 0. Full table: [docs/results/control.md](docs/results/control.md).

**Conclusions**
- **CNN at τ 0.90: the gain is real.** A weak teacher gives the same +2.0 pp as the full-data teacher. Confident pseudo-labels on FAKE images act as useful extra training images.
- **CNN at τ ≤ 0.70: the gain was leakage.** With the weak teacher, the FAKE images add nothing.
- **ResNet-18: the FAKE images hurt.** The "no effect" in Experiment 1 was a loss from the FAKE images cancelled by the full-data teacher's knowledge.

### 3.4 Teacher vs student, per class
![Per-class gap student vs teacher](docs/figures/results_per_class_gap.png)

![Confusion matrix differences](docs/figures/results_confusion_diff.png)

- **The gap to the teacher shrinks as real data grows.** It is about −1 pp per class from 80 % real upward.
- **FAKE-only students lose most on frog (−53 / −45 pp) and deer (−41 / −34 pp).** The middle confusion panel shows frogs and deer being called bird, cat and dog. Only 13–20 % of these errors repeat the teacher's mistakes. So they come from FAKE frogs and deer looking unlike the real ones (domain gap), not from label noise.
- **The real CNN rescue (left panel) fixes animal confusions.** Dog +5, deer +4, horse +4, bird +3 on the diagonal, and fewer dog→bird/cat and horse→cat mistakes.
- **The ResNet trap (right panel)** adds cat→dog and bird→cat mistakes. The FAKE images blur the fine animal boundaries that pretraining had already learned.

### 3.5 Robustness (Test-B, corrupted)
- **FAKE data helps ResNet-18 with blur.** At blur σ 1.0 and 60–80 % real, accuracy goes from 0.46 (V1) to 0.55 (S, τ 0.90). CIFAKE images are smooth.
- **FAKE data hurts both backbones with strong noise.** CNN at noise σ 0.2 and 80 % real goes from 0.27 to 0.21. CNN control C at 20 % and τ 0.90 goes from 0.21 to 0.15.
- **Calibration is unchanged** for S runs (ECE 0.01–0.05). It is worse for FAKE-only runs (ECE up to 0.09).

### 3.6 Limitations
- **One seed per cell.** The bootstrap covers only test-sampling noise, so differences under about 1 pp are not reliable.
- **Val shows a smaller gain.** For CNN C at τ 0.90 versus V1, val (16,670 images) shows +0.3 pp, while Test-B shows +2.0 pp. Treat +2 pp as an optimistic estimate.
- **τ and FAKE set size are confounded.** The per-class cap ties τ to the number of FAKE images, and the fixed step budget ties that number to how many real images the student sees.
- **Test ↔ train near-duplicates.** CIFAR-10 itself has 98 semantic near-twins across Test-A and Test-B (49 per half). They are reported, not removed.
- The control was **not decided in advance**. It was added after the first verdict, so it is exploratory.

Figures: `uv run python scripts/plot_results.py` → `docs/figures/results_*.png`.

---

# Reproduce

### Setup
```bash
uv sync
```
Data goes in `dataset/` (not committed):
```
dataset/cifar-10-batches-py/        # CIFAR-10, python pickle batches
dataset/cifake/{train,test}/FAKE/    # CIFAKE (REAL folders are never read)
```

### Data prep (run once, in this order)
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

### Train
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

### Cross-validation report (teachers)
```bash
uv run python scripts/cv_report.py
```
Scores every `*_p100_UB_f*` run (CNN and ResNet-18) on its own val fold, clean + 9 corruptions, and checks the
splits/JPEG pool are the ones used in training → `artifacts/results/cv_teachers/` (`report.md`, figures, `cv_folds.csv`).
Validation folds only; the test halves stay untouched.

### Pseudo-label diagnostics
Optional: label the FAKE pool with all 6 teachers and compare them (agreement, class balance, set sizes) → `artifacts/results/pseudo_labels/`:
```bash
uv run python scripts/pseudo_summary.py
```
```bash
uv run python scripts/pseudo_label.py --teacher runs/cnn_p100_UB_f0 [--tau 0.90]
```
Writes `pseudo_pool.npz` + `pseudo_diagnostics.json` into the teacher's run folder. Students only use the pool of their backbone's best-fold teacher, with that teacher's fold.

### Evaluate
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

Teacher-leakage control (added after the verdict, see `docs/results/analysis.md`): FAKE labelled by V1 at 20 % real (a teacher that saw only the student's own real images), then S retrained at 20 % → `docs/results/control.md`. C − V1 = value of the FAKE images alone; S − C = gain from the full-data teacher:
```bash
uv run python scripts/run_control.py
```

Per-class scores from a saved run:
```bash
uv run python -c "import numpy as np; from sklearn.metrics import classification_report; from s2r.data.cifar import CLASSES; d=np.load('runs/cnn_p40_V1_f1/probs_val_clean.npz'); print(classification_report(d['y'], d['probs'].argmax(1), target_names=CLASSES, digits=3))"
```

### Checks
| Command | Does |
|---|---|
| `uv run pytest` | Unit tests (splits, JPEG, corruptions, models, metrics, filter, pooled stream, bootstrap) |
| `uv run python scripts/smoke.py` | Whole pipeline on real data, tiny budget, prints M1 checklist |
| `uv run python scripts/smoke.py --dummy` | Same on fake look-alike data (no dataset needed) |
