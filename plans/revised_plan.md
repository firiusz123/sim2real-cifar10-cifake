# Sim2Real Rescue or Trap? — Revised Project Plan (C1, rev. 4)

**Course:** Advanced AI Models in Engineering · Theme 5.6 — Learning from Sparse, Noisy, or Imperfect Data
**Datasets:** CIFAR-10 & CIFAKE (FAKE half only) · **Team:** Student A & Student B · **Schedule:** Planning + Labs 1–3 + Lab 4 Defense

This document revises the original plan (`plans/overview/Project Plan - Sim2Real Rescue or Trap (CIFAR-10 & CIFAKE).pdf`). Section 9 lists every change and why it was made.

---

## 1. Objective & Scope

**Engineering question.** As the share of labelled real data shrinks (100, 80, 60, 40, 20, 0% of CIFAR-10), does adding diffusion-generated images (CIFAKE FAKE, Stable Diffusion v1.4), labelled by our own model, improve performance on **real** data? Or do domain shift and pseudo-label noise make it worse?

**Design idea: full-data teacher.** CIFAKE has no class labels. A **teacher** is trained on the **full CIFAR-10 training set** (100%, the UB model); per backbone, the **best of the 3 fold teachers** (by its own val accuracy) labels the FAKE images once. A **student** of the same architecture is trained on a real subset (0–100%) + pseudo-labelled fake data, at three fake filter levels. The core question is:

> *Can a small labelled real set plus synthetic images, labelled by a model that has seen plenty of real data, get close to that model's performance? Or do domain shift and pseudo-label noise get in the way?*

> **⚠ Assumption: knowledge (context) leakage.** The teacher has seen all 50,000 labelled CIFAR-10 training images, so its pseudo-labels carry knowledge from far more labelled data than the scarce student is supposed to have. The student is therefore **not** truly label-scarce; any gain over V1 is a mix of (a) the new synthetic image content and (b) **distillation of the full-data teacher's knowledge through the FAKE images**. The study cannot separate the two. All results must be read as *"synthetic images as a carrier for a stronger model's knowledge"*, not as *"synthetic data rescues a genuinely data-scarce setting"*. This is a deliberate choice: it gives the best possible pseudo-labels, at the cost of a clean scarcity claim.

**Two separate studies.** The design runs once with a **scratch CNN** and once with an **ImageNet-pretrained ResNet-18**. Teacher and student always share the architecture, so no cross-architecture distillation takes place. Comparing the two studies shows how teacher quality and backbone affect whether synthetic data is a rescue or a trap.

**Success criteria.**
- A reproducible benchmark: 3-fold CV for the teachers, one run per student cell (seed = teacher fold).
- A rescue/trap verdict per backbone × real share × τ, using the rule defined in advance in Section 6.
- Clean-to-corrupted robustness drop (Δ).
- A failure-mode analysis.
- An engineering recommendation matrix.

**Non-goals.**
- Training generators.
- Hyperparameter grid searches.
- Vision Transformers.
- Labelling CIFAKE images by hand or with external models (e.g. CLIP).
- Cross-architecture distillation.
- Claiming a genuinely label-scarce result: the full-data teacher leaks knowledge into the students (see the assumption above).

---

## 2. Data

| Item | Decision |
|---|---|
| Real training subsets | Stratified **0, 20, 40, 60, 80, 100%** of CIFAR-10 train (0 to 5,000/class), nested. **One fixed subset per level**, saved as an index file and shared by every run. |
| Validation set | **3-fold stratified CV of the 100% set** trains the 3 UB teachers. Folds are nested: every image keeps its 100% fold at every level. A run with fold *k* trains on the fold-*k* train part of its level and validates on **fold *k* of the 100% split** (≈16,670 images, the same for every level). The fold-*k* teacher never trained on it, and 0% real still has a val set. Validation is for checkpoint choice only. |
| Test sets | Official CIFAR-10 test set (10,000 images), split once into two fixed, stratified, disjoint halves: **Test-A** (5,000, 500/class) for the real-only models (V1, UB) and **Test-B** (5,000) for the students (S). V1 and UB are also scored on Test-B, so the rescue/trap verdict and the gap-closed ratio use the same images. Never used for any selection. |
| Synthetic pool | **CIFAKE FAKE only** (train + test folders, ~60k). An assert in the loader ensures no CIFAKE REAL file is ever read, because CIFAKE REAL *is* CIFAR-10, including its test set. |
| JPEG matching | CIFAKE ships as JPEG. Estimate its quality from the quantization tables (`PIL.Image.open(f).quantization`). **Re-encode all real training and validation images at that quality, for every variant**, so the file format can't act as a real-vs-fake cue. The test set is **not** re-encoded. |
| Leakage audit | Embed all FAKE images and all CIFAR-10 test images with a fixed pretrained network and find each FAKE image's nearest test neighbour. Flag pairs above a cosine-similarity threshold and check the top 20 by eye. Remove flagged FAKE images. Exact hashing is not used, because generated images never match real ones byte for byte. |

---

## 3. Models

| Backbone | Setup |
|---|---|
| Scratch CNN | Lightweight CNN, random initialization for every run (teacher and student). |
| ResNet-18 | ImageNet-pretrained, **3×3 stride-1 conv stem with no max-pool, at 32×32 input**. Full fine-tuning. Every run (teacher and student) starts from the ImageNet weights. |

Students are **never** initialized from their teacher's weights. That would copy the full-data model directly into the student and mix up the effect of the synthetic data with the effect of extra training.

---

## 4. Experimental Matrix (per backbone)

One teacher per backbone: the UB run with the best val accuracy on its own fold (`scripts/pick_teacher.py`: Scratch CNN fold 1, 88.90%; ResNet-18 fold 2, 93.18%). Every run of that backbone uses the teacher's fold (split and seed).

| ID | Run | Real % | FAKE data | Runs |
|---|---|---|---|---|
| V1 | Real subset + classical augmentation (RandomCrop, HorizontalFlip, RandAugment, Mixup/CutMix) | 20, 40, 60, 80 | none | 4 |
| UB | 100% real + augmentation = **the teacher** (also the V1 point at 100%) | 100 | none | — (exists) |
| S | Real subset + pseudo-labelled FAKE set, **pooled** into one dataset, per-class cap, cross-entropy | 0, 20, 40, 60, 80, 100 | τ ∈ {0 (all), 0.70, 0.90} | 18 |

**Pseudo-labelling.** The best-fold UB teacher labels the cleaned FAKE pool (58,653 images) once; all 18 students of that backbone use it. τ keeps labels with confidence ≥ τ, then the **per-class cap** cuts every class to the smallest class count (balanced fakes; the set shrinks). The student's val (fold *k* of the 100% split) is the teacher's held-out fold, so student val accuracy and checkpoint choice are not inflated by the teacher. (The teacher's general knowledge still reaches the students through the FAKE labels; that is the accepted leakage above.)

**Pooling.** Real subset and filtered FAKE set form one dataset, sampled uniformly; the FAKE share of a batch follows the set sizes (e.g. CNN at 40% real, τ 0.90: 13,333 real + 15,770 FAKE → 54% FAKE). At 0% real every batch is FAKE.

**Classical augmentation** is applied from V1 onwards to real and synthetic images alike. No noise, blur or JPEG augmentation is used in training, so the corruption test conditions stay unseen.

**Seeds.** Teachers: 3 folds (0–2), run seed = fold. Students and V1: one run each, on the teacher's fold (seed = that fold). There is no fold-to-fold spread for students; uncertainty comes from a paired bootstrap over test images (Section 6.4).

**Run count.** Per backbone 4 V1 + 18 S = 22 → **44 new runs** (+ the 6 teachers that exist). `scripts/run_grid.py` trains them.

---

## 5. Controls

- **Fixed number of training steps, not epochs.** Every run gets the same budget (20,000 steps), optimizer, LR schedule and batch size. Each run logs the number of real and synthetic images it saw.
- **Normalisation** (mean/std) from the run's own training images (real subset + FAKE set).
- **One evaluation harness** for every checkpoint: same preprocessing, same test set, same corruption suite.
- **Fixed config schema.** Every run is defined by a config file, and its config, git commit and seed are logged with its results.

---

## 6. Evaluation

### 6.1 Test conditions
- **Clean:** CIFAR-10 test halves (Test-A for real-only models, Test-B for students, V1 and UB).
- **Gaussian noise:** σ ∈ {0.05, 0.10, 0.20}, on the [0, 1] pixel scale.
- **JPEG compression:** quality ∈ {50, 30, 15}.
- **Gaussian blur:** σ ∈ {0.5, 1.0, 1.5} (proposed; to be confirmed in Lab 1).

Corruptions are deterministic (seeded) and generated once, then cached.

### 6.2 Metrics (per run, per test condition)
- Accuracy, Macro-F1.
- **Macro ROC-AUC**, one-vs-rest (values only, no ROC curves).
- ECE (15 bins).
- Robustness drop **Δ** = clean − corrupted, per corruption type and severity.

**Per-run artifacts:** softmax probabilities and labels on the run's test set(s) as `.npz` for the clean set and each corruption, so every metric and figure can be recomputed without retraining. One row per run goes into `master_results.csv`.

### 6.3 Pseudo-label diagnostics (no ground truth needed)

| Metric | Meaning |
|---|---|
| Teacher (UB) accuracy on its real validation fold | Teacher quality (exact) |
| Teacher accuracy on real validation images with confidence ≥ 0.90 | Expected precision of the filtered pseudo-labels if there were no domain shift |
| Share of the FAKE pool with confidence ≥ 0.90, compared with the same share on real validation | Label-free sign of domain shift |
| Predicted class distribution of the FAKE pool, before and after filtering | Class imbalance; basis for the per-class cap |

### 6.4 Rescue-or-trap rule (decided in advance)
For each backbone × real share × τ, compare the **student S with the real-only V1 at the same real share** (100%: the teacher; 0%: V1 at 20%) on clean **Test-B**, with a **paired bootstrap** over the 5,000 test images (2,000 resamples, 95% percentile CI of the accuracy difference; `scripts/verdict.py`):

- **Rescue:** S ≥ V1 + 1.0 percentage point **and** the CI is above 0.
- **Trap:** S ≤ V1 − 1.0 percentage point **and** the CI is below 0.
- **No effect:** anything else.

Robustness (mean Δ over all corruptions) gets a separate verdict using the same rule.

**Reading the verdict.** Because of the knowledge leakage, a *rescue* means "the full-data teacher's knowledge reached the student through the FAKE images", not "synthetic data fixes scarcity". A *trap* is the stronger finding: even with near-best pseudo-labels, the synthetic images hurt.

**Leakage control (added after the first verdict, not decided in advance).** At 20 % real, S is retrained with FAKE labels from **V1 at 20 %** (same fold; it trained on exactly the student's real images) instead of the UB teacher: run `C` (`<bb>_p20_S_tXX_f<k>_T20`, `scripts/run_control.py`). C − V1 = what the FAKE images add without teacher leakage; S − C = what the full-data teacher adds. Same paired bootstrap and rule; 6 extra runs. Report it as exploratory.

**Gap closed.** Also report (student − V1) / (teacher − V1) per backbone × real share × τ: the share of the gap to the full-data model that the synthetic route recovers.

### 6.5 Figures
- **Real-share curves:** Test-B accuracy vs. real % (0–100), one line for V1 and one per τ, per backbone, with bootstrap CIs.
- **Headline plot:** real % (x) vs. gap closed (y), one line per backbone and τ.
- Robustness degradation curves (accuracy vs. severity) per corruption type.
- **Confusion matrices** for V1 and the best student, per backbone, at 20% and 60% real.
- **Difference matrices (student − V1)** showing which classes the synthetic data helps or hurts.
-  Grad-CAM is optional, since it is coarse at 32×32
also optional 2D FFT spectra: real vs. FAKE images and clean vs. corrupted test images..

---

## 7. Work Split Across Labs

| Lab | Student A (Data, Baselines & Evaluation) | Student B (CIFAKE Pipeline, Synthetic Runs & Diagnostics) | Sync gate |
|---|---|---|---|
| **Lab 1** (Tasks 7–8, start of 9) | Fixed stratified subsets + validation splits (index files). JPEG re-encoding of real images. Classical augmentation pipeline. Scratch CNN. Shared training/logging harness with the fixed-steps budget. Smoke-test run. | Load the FAKE pool (with the REAL-exclusion assert); estimate JPEG quality. Embedding-based leakage audit. Deterministic corruption suite. ResNet-18 with 3×3 stem. Pseudo-labelling + filtering + per-class-cap pipeline, tested on the smoke-test model. | **M1:** leakage audit report; matching tensor shapes and normalization; JPEG quality confirmed; both models evaluate cleanly on clean + corrupted val; pseudo-label pipeline runs end to end. |
| **Lab 2** (Tasks 9–10) | **First:** train all **UB teachers** (2 backbones × 3 folds = 6 runs), pick the best fold per backbone. Then the 8 V1 runs. Export `results_trackA.csv`. | **Once teachers are picked:** label the FAKE pool with the 2 best teachers + diagnostics (Section 6.3). Run the 36 students. Run the unified clean + corrupted evaluation for all checkpoints → `master_results.csv`. | **M2:** `master_results.csv` complete, no NaNs, every grid cell present; all `.npz` probability files present. |
| **Lab 3** (Tasks 10–11) | Learning curves, headline plot, robustness curves, compute vs. accuracy table. Apply the rescue/trap rule. Draft report Sections 1–5. Run 1 targeted follow-up ablation. | Confusion + difference matrices, pseudo-label diagnostics. Draft report Section 6. Lead the teacher consultation. | **M3:** Sections 1–6 drafted with figures; teacher feedback logged as action items. |
| **Lab 4** (Task 12) | Joint defense: problem framing, controls, learning curves, recommendation matrix. Answers questions on B's work. | Joint defense: leakage audit, synthetic results, failure modes, limitations, GenAI log. Answers questions on A's work. | **M4 (pre-Lab 4):** 7-section report + runnable repo + GenAI note + "who did what"; both students pass the blind code-swap Q&A. |

**Order of work:** subsets & leakage audit → smoke tests → **UB teachers** → pick best fold → pseudo-labelling → V1 and S runs → unified corruption evaluation → bootstrap verdicts → diagnostics & ablation → report.

---

## 8. Tasks 1–12

1. **Select topic:** Theme 5.6, *Sim2Real Rescue or Trap*; get teacher approval.
2. **Aim & scope:** Section 1 of this plan, including the rescue/trap rule (Section 6.4).
3. **Approach:** PyTorch / Torchvision / scikit-learn. Scratch CNN and ResNet-18 (3×3 stem, 32×32). Pseudo-labelling with a same-architecture teacher trained on 100% of CIFAR-10 (knowledge leakage accepted and reported). Metrics: accuracy, Macro-F1, macro ROC-AUC, ECE, Δ.
4. **Experiments:** lock the matrix in Section 4 (V1 × 4 real shares, S × 6 real shares × 3 τ, per backbone; teachers 3 folds × 2 backbones) and the test conditions in Section 6.1.
5. **Order of work:** as in Section 7.
6. **Team plan:** lock the Lab table; set up the repo with the config schema and `genai_log.md`; get C1 sign-off.
7. **Data (Lab 1):** download CIFAR-10 and CIFAKE FAKE; leakage audit; fixed nested subsets (0–100%), 3-fold splits and Test-A/Test-B halves; JPEG quality estimate and re-encoding; class-balance check.
8. **Inputs (Lab 1):** normalization, classical augmentation, corruption suite, 3×3 stem verification.
9. **Models (Lab 1–2):** training harness with fixed steps, scratch CNN, ResNet-18, pseudo-labelling + τ filter + per-class cap, pooled real + FAKE stream.
10. **Experiments (Lab 2 – start of Lab 3):** UB teachers first, then all remaining runs. Unified evaluation into `master_results.csv` and `.npz` files. One targeted ablation.
11. **Analysis (Lab 3):** figures from Section 6.5, pseudo-label diagnostics, rescue/trap verdicts, failure-mode interpretation; review with the teacher.
12. **Conclusions & defense (Lab 4):** rescue/trap verdict per backbone × real share × τ, recommendation matrix, limitations, GenAI note, "who did what", C3 submission, joint defense.

### Known limitations (to report)
- **Knowledge leakage from the full-data teacher.** Pseudo-labels come from a model trained on all 50,000 CIFAR-10 training images, so students indirectly use far more labelled data than their scarcity level allows. Gains can't be attributed to the synthetic images alone; they may mostly be distillation of the teacher. Results do not show that synthetic data rescues a genuinely label-scarce setting.
- Without ground-truth CIFAKE labels, the effects of domain shift and label noise can't be separated; only their combined effect on real test data is measured.
- **One run per student cell.** No seed/fold spread for students; the bootstrap CI covers test-set noise only, not training noise. Small differences (around 1 pp) may not repeat with another seed.
- **Best-fold teacher.** Picking the best of 3 teachers on val is mild selection; it is on val only, never on test.
- **Large validation set** (one 100% fold, ≈16,670 images) for every level: realistic data scarcity would have a smaller one. Needed so 0% real has a val set and checkpoint choice is comparable across levels.
- **FAKE share changes with τ and real %:** the filtered FAKE set size differs per backbone and τ, so 'more real' also means a different FAKE share per batch.
- Each test half has 5,000 images, so test estimates are slightly noisier than on the full 10,000.
- The 3×3 stem only partly uses the pretrained first layer. Upsampling could give a stronger ResNet teacher but wasn't tested for compute reasons.
- The real images were JPEG-matched to CIFAKE's quality, which differs slightly from standard CIFAR-10 training.

---

## 9. Changes vs. Original Plan (C1 PDF)

| # | Original | Revised | Reason |
|---|---|---|---|
| 1 | Who does the pseudo-labelling was unspecified | Same-architecture **UB teacher trained on 100% of CIFAR-10**; two separate studies (CNN, ResNet). *(rev. 3; rev. 2 used a scarce-data V1 teacher)* | Best available pseudo-labels; the resulting knowledge leakage is stated as an assumption and a limitation |
| 2 | "Filtered & Robust" changed filter + loss + noise-aware augmentation at once | V2 → V3 → V4 ladder, one change per step; noise-aware augmentation removed | Each effect can be attributed; corruption test conditions stay unseen |
| 3 | Label Smoothing *or* Symmetric CE | Symmetric CE only | Label smoothing changes ECE by itself |
| 4 | Same number of epochs for all variants | Same number of training steps | Synthetic mixes would otherwise get 2–5× more training |
| 5 | Hash-based "0% overlap with CIFAKE pool" | FAKE-only, embedding-based near-duplicate audit; REAL-exclusion assert | CIFAKE REAL = CIFAR-10; exact hashes can't detect near-duplicates |
| 6 | Large locked validation set | 3-fold CV within each subset (≈33% validation per fold) | Matches the scarcity setting; every real image is used for validation once |
| 7 | Teachers and synthetic runs in parallel in Lab 2 | UB teachers first, then pseudo-labelling | Synthetic runs depend on the teachers |
| 8 | "Engineering decision rule" not defined | Rescue/trap rule fixed in advance (Section 6.4) | Prevents deciding the verdict after seeing the results |
| 9 | CIFAKE JPEG format not considered | Real images re-encoded at the matching JPEG quality | File format would otherwise act as a real-vs-fake cue and distort the JPEG robustness test |
| 10 | Seeds not defined | One fixed subset per level; 3 folds (run seed = fold), mean ± std over all | Same data for every variant; no picking the best run |
| 11 | 3×3 stem vs. upsampling open | 3×3 stem at 32×32 | Compute budget |
| 12 | Manual check of 50 pseudo-labels | Label-free diagnostics (Section 6.3) | No ground truth; manual labelling not worth the effort |
| 13 | Upper bound "same model" | One UB per backbone | Two studies |
| 14 | 1:1 and 1:4 ratios for all synthetic variants | 1:1 everywhere; 1:4 only for the best ResNet configuration | Compute |
| 15 | Frozen linear probe vs. full fine-tuning | Full fine-tuning only | Not needed for the core question |
| 16 | ROC/metrics unspecified | Macro ROC-AUC values; confusion + student−V1 difference matrices; saved `.npz` probabilities | Agreed analysis outputs |
| 17 | One test set for all models | Two fixed stratified test halves: Test-A (real-only models), Test-B (fake:real models + V1) | Separate test sets per model family; V1 on Test-B keeps the verdict on the same images |
| 18 | Folds drawn independently per level | **Nested folds:** p5/p10/p25 are drawn per class inside each p100 fold and keep that fold (p100 and the UB teachers unchanged) | Independent folds put ~2/3 of each student's val images in its teacher's training data, inflating V2–V4 val accuracy and biasing their checkpoint choice relative to V0/V1 |
| 19 | Per-fold students at 5/10/25%, V0–V4 ladder (~105 runs) | *(rev. 4)* **One best-fold teacher per backbone**; real share 0–100% in steps of 20; S at τ ∈ {0, 0.70, 0.90} with per-class cap and CE; real + FAKE pooled; one val set (100% fold); paired-bootstrap verdict. V0, SCE and the 1:4 ratio dropped. 44 runs | 3× less student training; wider real-share axis down to FAKE-only; majority vote rejected because the 3 teachers together trained on every real image (student val would leak) |
