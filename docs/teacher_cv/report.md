# Cross-validation of the UB teachers (validation inference)

Each UB teacher was trained on 2 of the 3 folds of 100 % CIFAR-10 train and is scored here on the fold it never saw (JPEG-matched like training, clean + 9 corruptions). One model per fold, 3 × Scratch CNN, 3 × ResNet-18 (ImageNet). The test halves are **not** used (plan: test only for the final report).

## Summary (mean ± sd over folds, min–max in brackets)

| Metric (clean val) | Scratch CNN | ResNet-18 (ImageNet) |
|---|---|---|
| Accuracy (%) | 88.75 ± 0.20 [88.52–88.90] | 92.93 ± 0.23 [92.71–93.18] |
| Macro-F1 (%) | 88.72 ± 0.21 [88.48–88.88] | 92.93 ± 0.24 [92.70–93.17] |
| Macro ROC-AUC (%) | 99.20 ± 0.05 [99.15–99.25] | 99.52 ± 0.06 [99.48–99.58] |
| ECE (lower = better) | 0.0342 ± 0.0213 | 0.0252 ± 0.0091 |
| Mean accuracy drop over 9 corruptions (pp) | 23.3 | 25.6 |
| Kept at τ = 0.90 / accuracy of kept (%) | 62.1 / 98.9 | 83.6 / 98.1 |

## Findings

- **ResNet-18 beats the scratch CNN by 4.2 pp** on clean val in every fold (fold ranges do not overlap).
- **Folds agree closely:** the largest min–max spread within one backbone is 0.46 pp, so the 3 teachers of a backbone are interchangeable for pseudo-labelling quality.
- **Robustness:** ResNet-18 leads on mild corruptions, but the CNN is ahead on the heaviest ones (noise_0.2, jpeg_15, blur_1.5): the pretrained model's lead disappears once images are heavily degraded.
- **Hardest class:** cat for both backbones. Largest confusion: CNN cat → dog (11 %), ResNet-18 dog → cat (9 %).
- **Calibration:** Scratch CNN is under-confident by 3.3 pp on average; ResNet-18 (ImageNet) is over-confident by 0.2 pp on average (MixUp/CutMix training tends to make models under-confident).
- **For pseudo-labelling (τ = 0.90):** on real val the CNN teacher keeps 62 % of images at 98.9 % accuracy, ResNet-18 keeps 84 % at 98.1 %. Both filters turn a ~89–93 % teacher into ~98–99 % clean labels, at the cost of coverage.

![accuracy per fold](cv_accuracy.png)

## Per fold

| Model | Fold | Val images | Accuracy | Macro-F1 | Macro-AUC | ECE | Best step |
|---|---|---|---|---|---|---|---|
| Scratch CNN | 0 | 16670 | 88.52 | 88.48 | 99.15 | 0.0556 | 19750 |
| Scratch CNN | 1 | 16670 | 88.90 | 88.88 | 99.20 | 0.0339 | 19000 |
| Scratch CNN | 2 | 16660 | 88.82 | 88.80 | 99.25 | 0.0130 | 20000 |
| ResNet-18 (ImageNet) | 0 | 16670 | 92.71 | 92.70 | 99.49 | 0.0277 | 19500 |
| ResNet-18 (ImageNet) | 1 | 16670 | 92.92 | 92.91 | 99.48 | 0.0328 | 19000 |
| ResNet-18 (ImageNet) | 2 | 16660 | 93.18 | 93.17 | 99.58 | 0.0150 | 18250 |

## Robustness (val accuracy %, mean over folds)

| Condition | Scratch CNN | ResNet-18 (ImageNet) | Gap (ResNet − CNN, pp) |
|---|---|---|---|
| clean | 88.8 | 92.9 | +4.2 |
| noise_0.05 | 84.1 | 89.6 | +5.5 |
| noise_0.1 | 66.3 | 71.8 | +5.5 |
| noise_0.2 | 25.0 | 22.5 | -2.5 |
| jpeg_50 | 82.9 | 87.9 | +4.9 |
| jpeg_30 | 83.5 | 87.3 | +3.8 |
| jpeg_15 | 73.2 | 72.4 | -0.9 |
| blur_0.5 | 87.2 | 91.9 | +4.7 |
| blur_1.0 | 54.8 | 57.5 | +2.7 |
| blur_1.5 | 31.9 | 24.8 | -7.1 |

![robustness](robustness.png)

## Per class

| Class | Scratch CNN | ResNet-18 (ImageNet) |
|---|---|---|
| airplane | 91.2 | 94.9 |
| automobile | 95.5 | 97.1 |
| bird | 84.6 | 90.8 |
| cat | 75.3 | 84.6 |
| deer | 87.2 | 92.8 |
| dog | 81.2 | 85.9 |
| frog | 92.2 | 95.6 |
| horse | 91.2 | 94.5 |
| ship | 95.3 | 96.8 |
| truck | 93.8 | 96.3 |

![per class](per_class.png)

![confusion](confusion.png)

## Calibration and the τ filter (pseudo-labelling)

V3/V4 keep FAKE pseudo-labels with teacher confidence ≥ τ = 0.90. On real val data that filter keeps the share and accuracy in the summary table. On FAKE images the teacher is out of domain, so expect lower coverage there (`pseudo_diagnostics.json` after `pseudo_label.py`).

![calibration and coverage](calibration_coverage.png)

![learning curves](learning_curves.png)

## Checks

- Data identity: for every fold, the train-fold pixel mean recomputed here equals the one stored in the checkpoint, so the splits (3 folds, `split_seed` 1234) and the JPEG-matched pool are the ones used in training.
- Reproducibility: largest |clean val accuracy − `best_val_acc` logged at training| = Scratch CNN 0.000 pp, ResNet-18 (ImageNet) 0.000 pp.
- Largest accuracy difference vs the earlier `val_results.csv` (all conditions): 0.000 pp.
- CIFAR-10 near-duplicate pairs that sit in both the train and val part of a p100 fold: [29, 26, 25]. Negligible against ~16.7k val images per fold, and the same for every model.

## Caveats

- 3 folds give a rough spread, not a confidence interval; sd uses n − 1 = 2.
- Val folds come from CIFAR-10 train and were used to pick each checkpoint (best val step), so these numbers are slightly optimistic; the unbiased number is the test half in the final report.
- Validation images are JPEG-re-encoded (to match CIFAKE); the JPEG corruptions are applied on top of that.
