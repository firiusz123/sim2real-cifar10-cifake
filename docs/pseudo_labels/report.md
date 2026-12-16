# Pseudo-labelling of the CIFAKE FAKE pool

The FAKE pool after the leakage audit and the quality drop list (**58,653 of 60,000 images**) was labelled once by each of the 6 UB teachers (3 × Scratch CNN, 3 × ResNet-18 (ImageNet)). That gives one labelled dataset per teacher. A student always uses the dataset of the teacher with its own backbone and fold, at every scarcity level.

## Key findings

- **Teachers are less sure on FAKE than on real images:** the share above τ = 0.9 drops by 2.8–8.6 pp from real val to FAKE (domain shift).
- **Agreement:** all 6 teachers give the same label to **77.5 %** of images; within Scratch CNN folds 83.5 %; within ResNet-18 (ImageNet) folds 88.7 %; the CNN and ResNet majority labels match on 90.2 %.
- **Class balance is skewed:** Scratch CNN over-labels airplane, ResNet-18 (ImageNet) over-labels airplane and under-labels dog. The per-class cap of V3/V4 trims every class down to the smallest one, so the V3/V4 sets are 2–3× smaller than the τ filter alone would give.
- **Least consistent classes:** bird (64 % unanimous) and dog (66 %).
- **V3/V4 set size depends on the fold:** Scratch CNN 14,060–19,110 images; ResNet-18 (ImageNet) 22,610–34,680 images. Teachers with the same val accuracy differ a lot in confidence, so students of different folds see different amounts of synthetic data (the steps budget is the same, so they repeat images more or less often).

## The datasets

| Dataset (teacher) | Val acc | Val acc at τ | Val kept at τ | FAKE kept at τ | FAKE mean conf | V2 set | V3/V4 set (τ + cap) | Cap (class) |
|---|---|---|---|---|---|---|---|---|
| `cnn_p100_UB_f0` | 88.52 | 99.16 | 54.9 % | 47.6 % | 0.807 | 58,653 | 14,060 | 1,406 (dog) |
| `cnn_p100_UB_f1` | 88.90 | 98.99 | 63.0 % | 56.6 % | 0.836 | 58,653 | 15,770 | 1,577 (dog) |
| `cnn_p100_UB_f2` | 88.82 | 98.64 | 68.5 % | 63.6 % | 0.863 | 58,653 | 19,110 | 1,911 (dog) |
| `resnet18_p100_UB_f0` | 92.71 | 97.31 | 88.1 % | 85.3 % | 0.944 | 58,653 | 34,680 | 3,468 (dog) |
| `resnet18_p100_UB_f1` | 92.92 | 98.79 | 78.2 % | 69.5 % | 0.881 | 58,653 | 22,610 | 2,261 (dog) |
| `resnet18_p100_UB_f2` | 93.18 | 98.32 | 84.6 % | 81.2 % | 0.923 | 58,653 | 32,190 | 3,219 (dog) |

- **V2:** every FAKE image with the teacher's hard label (real:synthetic = 1:1 per batch).
- **V3 / V4:** only labels with confidence ≥ 0.9, then every class subsampled to the smallest class (seed = fold). V4 uses the same set with Symmetric Cross-Entropy.
- Files: `runs/<teacher>/pseudo_pool.npz` (`ids`, `pred`, `conf`, `probs`) and `pseudo_diagnostics.json`. Images stay in `artifacts/fake_pool.npz`; the student joins on `ids` and stops if the pool changed.
- *Val acc at τ / kept at τ* are measured on the teacher's own held-out real val fold: the only place where pseudo-label accuracy can be measured, since FAKE images have no ground truth.

## Agreement between teachers

Pairwise agreement ranges 87.3–92.3 %. 87.1 % of images get at least 5 of 6 votes for one label; 5.9 % have no majority above half.

![agreement](agreement.png)

![votes](votes.png)

## Per class

| Class | Scratch CNN share | ResNet-18 (ImageNet) share | Scratch CNN kept at τ | ResNet-18 (ImageNet) kept at τ | Unanimous (of majority-labelled) |
|---|---|---|---|---|---|
| airplane | 15.1 % | 13.5 % | 45.7 % | 71.5 % | 69.1 % |
| automobile | 10.2 % | 10.1 % | 70.6 % | 86.8 % | 88.9 % |
| bird | 8.5 % | 8.6 % | 46.1 % | 68.9 % | 63.9 % |
| cat | 10.8 % | 11.0 % | 54.5 % | 77.0 % | 72.1 % |
| deer | 10.6 % | 10.6 % | 68.0 % | 86.6 % | 86.4 % |
| dog | 7.2 % | 7.4 % | 38.9 % | 68.2 % | 66.0 % |
| frog | 8.5 % | 9.3 % | 54.7 % | 83.7 % | 78.0 % |
| horse | 9.8 % | 10.2 % | 61.8 % | 82.4 % | 82.1 % |
| ship | 10.3 % | 9.8 % | 55.4 % | 78.1 % | 82.1 % |
| truck | 9.1 % | 9.5 % | 62.9 % | 82.1 % | 85.0 % |

![class balance](class_balance.png)

![kept per class](kept_per_class.png)

## Confidence

![confidence](confidence.png)

## Examples

Top rows: the most confident images on which all teachers agree, per class (a sanity check that labels match the content). Last row: random images where the teachers split; the title shows the two most voted labels and their votes.

![examples](examples.png)

## Caveats

- FAKE images have no ground truth: agreement and confidence are proxies for label quality, not accuracy.
- Each teacher saw all CIFAR-10 train except its val fold, so the students inherit knowledge from far more labelled data than their scarcity level (accepted knowledge leakage, see README).
- τ = 0.9 was fixed in the plan; it is not tuned on these numbers.

Regenerate: `uv run python scripts/pseudo_summary.py` (after `scripts/pseudo_label.py` for every teacher).
