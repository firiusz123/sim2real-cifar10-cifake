# Leakage audit

- Embedder: ResNet-50 ImageNet (IMAGENET1K_V2), 224 bilinear upsample, penultimate layer, L2-normalised.
- FAKE vs **test**: a near-copy would let V2–V4 see test images. FAKE vs **train**: CV validation folds come from CIFAR-10 train, so a near-copy would inflate V2–V4 validation scores and bias checkpoint choice.
- FAKE images: 60000 · threshold **0.95** (cosine)

| comparison | reference images | sim median / p90 / p99 / p99.9 | max | flagged |
|---|---|---|---|---|
| FAKE → test | 10000 | 0.7666 / 0.8257 / 0.8678 / 0.8927 | 0.9245 | **0** |
| FAKE → train | 50000 | 0.7867 / 0.8422 / 0.8799 / 0.9019 | 0.9297 | **0** |

**0 FAKE images flagged and removed** (`artifacts/audit/flagged.txt`; reasons in `artifacts/audit/flagged.tsv`).

**CIFAR-10 test vs train (report only, the benchmark is not changed):** 98 test images have a train image above the threshold (max 0.9868), per half {'test_a': 49, 'test_b': 49}. Same for every variant.

![histogram](sim_hist.png)

Top 20 pairs per comparison (top row = query, bottom row = nearest neighbour). **Check by eye:**

![top_pairs.png](top_pairs.png)

![top_pairs_train.png](top_pairs_train.png)

![top_pairs_test_train.png](top_pairs_test_train.png)

Visual verdict: _TODO (fill in after looking at the top_pairs*.png figures)_
