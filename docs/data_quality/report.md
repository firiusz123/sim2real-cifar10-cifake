# Data quality report

Near-duplicate = Pearson r of 16x16 thumbnails ≥ **0.98**. Semantic near-copies (FAKE vs CIFAR-10 test and train) are covered by the leakage audit.

| | train | test | fake |
|---|---|---|---|
| images | 50000 | 10000 | 60000 |
| exact-duplicate groups | 0 | 0 | 1336 |
| images in those groups | 0 | 0 | 2672 |
| near-duplicate pairs | 55 | 4 | 1347 |
| label conflicts (same pixels, two labels) | 0 | 0 | – |
| degenerate: low_contrast | 0 | 0 | 0 |
| degenerate: few_colours | 0 | 0 | 0 |
| degenerate: too_dark | 1 | 0 | 0 |
| degenerate: too_bright | 2 | 1 | 0 |
| mean pixel mean | 120.71 | 121.53 | 109.21 |
| mean pixel std | 53.82 | 53.81 | 56.39 |

**Across sets** (images of the first set with a twin in the second):

| pair | exact | near |
|---|---|---|
| test-train | 0 | 19 |
| fake-train | 0 | 0 |
| fake-test | 0 | 0 |

**FAKE pool:** 1347 dropped → **58653 kept** (`artifacts/quality/fake_drop.txt`). By reason: {'exact_dup_of': 1336, 'near_dup_of': 11}

**CIFAR-10 repeats crossing split boundaries** (reported, not fixed: the benchmark stays as is):

- p5: [0, 0, 0] (train↔val pairs per fold)
- p10: [1, 0, 1] (train↔val pairs per fold)
- p25: [4, 3, 3] (train↔val pairs per fold)
- p100: [29, 26, 25] (train↔val pairs per fold)
- test_with_train_twin: {'test_a': 6, 'test_b': 13} (test images with a train twin)

**Errors:** none

![duplicates](duplicates.png)

![degenerate](degenerate.png)
