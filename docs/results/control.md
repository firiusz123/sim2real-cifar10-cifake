# Teacher-leakage control (clean Test-B, paired bootstrap)

C = student whose FAKE labels come from V1 at the same real % (a teacher that saw only the student's own real images). S = main-grid student, labels from the 100 % UB teacher. Same fold, config and steps. CI = 95 %, 2000 resamples. Rescue/trap rule as in verdict.md.

- **C − V1** = value of the FAKE images without teacher leakage.
- **S − C** = extra gain that comes from the stronger teacher (knowledge of the unseen real data).

| Backbone | Real % | τ | FAKE kept | V1 | C | C − V1 (pp) | 95 % CI | Verdict | S | S − C (pp) | 95 % CI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cnn | 20 | 0.00 | 33940 | 82.64 | 82.66 | +0.02 | [-0.96, +0.96] | **no effect** | 84.00 | +1.34 | [+0.42, +2.26] |
| cnn | 20 | 0.70 | 19970 | 82.64 | 83.44 | +0.80 | [-0.14, +1.78] | **no effect** | 84.70 | +1.26 | [+0.38, +2.12] |
| cnn | 20 | 0.90 | 9680 | 82.64 | 84.64 | +2.00 | [+1.06, +2.98] | **rescue** | 84.64 | +0.00 | [-0.92, +0.94] |
| resnet18 | 20 | 0.00 | 39000 | 90.12 | 88.88 | -1.24 | [-2.08, -0.40] | **trap** | 89.60 | +0.72 | [-0.08, +1.52] |
| resnet18 | 20 | 0.70 | 29750 | 90.12 | 89.28 | -0.84 | [-1.60, -0.08] | **no effect** | 90.20 | +0.92 | [+0.18, +1.68] |
| resnet18 | 20 | 0.90 | 19490 | 90.12 | 89.86 | -0.26 | [-1.02, +0.54] | **no effect** | 90.52 | +0.66 | [-0.06, +1.36] |
