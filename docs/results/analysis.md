# Verdict analysis: rev. 4 grid (44 runs + 2 teachers)

Source: `docs/results/verdict.md` / `verdict.json` (clean Test-B, 5,000 images, paired bootstrap), plus `runs/*/summary.json` and the corrupted Test-B probability files. Every run uses one seed, on the best teacher fold (CNN `f1`, ResNet-18 `f2`), with 20,000 steps.

## 1. Headline

| Regime | CNN (scratch) | ResNet-18 (ImageNet) |
|---|---|---|
| 0 % real (FAKE only) | **trap**, −7 to −14 pp vs V1@20 | **trap**, −10 to −13 pp vs V1@20 |
| 20 % real | **rescue**, +1.4 to +2.1 pp (gap closed 20–30 %) | no effect (−0.5 to +0.4 pp) |
| 40–80 % real | mixed. τ 0.90 helps slightly, τ 0 hurts | no effect (all within ±0.8 pp) |
| 100 % real | τ 0 is a **trap** (−1.6 pp), others no effect | no effect |

- **The only robust rescue is CNN at 20 % real with τ ≥ 0.70.** These cells stay significant under a Bonferroni correction over the 36 comparisons: CI [+0.6, +3.8] for τ 0.70 and [+0.5, +3.5] for τ 0.90.
- The other "rescues" do not survive the correction: CNN p20 τ0, p40 τ0.90 and p80 τ0.90.
  - Their 99.86 % CIs cross 0: [−0.3, +3.0], [−0.3, +2.4] and [−0.1, +2.4].
  - Report them as *weak evidence*, not as rescues.
- The ImageNet-pretrained ResNet-18 already reaches 90.1 % at 20 % real. FAKE data adds nothing measurable. Pretraining fills the same gap that FAKE data would fill.

## 2. Findings

**2.1 FAKE-only is a trap, mostly from domain gap and not from label noise.**
- FAKE-only students reach 75.3 % (CNN) and 80.6 % (ResNet). That is 84 % and 86 % of teacher accuracy.
- Only 13–20 % of their test errors repeat the teacher's wrong label. Students trained with real data repeat 34–54 %. So the errors are not inherited from the teacher's mistakes. They come from the FAKE images looking different from real ones.
- Frog (−47 / −40 pp) and deer (−30 / −27 pp) collapse for both backbones. Horse barely moves. CIFAKE frogs and deer probably look least like real ones. This is worth a visual check of samples.

**2.2 τ trades label quality against set size, and the per-class cap adds a confound.**
- The cap is set by the rarest pseudo-class, which is always *dog*. Because of that, τ changes the amount of FAKE data as much as its label quality:

  | Pool | τ 0 | τ 0.70 | τ 0.90 |
  |---|---|---|---|
  | CNN FAKE kept (after cap) | 41,600 | 27,110 | 15,770 |
  | ResNet FAKE kept (after cap) | 44,970 | 39,480 | 32,190 |

- **No real data:** more FAKE beats cleaner FAKE (τ 0 > τ 0.70 > τ 0.90 for both backbones).
- **With real data (CNN):** cleaner and smaller beats larger. τ 0.90 ≥ τ 0.70 ≥ τ 0 at every level from 40 % to 100 %. The CNN teacher keeps only 57 % of the pool at τ 0.90, so its low-confidence labels are noisy enough to hurt.
- **ResNet:** no τ trend. Its teacher is confident on 81 % of the pool, so filtering changes little.
- A smaller FAKE set also means the student sees more real images under the fixed step budget. The two effects cannot be separated with this grid.

**2.3 With a fixed step budget, FAKE dilutes real data at high real %.**
- At 100 % real, S sees FAKE in 32–57 % of samples. So it sees roughly half as many real images as the teacher did. No S run beats its teacher.
- CNN τ 0 at 100 % is a significant trap (−1.56 pp, still significant after Bonferroni).

**2.4 Robustness: FAKE data helps against blur (ResNet) and hurts against strong noise (both).**

| Test-B corruption | ResNet V1 vs best S (60–80 % real) | CNN V1 vs best S (60–80 % real) |
|---|---|---|
| blur σ 1.0 | 0.46 → **0.55** | 0.56 → 0.54 |
| noise σ 0.2 | 0.23 → 0.20–0.22 | **0.27 → 0.21** |

- The CIFAKE images are smooth, diffusion-generated pictures. That matches the gain on blurred images and the loss on noisy ones.
- This is a diagnostic only and not part of the verdict rule.

**2.5 Calibration did not get worse.**
- S runs have ECE (calibration error) similar to V1, between 0.01 and 0.05.
- FAKE-only runs are worse, between 0.03 and 0.09.

## 3. Caveats that limit the claim

1. **Teacher knowledge leakage (main caveat).**
   - The teacher saw 100 % of real CIFAR-10 train. So a 20 % student gets, through the pseudo-labels, knowledge of the 80 % real data it never saw.
   - The CNN +2 pp at 20 % is therefore an **upper bound** on the value of FAKE data. Part of it may be distillation of real data.
   - Control to separate the two: label FAKE with `<bb>_p20_V1_f<k>` (a teacher that saw only the same 20 %), then rerun S at p20 → `scripts/run_control.py`, results in `docs/results/control.md`.
2. **One seed per cell.**
   - The bootstrap covers only test-sampling noise, not training noise. The fold-to-fold spread of the teacher was about ±0.2 pp on val, so the noise between training runs is non-zero.
   - Effects under about 1 pp should not be trusted.
3. **Val and test disagree on marginal cells.**
   - CNN p80 τ 0.90 is a "rescue" on Test-B (+1.1 pp), but its val accuracy (88.19 %) is *below* V1 (88.39 %).
   - Selecting by val would not have chosen it.
4. **Gap closed is unstable when the teacher−V1 gap is small.**
   - Examples: CNN p80 (1.2 pp gap) shows 90 %, and ResNet p80 (0.5 pp gap) shows −74 %.
   - At 0 % it compares against V1@20, so it is always strongly negative.
   - Suggestion: report gap closed only when the gap is at least 2 pp. At 0 %, report "% of teacher accuracy" instead.
5. **Multiple comparisons.** 36 tests at 95 % give about 1.8 false positives expected by chance. Section 1 uses Bonferroni-corrected CIs for the rescue claims.

## 4. Conclusion for the report

> Pseudo-labelled CIFAKE images **rescue a weak, from-scratch CNN only when real data is scarce** (20 % real: +2 pp, about 30 % of the gap to the full-data teacher closed, with confidence-filtered labels τ ≥ 0.70). For an ImageNet-pretrained ResNet-18 they have **no measurable effect** at any real share. On their own (0 % real) they are a **trap**: −7 to −14 pp, driven by the FAKE→real domain gap (frog, deer) and not by teacher label noise. Because the teacher was trained on all real data, the rescue is an upper bound on what FAKE images contribute.

## 5. Leakage control (20 % real; `docs/results/control.md`)

The FAKE pool is labelled by `cnn_p20_V1_f1`, a teacher that saw only the student's own 6,667 real images (val 82.9 %). The student is then retrained (C) with the same config and steps.

| τ | FAKE kept | V1 | C (20 % teacher) | S (100 % teacher) | C − V1 | S − C |
|---|---|---|---|---|---|---|
| 0.00 | 33,940 | 82.64 | 82.66 | 84.00 | +0.02, no effect | **+1.34** [+0.42, +2.26] |
| 0.70 | 19,970 | 82.64 | 83.44 | 84.70 | +0.80, no effect | **+1.26** [+0.38, +2.12] |
| 0.90 | 9,680 | 82.64 | **84.64** | 84.64 | **+2.00** [+1.06, +2.98], rescue | +0.00 [−0.92, +0.94] |

- **At τ 0.90 the gain is not teacher leakage.** The weak teacher gives the same Test-B accuracy as the full-data teacher. C − V1 = +2.0 pp still holds with a Bonferroni correction over 39 tests (CI [+0.5, +3.5]).
- **At τ ≤ 0.70 the gain was leakage.** With the weak teacher the FAKE images add nothing. The 100 % teacher adds about +1.3 pp through cleaner labels on low-confidence images.
- **Reading:** confident pseudo-labels from a teacher that saw only the scarce real data are enough. FAKE images help the scarce CNN as *extra, confidently labelled training images*, not as a channel for hidden real-data knowledge. This holds only when the filter is strict.
- **Per class (C τ 0.90 − V1):** the gains are on the animals (dog +5.4, deer +4.4, horse +3.6, bird +3.0, frog +2.6). Airplane is −1.4.
- **Robustness:** C τ 0.90 is worse on noise (σ 0.1: 0.615 → 0.553; σ 0.2: 0.207 → 0.151). It is a little better on blur (0.456 → 0.482).
- **Caveat: val disagrees on size.**
  - On val (16,670 images), C τ 0.90 is 83.19 % vs V1 82.89 %, only +0.3 pp. S τ 0.90 is 83.89 %.
  - So the Test-B +2.0 pp may be optimistic.
  - On val the split is roughly +0.3 pp from FAKE and +0.7 pp from the strong teacher. Val is also used for checkpoint choice, equally for all runs.

**ResNet-18** (teacher `resnet18_p20_V1_f2`, val 88.9 %; confident on 71 % of the pool at τ 0.90):

| τ | FAKE kept | V1 | C (20 % teacher) | S (100 % teacher) | C − V1 | S − C |
|---|---|---|---|---|---|---|
| 0.00 | 39,000 | 90.12 | 88.88 | 89.60 | **−1.24** [−2.08, −0.40], trap | +0.72 [−0.08, +1.52] |
| 0.70 | 29,750 | 90.12 | 89.28 | 90.20 | −0.84 [−1.60, −0.08], no effect | **+0.92** [+0.18, +1.68] |
| 0.90 | 19,490 | 90.12 | 89.86 | 90.52 | −0.26 [−1.02, +0.54], no effect | +0.66 [−0.06, +1.36] |

- **Without leakage, the FAKE images slightly hurt ResNet-18.** With τ 0 they are a trap (−1.2 pp). The stricter the filter, the smaller the loss.
- **The main grid's "no effect" for ResNet hides two opposite effects.** The FAKE images cost about 0.3–1.2 pp, and the full-data teacher's labels give back about 0.7–0.9 pp.
- **Val agrees on direction:** C 86.99 / 88.19 / 89.22 % (τ 0 / 0.70 / 0.90) vs V1 88.91 %.
- **τ ordering is the same for both backbones:** τ 0.90 is always the best FAKE setting without leakage.

### Updated conclusion

> Without teacher leakage, pseudo-labelled CIFAKE images help **only a weak from-scratch CNN, only with a strict confidence filter** (τ 0.90: +2.0 pp on Test-B, +0.3 pp on val). For an ImageNet-pretrained ResNet-18 they **hurt** (τ 0: −1.2 pp, a trap). In the main grid, part of every "gain" (+0.7 to +1.3 pp at τ ≤ 0.70) was knowledge of the unseen real data passed on by the full-data teacher, not value of the synthetic images.
