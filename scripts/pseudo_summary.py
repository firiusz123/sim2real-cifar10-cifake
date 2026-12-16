"""Pseudo-labelling report: the CIFAKE FAKE pool labelled by every UB teacher (CNN + ResNet-18, every fold).
Per-teacher diagnostics, what each student variant gets, class balance, per-class confidence, agreement between
teachers, majority vote and example images. Read-only on runs/; writes docs/pseudo_labels/."""
import json
from pathlib import Path

import numpy as np
from _cli import parse

from s2r.cv_report import COLOR, INK, INK2, LABEL, _style, find_runs
from s2r.data.cifake import load_pool
from s2r.data.cifar import CLASSES
from s2r.pseudo.filter import select
from s2r.pseudo.label import DIAG_FILE, POOL_FILE

cfg, a = parse(__doc__, lambda ap: ap.add_argument("--tau", type=float, default=0.90))
out = Path(cfg.paths.docs) / "pseudo_labels"
out.mkdir(parents=True, exist_ok=True)
runs = {bb: [r for r in rs if (r / POOL_FILE).exists()] for bb, rs in find_runs(Path(cfg.paths.runs)).items()}
runs = {bb: rs for bb, rs in runs.items() if rs}
teachers = [(bb, r) for bb, rs in runs.items() for r in rs]
if not teachers:
    raise SystemExit("no pseudo_pool.npz found: run scripts/pseudo_label.py for the teachers first")

names = [r.name for _, r in teachers]
pools = {n: np.load(Path(cfg.paths.runs) / n / POOL_FILE) for n in names}
diag = {n: json.loads((Path(cfg.paths.runs) / n / DIAG_FILE).read_text()) for n in names}
x_fake, ids = load_pool(cfg.paths.artifacts, drop_flagged=True)
for n in names:
    if not np.array_equal(pools[n]["ids"], ids):
        raise SystemExit(f"{n}: labelled a different FAKE pool (audit/quality re-run since?): re-label all teachers")
N, K = len(ids), len(CLASSES)
pred = np.stack([pools[n]["pred"] for n in names])            # [T, N]
conf = np.stack([pools[n]["conf"] for n in names])
seed = {n: int(n.rsplit("_f", 1)[1]) for n in names}
by_bb = {bb: np.array([names.index(r.name) for r in rs]) for bb, rs in runs.items()}
short = [n.replace("_p100_UB_", " ").replace("resnet18", "ResNet").replace("cnn", "CNN") for n in names]

# ---- what each student gets
sizes = {n: {"V2": N, "tau_only": int((conf[i] >= a.tau).sum()),
             "V3_V4": int(len(select(conf[i], pred[i], a.tau, cap=True, seed=seed[n])))} for i, n in enumerate(names)}

# ---- agreement + majority vote
agree = (pred[:, None, :] == pred[None, :, :]).mean(2)
votes = np.stack([(pred == c).sum(0) for c in range(K)], 1)  # [N, K]
maj, maj_n = votes.argmax(1), votes.max(1)
T = len(names)
all_agree = maj_n == T
bb_agree = {bb: float((pred[ix] == pred[ix[0]]).all(0).mean()) for bb, ix in by_bb.items()}
bb_maj = {bb: np.stack([(pred[ix] == c).sum(0) for c in range(K)], 1).argmax(1) for bb, ix in by_bb.items()}
cross_bb = float((bb_maj["cnn"] == bb_maj["resnet18"]).mean()) if len(by_bb) == 2 else None

# ---- per class (by majority label)
per_class = []
for c in range(K):
    m = maj == c
    row = {"class": CLASSES[c], "majority_n": int(m.sum()), "all_agree": float(all_agree[m].mean()) if m.any() else 0.0}
    for bb, ix in by_bb.items():
        row[f"{bb}_share"] = float(np.mean([(pred[i] == c).mean() for i in ix]))
        row[f"{bb}_kept_tau"] = float(np.mean([(conf[i][pred[i] == c] >= a.tau).mean() for i in ix]))
    per_class.append(row)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "axes.titlesize": 10,
                     "axes.titleweight": "bold"})
x = np.arange(K)
w = 0.8 / len(by_bb)

# 1. class balance
fig, ax = plt.subplots(figsize=(7.4, 3.0))
for k, bb in enumerate(by_bb):
    ax.bar(x + (k - (len(by_bb) - 1) / 2) * w, [r[f"{bb}_share"] * 100 for r in per_class], w - 0.03,
           color=COLOR[bb], label=LABEL[bb], edgecolor="white")
ax.axhline(100 / K, color=INK2, ls="--", lw=1)
ax.text(K - 0.5, 100 / K + 0.2, "uniform 10 %", ha="right", va="bottom", fontsize=7, color=INK2)
ax.set_xticks(x, CLASSES, fontsize=8)
ax.set_ylim(0, 17)
ax.set_ylabel("share of FAKE pool (%)")
ax.set_title("Pseudo-label class balance (all FAKE images, mean of folds)", loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
_style(ax)
fig.tight_layout(); fig.savefig(out / "class_balance.png", dpi=150); plt.close(fig)

# 2. share kept at tau per class
fig, ax = plt.subplots(figsize=(7.4, 3.0))
for k, bb in enumerate(by_bb):
    ax.bar(x + (k - (len(by_bb) - 1) / 2) * w, [r[f"{bb}_kept_tau"] * 100 for r in per_class], w - 0.03,
           color=COLOR[bb], label=LABEL[bb], edgecolor="white")
ax.set_xticks(x, CLASSES, fontsize=8)
ax.set_ylim(0, 110)
ax.set_ylabel(f"labels with conf ≥ {a.tau} (%)")
ax.set_title(f"Share of each predicted class that passes τ = {a.tau} (mean of folds)", loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
_style(ax)
fig.tight_layout(); fig.savefig(out / "kept_per_class.png", dpi=150); plt.close(fig)

# 3. agreement matrix
fig, ax = plt.subplots(figsize=(4.8, 4.2))
ax.imshow(agree * 100, cmap="Blues", vmin=50, vmax=100)
for i in range(T):
    for j in range(T):
        ax.text(j, i, f"{agree[i, j] * 100:.1f}", ha="center", va="center", fontsize=7,
                color="white" if agree[i, j] > 0.85 else INK)
ax.set_xticks(range(T), short, rotation=45, ha="right", fontsize=7)
ax.set_yticks(range(T), short, fontsize=7)
ax.set_title("Same hard label on FAKE images (%)", loc="left")
fig.tight_layout(); fig.savefig(out / "agreement.png", dpi=150); plt.close(fig)

# 4. confidence histograms
fig, ax = plt.subplots(figsize=(6.4, 3.0))
bins = np.linspace(0.1, 1.0, 46)
for bb, ix in by_bb.items():
    for k, i in enumerate(ix):
        ax.hist(conf[i], bins=bins, histtype="step", lw=1.4, color=COLOR[bb], alpha=1.0 if k == 0 else 0.5,
                label=LABEL[bb] if k == 0 else None)
ax.axvline(a.tau, color=INK, ls="--", lw=1)
ax.text(a.tau - 0.01, ax.get_ylim()[1] * 0.95, f"τ = {a.tau}", ha="right", va="top", fontsize=7, color=INK)
ax.set(xlabel="teacher confidence on FAKE image", ylabel="# FAKE images")
ax.set_title("Teacher confidence on the FAKE pool (one line per fold)", loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper left")
_style(ax)
fig.tight_layout(); fig.savefig(out / "confidence.png", dpi=150); plt.close(fig)

# 5. vote histogram
fig, ax = plt.subplots(figsize=(5.4, 2.8))
cnt = np.bincount(maj_n, minlength=T + 1)[1:]
ax.bar(np.arange(1, T + 1), cnt / N * 100, 0.7, color=COLOR["cnn"], edgecolor="white")
for k, v in enumerate(cnt / N * 100, 1):
    if v > 0.05:
        ax.text(k, v + 0.8, f"{v:.1f}", ha="center", fontsize=7, color=INK)
ax.set_xticks(range(1, T + 1))
ax.set(xlabel=f"teachers (of {T}) voting for the majority label", ylabel="share of FAKE images (%)")
ax.set_title("How strongly the teachers agree per image", loc="left")
_style(ax)
fig.tight_layout(); fig.savefig(out / "votes.png", dpi=150); plt.close(fig)

# 6. example images: per class the 8 most confident unanimous images, then 8 contested ones
mean_conf = conf.mean(0)
n_ex = 8
fig, axes = plt.subplots(K + 1, n_ex, figsize=(n_ex * 0.95, (K + 1) * 1.0))
for c in range(K):
    idx = np.flatnonzero(all_agree & (maj == c))
    idx = idx[np.argsort(-mean_conf[idx])][:n_ex]
    for j in range(n_ex):
        ax = axes[c, j]
        ax.axis("off")
        if j < len(idx):
            ax.imshow(x_fake[idx[j]])
    axes[c, 0].text(-4, 16, CLASSES[c], ha="right", va="center", fontsize=8, color=INK)
contested = np.flatnonzero(maj_n <= T // 2)
rng = np.random.default_rng(0)
contested = rng.choice(contested, min(n_ex, len(contested)), replace=False) if len(contested) else []
for j in range(n_ex):
    ax = axes[K, j]
    ax.axis("off")
    if j < len(contested):
        i = contested[j]
        ax.imshow(x_fake[i])
        top2 = np.argsort(-votes[i])[:2]
        ax.text(15.5, 33, "\n".join(f"{CLASSES[t]} {votes[i, t]}" for t in top2), ha="center", va="top",
                fontsize=5.5, color=INK2)
axes[K, 0].text(-4, 16, "contested", ha="right", va="center", fontsize=8, color=INK)
fig.suptitle("Unanimous, most confident FAKE images per class (last row: teachers split, label/votes)",
             fontsize=8, fontweight="bold")
fig.subplots_adjust(left=0.14, right=0.99, top=0.95, bottom=0.05, wspace=0.05, hspace=0.25)
fig.savefig(out / "examples.png", dpi=140); plt.close(fig)

# ---- report
pw = agree[~np.eye(T, dtype=bool)]
share_gap = {n: (diag[n]["val_share_at_tau"] - diag[n]["fake_share_at_tau"]) * 100 for n in names}
over = {bb: CLASSES[int(np.argmax([r[f"{bb}_share"] for r in per_class]))] for bb in by_bb}
under = {bb: CLASSES[int(np.argmin([r[f"{bb}_share"] for r in per_class]))] for bb in by_bb}
worst_agree = sorted(per_class, key=lambda r: r["all_agree"])[:2]
v3 = {bb: [sizes[names[i]]["V3_V4"] for i in ix] for bb, ix in by_bb.items()}

L = ["# Pseudo-labelling of the CIFAKE FAKE pool", "",
     f"The FAKE pool after the leakage audit and the quality drop list (**{N:,} of 60,000 images**) was labelled once by "
     f"each of the {T} UB teachers ({', '.join(f'{len(ix)} × {LABEL[bb]}' for bb, ix in by_bb.items())}). "
     "That gives one labelled dataset per teacher. A student always uses the dataset of the teacher with its own "
     "backbone and fold, at every scarcity level.", "",
     "## Key findings", "",
     f"- **Teachers are less sure on FAKE than on real images:** the share above τ = {a.tau} drops by "
     f"{min(share_gap.values()):.1f}–{max(share_gap.values()):.1f} pp from real val to FAKE (domain shift).",
     f"- **Agreement:** all {T} teachers give the same label to **{all_agree.mean() * 100:.1f} %** of images; "
     + "; ".join(f"within {LABEL[bb]} folds {v * 100:.1f} %" for bb, v in bb_agree.items())
     + (f"; the CNN and ResNet majority labels match on {cross_bb * 100:.1f} %." if cross_bb is not None else "."),
     f"- **Class balance is skewed:** {', '.join(f'{LABEL[bb]} over-labels {over[bb]}' for bb in by_bb)} and "
     f"under-labels {', '.join(sorted(set(under.values())))}. The per-class cap of V3/V4 trims every class down to the "
     "smallest one, so the V3/V4 sets are 2–3× smaller than the τ filter alone would give.",
     f"- **Least consistent classes:** {worst_agree[0]['class']} ({worst_agree[0]['all_agree'] * 100:.0f} % unanimous) and "
     f"{worst_agree[1]['class']} ({worst_agree[1]['all_agree'] * 100:.0f} %).",
     "- **V3/V4 set size depends on the fold:** " + "; ".join(
         f"{LABEL[bb]} {min(v):,}–{max(v):,} images" for bb, v in v3.items())
     + ". Teachers with the same val accuracy differ a lot in confidence, so students of different folds see "
     "different amounts of synthetic data (the steps budget is the same, so they repeat images more or less often).", "",
     "## The datasets", "",
     "| Dataset (teacher) | Val acc | Val acc at τ | Val kept at τ | FAKE kept at τ | FAKE mean conf | V2 set | V3/V4 set (τ + cap) | Cap (class) |",
     "|---|---|---|---|---|---|---|---|---|"]
for n in names:
    d = diag[n]
    cls = CLASSES[int(np.argmin(d["fake_class_counts_tau"]))]
    L.append(f"| `{n}` | {d['teacher_val_acc'] * 100:.2f} | {d['teacher_val_acc_at_tau'] * 100:.2f} | "
             f"{d['val_share_at_tau'] * 100:.1f} % | {d['fake_share_at_tau'] * 100:.1f} % | {d['fake_mean_conf']:.3f} | "
             f"{sizes[n]['V2']:,} | {sizes[n]['V3_V4']:,} | {sizes[n]['V3_V4'] // K:,} ({cls}) |")
L += ["", "- **V2:** every FAKE image with the teacher's hard label (real:synthetic = 1:1 per batch).",
      f"- **V3 / V4:** only labels with confidence ≥ {a.tau}, then every class subsampled to the smallest class "
      "(seed = fold). V4 uses the same set with Symmetric Cross-Entropy.",
      "- Files: `runs/<teacher>/pseudo_pool.npz` (`ids`, `pred`, `conf`, `probs`) and `pseudo_diagnostics.json`. "
      "Images stay in `artifacts/fake_pool.npz`; the student joins on `ids` and stops if the pool changed.",
      "- *Val acc at τ / kept at τ* are measured on the teacher's own held-out real val fold: the only place where "
      "pseudo-label accuracy can be measured, since FAKE images have no ground truth.", "",
      "## Agreement between teachers", "",
      f"Pairwise agreement ranges {pw.min() * 100:.1f}–{pw.max() * 100:.1f} %. "
      f"{(maj_n >= T - 1).mean() * 100:.1f} % of images get at least {T - 1} of {T} votes for one label; "
      f"{(maj_n <= T // 2).mean() * 100:.1f} % have no majority above half.", "",
      "![agreement](agreement.png)", "", "![votes](votes.png)", "",
      "## Per class", "",
      "| Class | " + " | ".join(f"{LABEL[bb]} share" for bb in by_bb) + " | "
      + " | ".join(f"{LABEL[bb]} kept at τ" for bb in by_bb) + " | Unanimous (of majority-labelled) |",
      "|---|" + "---|" * (2 * len(by_bb) + 1)]
for r in per_class:
    L.append(f"| {r['class']} | " + " | ".join(f"{r[f'{bb}_share'] * 100:.1f} %" for bb in by_bb) + " | "
             + " | ".join(f"{r[f'{bb}_kept_tau'] * 100:.1f} %" for bb in by_bb) + f" | {r['all_agree'] * 100:.1f} % |")
L += ["", "![class balance](class_balance.png)", "", "![kept per class](kept_per_class.png)", "",
      "## Confidence", "", "![confidence](confidence.png)", "",
      "## Examples", "",
      "Top rows: the most confident images on which all teachers agree, per class (a sanity check that labels match "
      "the content). Last row: random images where the teachers split; the title shows the two most voted labels "
      "and their votes.", "", "![examples](examples.png)", "",
      "## Caveats", "",
      "- FAKE images have no ground truth: agreement and confidence are proxies for label quality, not accuracy.",
      "- Each teacher saw all CIFAR-10 train except its val fold, so the students inherit knowledge from far more "
      "labelled data than their scarcity level (accepted knowledge leakage, see README).",
      f"- τ = {a.tau} was fixed in the plan; it is not tuned on these numbers.", "",
      "Regenerate: `uv run python scripts/pseudo_summary.py` (after `scripts/pseudo_label.py` for every teacher).", ""]
(out / "report.md").write_text("\n".join(L))
(out / "summary.json").write_text(json.dumps({
    "pool_size": N, "tau": a.tau, "teachers": names, "sizes": sizes, "agreement_all": float(all_agree.mean()),
    "agreement_within_backbone": bb_agree, "majority_cnn_vs_resnet": cross_bb,
    "pairwise_agreement": agree.round(4).tolist(), "per_class": per_class, "diagnostics": diag}, indent=2))
for n in names:
    print(f"{n:22s} FAKE≥τ {diag[n]['fake_share_at_tau']:.3f} | V3/V4 set {sizes[n]['V3_V4']}")
print(f"all teachers agree on {all_agree.mean():.3f}; within backbone {bb_agree}; cnn vs resnet majority {cross_bb}")
print(f"report: {out / 'report.md'}")
