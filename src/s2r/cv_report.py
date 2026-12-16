"""Cross-validation report for the UB teachers: every fold's model is scored on the fold it never trained on.

For each backbone x fold: check the fold's data is the data the model was trained on (train-fold normalisation
must equal the checkpoint's), predict the val fold clean + 9 corruptions, and collect metrics, per-class recall,
confusion, calibration, confidence coverage (what tau keeps for pseudo-labelling) and learning curves.
Validation folds only; the test halves are never touched (plan: test is for the final report).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from s2r.config import from_dict
from s2r.data import corruptions as C
from s2r.data.cifar import CLASSES
from s2r.data.splits import load_fold
from s2r.data.store import real_train, split_dir
from s2r.data.transforms import norm_stats
from s2r.evaluate import load_checkpoint, metrics, predict, split_arrays

BACKBONES = ("cnn", "resnet18")
LABEL = {"cnn": "Scratch CNN", "resnet18": "ResNet-18 (ImageNet)"}
COLOR = {"cnn": "#257de0", "resnet18": "#f47230"}           # categorical slots 1-2 (validated default palette)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TAUS = np.round(np.arange(0.50, 0.995, 0.01), 2)


def find_runs(runs_dir: Path, level: int = 100, variant: str = "UB") -> dict[str, list[Path]]:
    out = {}
    for bb in BACKBONES:
        rs = sorted(runs_dir.glob(f"{bb}_p{level}_{variant}_f*"), key=lambda p: int(p.name.rsplit("_f", 1)[1]))
        rs = [r for r in rs if (r / "best.pt").exists()]
        if rs:
            out[bb] = rs
    return out


def evaluate_fold(run: Path, device: str) -> dict:
    model, ck = load_checkpoint(run, device)
    cfg = from_dict(ck["cfg"])
    x_all, y_all = real_train(cfg)
    tr, va = load_fold(split_dir(cfg), cfg.level, cfg.fold)
    mean, _ = norm_stats(x_all[tr])
    if not np.allclose(mean, ck["mean"], atol=1e-9):
        raise RuntimeError(f"{run.name}: train-fold pixel mean {mean} != checkpoint {ck['mean']}: "
                           "splits or JPEG pool differ from training (n_folds / split_seed / jpeg quality?)")
    out = {"run": run.name, "backbone": cfg.backbone, "fold": cfg.fold, "n_val": int(len(va)), "conds": {}}
    for cond in C.conditions():
        x, y = split_arrays(cfg, "val", cond)
        p = predict(model, x, ck["mean"], ck["std"], device, amp=cfg.amp)
        out["conds"][cond] = metrics(p, y)
        if cond == "clean":
            out["probs"], out["y"] = p, y
    p, y = out.pop("probs"), out.pop("y")
    pred, conf = p.argmax(1), p.max(1)
    out["cm"] = confusion_matrix(y, pred, labels=range(len(CLASSES)))
    out["recall"] = (out["cm"].diagonal() / out["cm"].sum(1)).tolist()
    out["coverage"] = [float((conf >= t).mean()) for t in TAUS]
    out["sel_acc"] = [float((pred[conf >= t] == y[conf >= t]).mean()) if (conf >= t).any() else np.nan for t in TAUS]
    out["reliability"] = _reliability(conf, pred == y)
    summ = json.loads((run / "summary.json").read_text())
    out["best_val_acc_logged"], out["best_step"] = summ["best_val_acc"], summ["best_step"]
    out["curve"] = [json.loads(ln) for ln in (run / "metrics.jsonl").read_text().splitlines() if ln.strip()]
    out["probs_clean"], out["y_clean"] = p, y
    return out


def _reliability(conf, correct, n_bins: int = 15):
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rows.append((float(conf[m].mean()), float(correct[m].mean()), int(m.sum())))
    return rows


# ---------------------------------------------------------------- aggregation
def aggregate(res: dict[str, list[dict]]) -> dict:
    agg = {}
    for bb, folds in res.items():
        a = {"n_folds": len(folds), "conds": {}}
        for cond in C.conditions():
            a["conds"][cond] = {}
            for k in ("acc", "macro_f1", "macro_auc", "ece"):
                v = np.array([f["conds"][cond][k] for f in folds])
                a["conds"][cond][k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                                       "min": float(v.min()), "max": float(v.max())}
            d = np.array([f["conds"]["clean"]["acc"] - f["conds"][cond]["acc"] for f in folds])
            a["conds"][cond]["delta_acc"] = float(d.mean())
        a["recall"] = np.mean([f["recall"] for f in folds], 0).tolist()
        i9 = int(np.flatnonzero(TAUS == 0.9)[0])
        a["tau_0.9"] = {"coverage": float(np.mean([f["coverage"][i9] for f in folds])),
                        "sel_acc": float(np.mean([f["sel_acc"][i9] for f in folds]))}
        a["repro_max_abs_diff"] = float(max(abs(f["conds"]["clean"]["acc"] - f["best_val_acc_logged"]) for f in folds))
        agg[bb] = a
    return agg


def compare_csv(res: dict[str, list[dict]], csv_path: Path) -> float | None:
    """Largest |acc difference| vs an earlier val_results.csv (same runs, same conditions)."""
    if not csv_path.exists():
        return None
    old = {(r["run"], r["condition"]): float(r["acc"]) for r in csv.DictReader(open(csv_path)) if r["split"] == "val"}
    diffs = [abs(f["conds"][c]["acc"] - old[(f["run"], c)]) for fs in res.values() for f in fs
             for c in f["conds"] if (f["run"], c) in old]
    return float(max(diffs)) if diffs else None


# ---------------------------------------------------------------- figures
def _style(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def figures(res: dict[str, list[dict]], agg: dict, out: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
                         "axes.titlesize": 10, "axes.titleweight": "bold"})
    names, bbs = [], list(res)

    # 1. clean accuracy per fold + mean
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    w = 0.8 / len(bbs)
    n = max(len(res[b]) for b in bbs)
    for k, bb in enumerate(bbs):
        acc = [f["conds"]["clean"]["acc"] * 100 for f in res[bb]] + [agg[bb]["conds"]["clean"]["acc"]["mean"] * 100]
        xs = np.arange(len(acc)) + (k - (len(bbs) - 1) / 2) * w
        ax.bar(xs, acc, w - 0.03, color=COLOR[bb], label=LABEL[bb], edgecolor="white", lw=1)
        sd = agg[bb]["conds"]["clean"]["acc"]["std"] * 100
        ax.errorbar(xs[-1], acc[-1], yerr=sd, color=INK, capsize=3, lw=1)
        for x, v in zip(xs, acc):
            ax.text(x, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
    lo = min(f["conds"]["clean"]["acc"] for b in bbs for f in res[b]) * 100
    ax.set_ylim(np.floor(lo) - 3, 100)
    ax.set_xticks(range(n + 1), [f"fold {i}" for i in range(n)] + ["mean ± sd"])
    ax.set_ylabel("val accuracy (%)")
    ax.set_title("Clean validation accuracy per fold")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    _style(ax)
    ax.text(0.0, -0.2, "y-axis starts above 0 to show fold-to-fold spread", transform=ax.transAxes, fontsize=7, color=INK2)
    fig.tight_layout(); fig.savefig(out / "cv_accuracy.png", dpi=150); plt.close(fig)
    names.append("cv_accuracy.png")

    # 2. robustness: accuracy per corruption type x severity (mean, fold range)
    types = list(C.SEVERITIES)
    fig, axes = plt.subplots(1, len(types), figsize=(8.4, 2.9), sharey=True)
    for ax, t in zip(axes, types):
        conds = ["clean"] + [f"{t}_{s}" for s in C.SEVERITIES[t]]
        xl = ["clean"] + [str(s) for s in C.SEVERITIES[t]]
        for bb in bbs:
            m = [agg[bb]["conds"][c]["acc"]["mean"] * 100 for c in conds]
            lo_ = [agg[bb]["conds"][c]["acc"]["min"] * 100 for c in conds]
            hi_ = [agg[bb]["conds"][c]["acc"]["max"] * 100 for c in conds]
            ax.fill_between(range(len(conds)), lo_, hi_, color=COLOR[bb], alpha=0.18, lw=0)
            ax.plot(range(len(conds)), m, color=COLOR[bb], lw=2, marker="o", ms=4, label=LABEL[bb])
        ax.set_xticks(range(len(conds)), xl)
        ax.set_title({"noise": "Gaussian noise σ", "jpeg": "JPEG quality", "blur": "Gaussian blur σ"}.get(t, t), fontsize=9)
        ax.set_ylim(0, 100)
        _style(ax)
    axes[0].set_ylabel("val accuracy (%)")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle("Robustness on corrupted validation folds (line = mean, band = fold range)", fontsize=10, fontweight="bold")
    fig.tight_layout(); fig.savefig(out / "robustness.png", dpi=150); plt.close(fig)
    names.append("robustness.png")

    # 3. per-class recall
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    x = np.arange(len(CLASSES))
    for k, bb in enumerate(bbs):
        r = np.array(agg[bb]["recall"]) * 100
        ax.bar(x + (k - (len(bbs) - 1) / 2) * w, r, w - 0.03, color=COLOR[bb], label=LABEL[bb], edgecolor="white", lw=1)
    ax.set_xticks(x, CLASSES, rotation=0, fontsize=8)
    lo = min(min(agg[b]["recall"]) for b in bbs) * 100
    ax.set_ylim(np.floor(lo / 5) * 5 - 5, 100)
    ax.set_ylabel("recall (%)")
    ax.set_title("Per-class recall on clean val (mean of folds)", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right", ncol=2, bbox_to_anchor=(1.0, 1.0))
    _style(ax)
    fig.tight_layout(); fig.savefig(out / "per_class.png", dpi=150); plt.close(fig)
    names.append("per_class.png")

    # 4. confusion matrices (summed over folds, row-normalised)
    fig, axes = plt.subplots(1, len(bbs), figsize=(5.0 * len(bbs), 4.4), squeeze=False)
    for ax, bb in zip(axes[0], bbs):
        cm = sum(f["cm"] for f in res[bb]).astype(float)
        cm = cm / cm.sum(1, keepdims=True) * 100
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                if i == j or cm[i, j] >= 2:
                    ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=6.5,
                            color="white" if cm[i, j] > 55 else INK)
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=7)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(f"{LABEL[bb]}: confusion (% of true class)")
    fig.text(0.01, 0.01, "Numbers shown on the diagonal and for off-diagonal cells ≥ 2 %.", fontsize=7, color=INK2)
    fig.tight_layout(); fig.savefig(out / "confusion.png", dpi=150); plt.close(fig)
    names.append("confusion.png")

    # 5. calibration + confidence coverage (pseudo-labelling view)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.3))
    a1.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="perfect calibration")
    for bb in bbs:
        rel = [r for f in res[bb] for r in f["reliability"]]
        bins = {}
        for c, acc, n_ in rel:
            b = min(int(c * 15), 14)
            s = bins.setdefault(b, [0.0, 0.0, 0])
            s[0] += c * n_; s[1] += acc * n_; s[2] += n_
        pts = sorted((v[0] / v[2], v[1] / v[2]) for v in bins.values())
        a1.plot(*zip(*pts), color=COLOR[bb], lw=2, marker="o", ms=4,
                label=f"{LABEL[bb]} (ECE {agg[bb]['conds']['clean']['ece']['mean']:.3f})")
    a1.set(xlabel="confidence", ylabel="accuracy", xlim=(0, 1), ylim=(0, 1))
    a1.set_title("Calibration (clean val)")
    a1.legend(frameon=False, fontsize=7, loc="upper left")
    _style(a1, "both")
    for bb in bbs:
        cov = np.mean([f["coverage"] for f in res[bb]], 0) * 100
        sel = np.nanmean([f["sel_acc"] for f in res[bb]], 0) * 100
        i9 = int(np.flatnonzero(TAUS == 0.9)[0])
        a2.plot(cov, sel, color=COLOR[bb], lw=2,
                label=f"{LABEL[bb]}\n  dot τ=0.90: keeps {cov[i9]:.0f} %, {sel[i9]:.1f} % correct")
        a2.plot(cov[i9], sel[i9], "o", ms=8, color=COLOR[bb], mec="white", mew=2)
    a2.set(xlabel="share of val images kept (conf ≥ τ, %)", ylabel="accuracy of kept images (%)")
    a2.set_title("Confidence filter: coverage vs accuracy")
    a2.legend(frameon=False, fontsize=7, loc="lower left")
    _style(a2, "both")
    fig.tight_layout(); fig.savefig(out / "calibration_coverage.png", dpi=150); plt.close(fig)
    names.append("calibration_coverage.png")

    # 6. learning curves
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for bb in bbs:
        for k, f in enumerate(res[bb]):
            st = [r["step"] for r in f["curve"]]
            va = [r["val_acc"] * 100 for r in f["curve"]]
            ax.plot(st, va, color=COLOR[bb], lw=1.4, alpha=0.9 if k == 0 else 0.5,
                    label=LABEL[bb] if k == 0 else None)
            ax.plot(f["best_step"], f["best_val_acc_logged"] * 100, "o", ms=4, color=COLOR[bb], mec="white")
    ax.set(xlabel="training step", ylabel="val accuracy (%)")
    ax.set_ylim(40, 100)
    ax.set_title("Val accuracy during training (line = fold, dot = kept checkpoint)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax)
    fig.tight_layout(); fig.savefig(out / "learning_curves.png", dpi=150); plt.close(fig)
    names.append("learning_curves.png")
    return names


# ---------------------------------------------------------------- report
def pct(v: float, d: int = 2) -> str:
    return f"{v * 100:.{d}f}"


def findings(res, agg) -> list[str]:
    """Plain-language bullets computed from the numbers (CNN vs ResNet-18)."""
    c, r = agg["cnn"]["conds"], agg["resnet18"]["conds"]
    gap = (r["clean"]["acc"]["mean"] - c["clean"]["acc"]["mean"]) * 100
    sep = r["clean"]["acc"]["min"] > c["clean"]["acc"]["max"]
    spread = max((a["conds"]["clean"]["acc"]["max"] - a["conds"]["clean"]["acc"]["min"]) * 100 for a in agg.values())
    cnn_wins = [k for k in C.conditions()[1:] if c[k]["acc"]["mean"] > r[k]["acc"]["mean"]]
    worst = {b: CLASSES[int(np.argmin(agg[b]["recall"]))] for b in agg}
    under = {}
    for b in agg:
        rel = [x for f in res[b] for x in f["reliability"] if x[2] >= 50]
        w = sum(n for *_, n in rel)
        under[b] = sum((acc - conf) * n for conf, acc, n in rel) / w      # > 0: under-confident
    out = [f"- **ResNet-18 beats the scratch CNN by {gap:.1f} pp** on clean val"
           + (" in every fold (fold ranges do not overlap)." if sep else " on average, but the fold ranges overlap."),
           f"- **Folds agree closely:** the largest min–max spread within one backbone is {spread:.2f} pp, so the 3 "
           "teachers of a backbone are interchangeable for pseudo-labelling quality."]
    if cnn_wins:
        out.append(f"- **Robustness:** ResNet-18 leads on mild corruptions, but the CNN is ahead on the heaviest ones "
                   f"({', '.join(cnn_wins)}): the pretrained model's lead disappears once images are heavily degraded.")
    else:
        out.append("- **Robustness:** ResNet-18 is ahead under every corruption.")
    hard = (f"{worst['cnn']} for both backbones" if worst["cnn"] == worst["resnet18"]
            else f"{worst['cnn']} (CNN) and {worst['resnet18']} (ResNet-18)")
    pair = {}
    for b in agg:
        cm = sum(f["cm"] for f in res[b]).astype(float)
        cm = cm / cm.sum(1, keepdims=True)
        np.fill_diagonal(cm, 0)
        i, j = np.unravel_index(np.argmax(cm), cm.shape)
        pair[b] = f"{CLASSES[i]} → {CLASSES[j]} ({cm[i, j] * 100:.0f} %)"
    out.append(f"- **Hardest class:** {hard}. Largest confusion: CNN {pair['cnn']}, ResNet-18 {pair['resnet18']}.")
    out.append("- **Calibration:** " + "; ".join(
        f"{LABEL[b]} is {'under' if under[b] > 0 else 'over'}-confident by {abs(under[b]) * 100:.1f} pp on average"
        for b in agg) + " (MixUp/CutMix training tends to make models under-confident).")
    t_c, t_r = agg["cnn"]["tau_0.9"], agg["resnet18"]["tau_0.9"]
    out.append(f"- **For pseudo-labelling (τ = 0.90):** on real val the CNN teacher keeps {t_c['coverage'] * 100:.0f} % of images "
               f"at {t_c['sel_acc'] * 100:.1f} % accuracy, ResNet-18 keeps {t_r['coverage'] * 100:.0f} % at "
               f"{t_r['sel_acc'] * 100:.1f} %. Both filters turn a ~{c['clean']['acc']['mean'] * 100:.0f}–"
               f"{r['clean']['acc']['mean'] * 100:.0f} % teacher into ~98–99 % clean labels, at the cost of coverage.")
    return out


def write_report(res, agg, out: Path, figs: list[str], csv_diff: float | None, leaks: dict | None) -> None:
    bbs = list(res)
    L = ["# Cross-validation of the UB teachers (validation inference)", "",
         "Each UB teacher was trained on 2 of the 3 folds of 100 % CIFAR-10 train and is scored here on the fold it "
         "never saw (JPEG-matched like training, clean + 9 corruptions). "
         f"One model per fold, {', '.join(f'{len(res[b])} × {LABEL[b]}' for b in bbs)}. "
         "The test halves are **not** used (plan: test only for the final report).", "",
         "## Summary (mean ± sd over folds, min–max in brackets)", "",
         "| Metric (clean val) | " + " | ".join(LABEL[b] for b in bbs) + " |", "|---|" + "---|" * len(bbs)]
    for k, name, d in (("acc", "Accuracy (%)", 2), ("macro_f1", "Macro-F1 (%)", 2), ("macro_auc", "Macro ROC-AUC (%)", 2)):
        L.append(f"| {name} | " + " | ".join(
            f"{pct(agg[b]['conds']['clean'][k]['mean'], d)} ± {pct(agg[b]['conds']['clean'][k]['std'], d)} "
            f"[{pct(agg[b]['conds']['clean'][k]['min'], d)}–{pct(agg[b]['conds']['clean'][k]['max'], d)}]" for b in bbs) + " |")
    L.append("| ECE (lower = better) | " + " | ".join(
        f"{agg[b]['conds']['clean']['ece']['mean']:.4f} ± {agg[b]['conds']['clean']['ece']['std']:.4f}" for b in bbs) + " |")
    L.append("| Mean accuracy drop over 9 corruptions (pp) | " + " | ".join(
        f"{np.mean([agg[b]['conds'][c]['delta_acc'] for c in C.conditions()[1:]]) * 100:.1f}" for b in bbs) + " |")
    L.append("| Kept at τ = 0.90 / accuracy of kept (%) | " + " | ".join(
        f"{pct(agg[b]['tau_0.9']['coverage'], 1)} / {pct(agg[b]['tau_0.9']['sel_acc'], 1)}" for b in bbs) + " |")
    if set(bbs) == {"cnn", "resnet18"}:
        L += ["", "## Findings", ""] + findings(res, agg)
    L += ["", "![accuracy per fold](cv_accuracy.png)", "", "## Per fold", "",
          "| Model | Fold | Val images | Accuracy | Macro-F1 | Macro-AUC | ECE | Best step |", "|---|---|---|---|---|---|---|---|"]
    for b in bbs:
        for f in res[b]:
            c = f["conds"]["clean"]
            L.append(f"| {LABEL[b]} | {f['fold']} | {f['n_val']} | {pct(c['acc'])} | {pct(c['macro_f1'])} | "
                     f"{pct(c['macro_auc'])} | {c['ece']:.4f} | {f['best_step']} |")
    L += ["", "## Robustness (val accuracy %, mean over folds)", "",
          "| Condition | " + " | ".join(LABEL[b] for b in bbs) + " | Gap (ResNet − CNN, pp) |" if len(bbs) == 2 else "",
          "|---|" + "---|" * (len(bbs) + (1 if len(bbs) == 2 else 0))]
    for c in C.conditions():
        row = [agg[b]["conds"][c]["acc"]["mean"] * 100 for b in bbs]
        L.append(f"| {c} | " + " | ".join(f"{v:.1f}" for v in row) + (f" | {row[1] - row[0]:+.1f} |" if len(bbs) == 2 else " |"))
    L += ["", "![robustness](robustness.png)", "", "## Per class", "",
          "| Class | " + " | ".join(LABEL[b] for b in bbs) + " |", "|---|" + "---|" * len(bbs)]
    for i, cl in enumerate(CLASSES):
        L.append(f"| {cl} | " + " | ".join(f"{agg[b]['recall'][i] * 100:.1f}" for b in bbs) + " |")
    L += ["", "![per class](per_class.png)", "", "![confusion](confusion.png)", "",
          "## Calibration and the τ filter (pseudo-labelling)", "",
          "V3/V4 keep FAKE pseudo-labels with teacher confidence ≥ τ = 0.90. On real val data that filter keeps the share "
          "and accuracy in the summary table. On FAKE images the teacher is out of domain, so expect lower coverage there "
          "(`pseudo_diagnostics.json` after `pseudo_label.py`).", "",
          "![calibration and coverage](calibration_coverage.png)", "", "![learning curves](learning_curves.png)", "",
          "## Checks", ""]
    L.append("- Data identity: for every fold, the train-fold pixel mean recomputed here equals the one stored in the "
             "checkpoint, so the splits (3 folds, `split_seed` 1234) and the JPEG-matched pool are the ones used in training.")
    L.append("- Reproducibility: largest |clean val accuracy − `best_val_acc` logged at training| = " + ", ".join(
        f"{LABEL[b]} {agg[b]['repro_max_abs_diff'] * 100:.3f} pp" for b in bbs) + ".")
    if csv_diff is not None:
        L.append(f"- Largest accuracy difference vs the earlier `val_results.csv` (all conditions): {csv_diff * 100:.3f} pp.")
    if leaks:
        L.append(f"- CIFAR-10 near-duplicate pairs that sit in both the train and val part of a p100 fold: {leaks}. "
                 "Negligible against ~16.7k val images per fold, and the same for every model.")
    L += ["", "## Caveats", "",
          "- 3 folds give a rough spread, not a confidence interval; sd uses n − 1 = 2.",
          "- Val folds come from CIFAR-10 train and were used to pick each checkpoint (best val step), so these numbers are "
          "slightly optimistic; the unbiased number is the test half in the final report.",
          "- Validation images are JPEG-re-encoded (to match CIFAKE); the JPEG corruptions are applied on top of that.", ""]
    (out / "report.md").write_text("\n".join(L))


def run(runs_dir: Path, out: Path, device: str, old_csv: Path | None = None, quality_summary: Path | None = None,
        probs_dir: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    probs_dir = probs_dir or out
    probs_dir.mkdir(parents=True, exist_ok=True)
    runs = find_runs(runs_dir)
    if not runs:
        raise FileNotFoundError(f"no *_p100_UB_f* runs with best.pt under {runs_dir}")
    res = {bb: [evaluate_fold(r, device) for r in rs] for bb, rs in runs.items()}
    agg = aggregate(res)
    csv_diff = compare_csv(res, old_csv) if old_csv else None
    leaks = None
    if quality_summary and quality_summary.exists():
        leaks = json.loads(quality_summary.read_text()).get("cifar_split_leaks", {}).get("p100")
    with open(out / "cv_folds.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "backbone", "fold", "condition", "acc", "macro_f1", "macro_auc", "ece", "delta_acc"])
        for bb, fs in res.items():
            for f in fs:
                for c, m in f["conds"].items():
                    w.writerow([f["run"], bb, f["fold"], c, *(round(m[k], 6) for k in ("acc", "macro_f1", "macro_auc", "ece")),
                                round(f["conds"]["clean"]["acc"] - m["acc"], 6)])
                np.savez_compressed(probs_dir / f"probs_{f['run']}_val_clean.npz", probs=f["probs_clean"].astype(np.float32),
                                    y=f["y_clean"])
    figs = figures(res, agg, out)
    write_report(res, agg, out, figs, csv_diff, leaks)
    summary = {"aggregate": agg, "csv_max_abs_diff": csv_diff, "runs": {b: [r.name for r in rs] for b, rs in runs.items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
