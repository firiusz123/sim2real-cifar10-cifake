"""README figures from the finished grid + leakage control (clean Test-B). Needs verdict.json and control.json.

  python scripts/plot_results.py      -> docs/figures/results_*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from s2r.config import LEVELS, TAUS  # noqa: E402
from s2r.data.cifar import CLASSES  # noqa: E402

RUNS, RES, OUT = Path("runs"), Path("docs/results"), Path("docs/figures")
OUT.mkdir(parents=True, exist_ok=True)
teachers = json.loads(Path("artifacts/teachers.json").read_text())
verdict = json.loads((RES / "verdict.json").read_text())
control = json.loads((RES / "control.json").read_text())
BB_NAME = {"cnn": "Scratch CNN", "resnet18": "ResNet-18 (ImageNet)"}

# palette: tau = ordered -> one blue ramp (light -> dark); V1 = orange; teacher = gray
TAU_COL = {0.0: "#84b9f3", 0.7: "#257de0", 0.9: "#1757ac"}
TAU_MK = {0.0: "o", 0.7: "s", 0.9: "^"}
V1_COL, TEACH_COL, INK, INK2, GRID = "#f47230", "#8a8a8a", "#191919", "#666666", "#e6e6e6"
DIV = LinearSegmentedColormap.from_list("div", ["#c43a3b", "#ec4647", "#efefef", "#257de0", "#1757ac"])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titleweight": "bold", "axes.titlesize": 11})


def probs(run: str) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(RUNS / run / "probs_test_b_clean.npz")
    return d["probs"].argmax(1), d["y"]


def acc(run: str) -> float:
    p, y = probs(run)
    return float((p == y).mean()) * 100


def cm(run: str) -> np.ndarray:
    p, y = probs(run)
    m = np.zeros((10, 10))
    np.add.at(m, (y, p), 1)
    return m / m.sum(1, keepdims=True) * 100


def tag(t: float) -> str:
    return f"t{round(t * 100):02d}"


def s_run(bb, lv, t, ctrl=False):
    f = teachers[bb]["fold"]
    return f"{bb}_p{lv}_S_{tag(t)}_f{f}" + (f"_T{lv}" if ctrl else "")


def v1_run(bb, lv):
    return teachers[bb]["run"].split("/")[-1] if lv == 100 else f"{bb}_p{lv}_V1_f{teachers[bb]['fold']}"


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# 1. accuracy vs real share ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax, bb in zip(axes, teachers):
    t_acc = acc(v1_run(bb, 100))
    ax.axhline(t_acc, color=TEACH_COL, ls="--", lw=1.5)
    ax.text(1, t_acc + 0.4, f"teacher (100 % real) {t_acc:.1f}", color=INK2, fontsize=8.5)
    xs = [lv for lv in LEVELS if lv > 0]
    ax.plot(xs, [acc(v1_run(bb, lv)) for lv in xs], color=V1_COL, lw=2, marker="D", ms=7,
            mec="white", mew=1.5, label="V1: real only", zorder=4)
    for t in TAUS:
        ys = [acc(s_run(bb, lv, t)) for lv in LEVELS]
        ax.plot(LEVELS, ys, color=TAU_COL[t], lw=2, marker=TAU_MK[t], ms=8, mec="white", mew=1.5,
                label=f"S: real + FAKE, τ {t:.2f}", zorder=3)
        ax.scatter([20], [acc(s_run(bb, 20, t, ctrl=True))], s=70, marker=TAU_MK[t], facecolor="white",
                   edgecolor=TAU_COL[t], lw=2, zorder=5, label=f"C: τ {t:.2f}, 20 % teacher" if bb == "cnn" else None)
    ax.set_title(BB_NAME[bb], loc="left", color=INK)
    ax.set_xlabel("real CIFAR-10 used (% of train)")
    ax.set_xticks(LEVELS)
    style(ax)
axes[0].set_ylabel("Test-B accuracy (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.07))
fig.tight_layout()
fig.savefig(OUT / "results_accuracy_vs_real.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# 2. delta heatmap S - V1 (+ control row at 20 %) --------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
norm = TwoSlopeNorm(vcenter=0, vmin=-4, vmax=4)   # clipped: small effects matter
for ax, bb in zip(axes, teachers):
    rows = [f"S  τ {t:.2f}" for t in TAUS] + [f"C  τ {t:.2f}" for t in TAUS]
    M = np.full((6, len(LEVELS)), np.nan)
    V = [[""] * len(LEVELS) for _ in range(6)]
    for r in verdict:
        if r["backbone"] != bb:
            continue
        i, j = TAUS.index(r["tau"]), LEVELS.index(r["real_pct"])
        M[i, j] = r["diff"] * 100
        V[i][j] = r["verdict"]
    for r in control:
        if r["backbone"] != bb:
            continue
        i, j = 3 + TAUS.index(r["tau"]), LEVELS.index(r["real_pct"])
        M[i, j] = r["fake_diff"] * 100
        V[i][j] = r["fake_verdict"]
    ax.imshow(np.where(np.isnan(M), 0, M), cmap=DIV, norm=norm, aspect="auto")
    ax.imshow(np.where(np.isnan(M), 1, np.nan), cmap=LinearSegmentedColormap.from_list("w", ["white", "white"]),
              aspect="auto")
    for i in range(6):
        for j in range(len(LEVELS)):
            if np.isnan(M[i, j]):
                continue
            mark = {"rescue": " ▲", "trap": " ▼"}.get(V[i][j], "")
            strong = abs(M[i, j]) > 1.8
            ax.text(j, i, f"{M[i, j]:+.1f}{mark}", ha="center", va="center", fontsize=8.5,
                    color="white" if strong else INK, fontweight="bold" if mark else "normal")
    ax.axhline(2.5, color="white", lw=4)
    ax.set_xticks(range(len(LEVELS)), [f"{lv} %" for lv in LEVELS])
    ax.set_yticks(range(6), rows)
    ax.set_xlabel("real CIFAR-10 used")
    ax.set_title(BB_NAME[bb], loc="left", color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
fig.text(0.5, -0.04, "Δ Test-B accuracy vs V1 at the same real % (pp; 0 % real vs V1 at 20 %, 100 % vs the teacher). "
         "▲ rescue, ▼ trap (≥ 1 pp and 95 % CI excludes 0). S = labels from 100 % teacher, C = from 20 % teacher.",
         ha="center", fontsize=8.5, color=INK2)
fig.tight_layout()
fig.savefig(OUT / "results_delta_heatmap.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# 3. per-class gap student (tau 0.90) - teacher, per real share ------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
norm = TwoSlopeNorm(vcenter=0, vmin=-50, vmax=50)
for ax, bb in zip(axes, teachers):
    pt, y = probs(v1_run(bb, 100))
    t_cls = np.array([(pt[y == c] == c).mean() for c in range(10)]) * 100
    M = []
    for lv in LEVELS:
        ps, _ = probs(s_run(bb, lv, 0.9))
        M.append(np.array([(ps[y == c] == c).mean() for c in range(10)]) * 100 - t_cls)
    M = np.array(M)
    ax.imshow(M, cmap=DIV, norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(10):
            ax.text(j, i, f"{M[i, j]:+.0f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(M[i, j]) > 25 else INK)
    ax.set_xticks(range(10), CLASSES, rotation=40, ha="right")
    ax.set_yticks(range(len(LEVELS)), [f"{lv} % real" for lv in LEVELS])
    ax.set_title(BB_NAME[bb], loc="left", color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
fig.text(0.5, -0.05, "Per-class Test-B accuracy: student S (τ 0.90) − its teacher (pp). Red = student worse.",
         ha="center", fontsize=8.5, color=INK2)
fig.tight_layout()
fig.savefig(OUT / "results_per_class_gap.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# 4. confusion-matrix differences for the three key cases ------------------------------------
cases = [("cnn", s_run("cnn", 20, 0.9, ctrl=True), v1_run("cnn", 20),
          "CNN, 20 % real: C τ 0.90 − V1\n(real rescue, no leakage)"),
         ("cnn", s_run("cnn", 0, 0.0), v1_run("cnn", 100),
          "CNN, 0 % real (FAKE only) τ 0 − teacher\n(domain gap)"),
         ("resnet18", s_run("resnet18", 20, 0.0, ctrl=True), v1_run("resnet18", 20),
          "ResNet-18, 20 % real: C τ 0 − V1\n(trap, no leakage)")]
fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
for ax, (bb, a, b, title) in zip(axes, cases):
    D = cm(a) - cm(b)
    lim = max(5, np.ceil(np.abs(D).max() / 5) * 5)
    good = np.where(np.eye(10, dtype=bool), D, -D)    # colour = better/worse: more correct or fewer mistakes = blue
    ax.imshow(good, cmap=DIV, norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim))
    for i in range(10):
        for j in range(10):
            if abs(D[i, j]) >= 1:
                ax.text(j, i, f"{D[i, j]:+.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if abs(D[i, j]) > lim * 0.6 else INK,
                        fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(10), CLASSES, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    ax.tick_params(length=0)
axes[0].set_ylabel("true class")
fig.text(0.5, -0.07, "Difference of row-normalised confusion matrices (numbers = change in pp of the true class; cells < 1 pp "
         "blank). Colour = better (blue) or worse (red): more correct on the diagonal, fewer mistakes off it.",
         ha="center", fontsize=8.5, color=INK2)
fig.tight_layout()
fig.savefig(OUT / "results_confusion_diff.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("wrote", *sorted(p.name for p in OUT.glob("results_*.png")))
