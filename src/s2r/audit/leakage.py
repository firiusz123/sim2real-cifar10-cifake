"""Leakage audit: semantic near-copies between the FAKE pool and real CIFAR-10, cosine similarity of fixed
ResNet-50 (ImageNet) embeddings.

  FAKE vs test   a FAKE near-copy of a test image lets V2-V4 peek at the test set -> flagged, removed
  FAKE vs train  the CV validation folds are cut from CIFAR-10 train: a FAKE near-copy of a val image
                 inflates val accuracy and biases checkpoint choice of V2-V4 only -> flagged, removed
  test vs train  CIFAR-10's own repeats (known, ~ciFAIR); same for every variant -> reported only

Pixel-level repeats are the quality check's job (s2r.data.quality); this audit catches the same scene
re-generated, which never matches pixel by pixel.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
REFS = ("test", "train")            # FAKE is compared with both; a hit on either removes the FAKE image


def build_embedder(device: str, pretrained: bool = True) -> torch.nn.Module:
    m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    m.fc = torch.nn.Identity()
    return m.eval().to(device)


@torch.no_grad()
def embed(model: torch.nn.Module, x: np.ndarray, device: str, batch: int = 512, size: int = 224) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(x), batch):
        t = torch.from_numpy(x[i:i + batch]).to(device).permute(0, 3, 1, 2).float() / 255.0
        t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            e = model((t - mean) / std)
        out.append(F.normalize(e.float(), dim=1))
    return torch.cat(out)


@torch.no_grad()
def nearest(fake_emb: torch.Tensor, test_emb: torch.Tensor, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """For each FAKE row: (max cosine sim, index of nearest reference image)."""
    sims, idxs = [], []
    for i in range(0, len(fake_emb), chunk):
        s = fake_emb[i:i + chunk] @ test_emb.T
        v, j = s.max(dim=1)
        sims.append(v.cpu())
        idxs.append(j.cpu())
    return torch.cat(sims).numpy(), torch.cat(idxs).numpy()


def flag(nn: dict[str, tuple[np.ndarray, np.ndarray]], ids: np.ndarray, threshold: float) -> list[tuple[str, str]]:
    """(FAKE id, reason) for every FAKE image above threshold against any reference set; first hit wins."""
    out, seen = [], set()
    for ref in REFS:
        sims, idx = nn[ref]
        for k in np.flatnonzero(sims >= threshold):
            if k not in seen:
                seen.add(k)
                out.append((str(ids[k]), f"{ref}[{idx[k]}] cos={sims[k]:.4f}"))
    return sorted(out)


def save_nn(path: Path, nn: dict, ids: np.ndarray, tt: tuple[np.ndarray, np.ndarray] | None) -> None:
    arrs = {f"{r}_{k}": v for r, (s, j) in nn.items() for k, v in (("sims", s), ("idx", j))}
    if tt is not None:
        arrs["tt_sims"], arrs["tt_idx"] = tt
    np.savez(path, ids=ids, **arrs)


def load_nn(path: Path):
    d = np.load(path)
    nn = {r: (d[f"{r}_sims"], d[f"{r}_idx"]) for r in REFS}
    tt = (d["tt_sims"], d["tt_idx"]) if "tt_sims" in d else None
    return nn, d["ids"], tt


def _pairs_figure(path: Path, title: str, top: np.ndarray, sims, idx, x_a, x_b, la: str, lb: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = max(len(top), 1)
    fig, axes = plt.subplots(2, k, figsize=(k * 1.1, 2.6), squeeze=False)
    for c, i in enumerate(top):
        axes[0, c].imshow(x_a[i]); axes[0, c].set_title(f"{sims[i]:.3f}", fontsize=7)
        axes[1, c].imshow(x_b[idx[i]])
    for ax in axes.ravel():
        ax.axis("off")
    axes[0, 0].text(-40, 16, la, fontsize=8)
    axes[1, 0].text(-40, 16, lb, fontsize=8)
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_report(out_dir: Path, nn: dict, ids: np.ndarray, x_fake: np.ndarray, refs: dict[str, np.ndarray],
                 threshold: float, tt: tuple[np.ndarray, np.ndarray] | None = None,
                 test_halves: dict[str, np.ndarray] | None = None, top_k: int = 20, report_dir: Path | None = None) -> dict:
    """nn[ref] = (sims, idx) per FAKE image; refs[ref] = reference images; tt = test-vs-train (report only).
    Pipeline files (nn.npz, flagged.txt/.tsv) go to out_dir; report.md, summary.json and figures to report_dir."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    rep = Path(report_dir) if report_dir else out_dir
    rep.mkdir(parents=True, exist_ok=True)
    save_nn(out_dir / "nn.npz", nn, ids, tt)
    flagged = flag(nn, ids, threshold)
    (out_dir / "flagged.txt").write_text("".join(f"{i}\n" for i, _ in flagged))      # read by load_pool
    (out_dir / "flagged.tsv").write_text("id\treason\n" + "".join(f"{i}\t{r}\n" for i, r in flagged))

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for ref in REFS:
        ax.hist(nn[ref][0], bins=100, histtype="step", label=f"FAKE → {ref}")
    if tt is not None:
        ax.hist(tt[0], bins=100, histtype="step", ls=":", label="test → train")
    ax.axvline(threshold, color="red", ls="--", label=f"threshold {threshold}")
    ax.set(xlabel="max cosine similarity to nearest image", ylabel="# images", yscale="log")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(rep / "sim_hist.png", dpi=120)
    plt.close(fig)

    per_ref, figs = {}, []
    for ref in REFS:
        sims, idx = nn[ref]
        top = np.argsort(-sims)[:top_k]
        name = "top_pairs.png" if ref == "test" else f"top_pairs_{ref}.png"
        _pairs_figure(rep / name, f"FAKE (top) vs nearest CIFAR-10 {ref} (bottom)", top, sims, idx,
                      x_fake, refs[ref], "FAKE", ref.upper())
        figs.append(name)
        q = np.quantile(sims, [0.5, 0.9, 0.99, 0.999]).round(4).tolist()
        per_ref[ref] = {"n_ref": int(len(refs[ref])), "n_flagged": int((sims >= threshold).sum()),
                        "sim_max": float(sims.max()), "sim_quantiles_50_90_99_999": q,
                        "top": [{"fake": str(ids[k]), "ref_idx": int(idx[k]), "sim": float(sims[k])} for k in top]}

    tt_info = None
    if tt is not None:
        s, j = tt
        top = np.argsort(-s)[:top_k]
        _pairs_figure(rep / "top_pairs_test_train.png", "CIFAR-10 test (top) vs nearest train (bottom): report only",
                      top, s, j, refs["test"], refs["train"], "TEST", "TRAIN")
        figs.append("top_pairs_test_train.png")
        hit = np.flatnonzero(s >= threshold)
        tt_info = {"n_above": int(len(hit)), "sim_max": float(s.max())}
        if test_halves:
            tt_info["per_half"] = {h: int(np.isin(v, hit).sum()) for h, v in test_halves.items()}

    summary = {"n_fake": int(len(ids)), "threshold": threshold, "n_flagged": len(flagged),
               "per_ref": per_ref, "test_vs_train": tt_info}
    (rep / "summary.json").write_text(json.dumps(summary, indent=2))

    rows = "\n".join(f"| FAKE → {r} | {per_ref[r]['n_ref']} | " + " / ".join(map(str, per_ref[r]["sim_quantiles_50_90_99_999"]))
                     + f" | {per_ref[r]['sim_max']:.4f} | **{per_ref[r]['n_flagged']}** |" for r in REFS)
    tt_md = ""
    if tt_info:
        tt_md = (f"\n**CIFAR-10 test vs train (report only, the benchmark is not changed):** {tt_info['n_above']} test images "
                 f"have a train image above the threshold (max {tt_info['sim_max']:.4f})"
                 + (f", per half {tt_info['per_half']}" if "per_half" in tt_info else "") + ". Same for every variant.\n")
    (rep / "report.md").write_text(
        "# Leakage audit\n\n"
        "- Embedder: ResNet-50 ImageNet (IMAGENET1K_V2), 224 bilinear upsample, penultimate layer, L2-normalised.\n"
        "- FAKE vs **test**: a near-copy would let V2–V4 see test images. FAKE vs **train**: CV validation folds come "
        "from CIFAR-10 train, so a near-copy would inflate V2–V4 validation scores and bias checkpoint choice.\n"
        f"- FAKE images: {len(ids)} · threshold **{threshold}** (cosine)\n\n"
        "| comparison | reference images | sim median / p90 / p99 / p99.9 | max | flagged |\n|---|---|---|---|---|\n"
        f"{rows}\n\n"
        f"**{len(flagged)} FAKE images flagged and removed** (`artifacts/audit/flagged.txt`; reasons in `artifacts/audit/flagged.tsv`).\n{tt_md}\n"
        "![histogram](sim_hist.png)\n\n"
        f"Top {top_k} pairs per comparison (top row = query, bottom row = nearest neighbour). **Check by eye:**\n\n"
        + "".join(f"![{f}]({f})\n\n" for f in figs)
        + "Visual verdict: _TODO (fill in after looking at the top_pairs*.png figures)_\n"
    )
    return summary
