"""Near-duplicate audit: every FAKE image vs every CIFAR-10 test image, cosine similarity of fixed embeddings."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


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
    """For each FAKE row: (max cosine sim, index of nearest test image)."""
    sims, idxs = [], []
    for i in range(0, len(fake_emb), chunk):
        s = fake_emb[i:i + chunk] @ test_emb.T
        v, j = s.max(dim=1)
        sims.append(v.cpu())
        idxs.append(j.cpu())
    return torch.cat(sims).numpy(), torch.cat(idxs).numpy()


def write_report(out_dir: Path, sims: np.ndarray, nn_idx: np.ndarray, ids: np.ndarray,
                 x_fake: np.ndarray, x_test: np.ndarray, threshold: float, top_k: int = 20) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "nn.npz", sims=sims, nn_idx=nn_idx, ids=ids)
    flagged = ids[sims >= threshold]
    (out_dir / "flagged.txt").write_text("".join(f"{i}\n" for i in flagged))

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(sims, bins=100)
    ax.axvline(threshold, color="red", ls="--", label=f"threshold {threshold}")
    ax.set(xlabel="max cosine sim to CIFAR-10 test", ylabel="# FAKE images", yscale="log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "sim_hist.png", dpi=120)
    plt.close(fig)

    top = np.argsort(-sims)[:top_k]
    fig, axes = plt.subplots(2, top_k, figsize=(top_k * 1.1, 2.6))
    for c, k in enumerate(top):
        axes[0, c].imshow(x_fake[k]); axes[0, c].set_title(f"{sims[k]:.3f}", fontsize=7)
        axes[1, c].imshow(x_test[nn_idx[k]])
        for r in (0, 1):
            axes[r, c].axis("off")
    axes[0, 0].text(-40, 16, "FAKE", fontsize=8)
    axes[1, 0].text(-40, 16, "TEST", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "top_pairs.png", dpi=140)
    plt.close(fig)

    q = np.quantile(sims, [0.5, 0.9, 0.99, 0.999]).round(4).tolist()
    summary = {
        "n_fake": int(len(sims)), "n_test": int(len(x_test)), "threshold": threshold,
        "n_flagged": int(len(flagged)), "sim_max": float(sims.max()),
        "sim_quantiles_50_90_99_999": q,
        "top": [{"fake": str(ids[k]), "test_idx": int(nn_idx[k]), "sim": float(sims[k])} for k in top],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "report.md").write_text(
        f"# Leakage audit\n\n"
        f"- Embedder: ResNet-50 ImageNet (IMAGENET1K_V2), 224 bilinear upsample, penultimate layer, L2-normalised.\n"
        f"- FAKE images: {len(sims)} · CIFAR-10 test images: {len(x_test)}\n"
        f"- Max cosine similarity per FAKE image: median {q[0]}, p90 {q[1]}, p99 {q[2]}, p99.9 {q[3]}, max {sims.max():.4f}\n"
        f"- Threshold: **{threshold}** → **{len(flagged)} FAKE images flagged and removed** (`flagged.txt`).\n\n"
        f"![histogram](sim_hist.png)\n\n"
        f"Top {top_k} pairs (top row FAKE, bottom row nearest test image). **Check by eye:**\n\n"
        f"![top pairs](top_pairs.png)\n\n"
        f"Visual verdict: _TODO (fill in after looking at top_pairs.png)_\n"
    )
    return summary
