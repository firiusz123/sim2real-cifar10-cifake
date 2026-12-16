"""Dataset quality control: integrity, repeated images, degenerate images.

Checks (all on decoded uint8 pixels, so file format does not matter):
  integrity     shape / dtype, labels in 0..9, CIFAR-10 class balance, FAKE pool size
  exact dups    identical pixels (hash) inside a set and between sets; identical CIFAR images with two labels
  near dups     Pearson correlation of 16x16 thumbnails >= threshold (catches re-encoding, brightness/contrast
                shifts, tiny edits). Semantic near-copies are the leakage audit's job (scripts/audit.py).
  degenerate    near-constant, very few colours, almost black / white

Policy: CIFAR-10 is the benchmark and is never changed, only reported (incl. repeats that land in both the
train and val part of a CV fold, or in train and test). FAKE images are dropped (`fake_drop.txt`) when they
repeat another FAKE image, repeat any CIFAR-10 image, or are degenerate; `load_pool` applies that list.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

N_CLASSES = 10


# ---------- exact duplicates ----------
def pixel_hashes(x: np.ndarray) -> np.ndarray:
    """One 128-bit hash per image of its raw uint8 pixels."""
    x = np.ascontiguousarray(x)
    return np.array([hashlib.blake2b(img.tobytes(), digest_size=16).hexdigest() for img in x])


def exact_groups(h: np.ndarray) -> list[np.ndarray]:
    """Groups (index arrays, ascending) of images with identical pixels inside one set."""
    _, inv, cnt = np.unique(h, return_inverse=True, return_counts=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.cumsum(cnt)[:-1]
    return [g for g in np.split(order, bounds) if len(g) > 1]


def exact_cross(h_a: np.ndarray, h_b: np.ndarray) -> np.ndarray:
    """Indices into A whose pixels also occur in B."""
    return np.flatnonzero(np.isin(h_a, h_b))


# ---------- near duplicates ----------
def thumb_features(x: np.ndarray, size: int = 16, device: str = "cpu") -> torch.Tensor:
    """uint8 [N,32,32,3] -> unit-norm, mean-centred thumbnails [N, 3*size*size] (cosine = Pearson r)."""
    out = []
    for i in range(0, len(x), 8192):
        t = torch.from_numpy(x[i:i + 8192]).to(device).permute(0, 3, 1, 2).float()
        t = F.adaptive_avg_pool2d(t, size).flatten(1)
        t = t - t.mean(1, keepdim=True)
        out.append(F.normalize(t, dim=1))
    return torch.cat(out)


@torch.no_grad()
def nearest_neighbour(a: torch.Tensor, b: torch.Tensor | None = None, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """For each row of A: (best similarity, index) in B. B=None -> inside A, excluding itself."""
    same = b is None
    b = a if same else b
    sims, idxs = [], []
    dt = torch.float16 if a.is_cuda else torch.float32
    bh = b.to(dt)
    for i in range(0, len(a), chunk):
        s = a[i:i + chunk].to(dt) @ bh.T
        if same:
            r = torch.arange(s.shape[0], device=s.device)
            s[r, r + i] = -2.0
        v, j = s.float().max(1)
        sims.append(v.cpu())
        idxs.append(j.cpu())
    return torch.cat(sims).numpy(), torch.cat(idxs).numpy()


def near_pairs(sim: np.ndarray, nn: np.ndarray, thr: float, valid: np.ndarray | None = None) -> np.ndarray:
    """[K,2] (i, j) with sim >= thr, i < j for within-set pairs listed once. valid masks out degenerate images."""
    keep = sim >= thr
    if valid is not None:
        keep &= valid & valid[nn]
    i = np.flatnonzero(keep)
    p = np.stack([np.minimum(i, nn[i]), np.maximum(i, nn[i])], 1) if len(i) else np.zeros((0, 2), int)
    return np.unique(p, axis=0)


# ---------- degenerate images ----------
@dataclass
class DegenerateRule:
    min_std: float = 4.0           # pixel std over the whole image (0..255)
    min_colours: int = 16          # distinct RGB values
    dark_mean: float = 8.0
    bright_mean: float = 247.0


def image_stats(x: np.ndarray) -> dict[str, np.ndarray]:
    xf = x.reshape(len(x), -1).astype(np.float32)
    rgb = x.reshape(len(x), -1, 3).astype(np.uint32)
    packed = np.sort((rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2], axis=1)
    colours = 1 + (np.diff(packed, axis=1) != 0).sum(1)
    return {"mean": xf.mean(1), "std": xf.std(1), "colours": colours}


def degenerate_reasons(stats: dict[str, np.ndarray], rule: DegenerateRule = DegenerateRule()) -> dict[str, np.ndarray]:
    return {
        "low_contrast": stats["std"] < rule.min_std,
        "few_colours": stats["colours"] < rule.min_colours,
        "too_dark": stats["mean"] < rule.dark_mean,
        "too_bright": stats["mean"] > rule.bright_mean,
    }


# ---------- labels / integrity ----------
def check_images(name: str, x: np.ndarray) -> list[str]:
    errs = []
    if x.ndim != 4 or x.shape[1:] != (32, 32, 3) or x.dtype != np.uint8:
        errs.append(f"{name}: expected uint8 [N,32,32,3], got {x.dtype} {x.shape}")
    return errs


def check_labels(name: str, y: np.ndarray, per_class: int | None) -> list[str]:
    errs = []
    if y.min() < 0 or y.max() >= N_CLASSES:
        errs.append(f"{name}: labels outside 0..{N_CLASSES - 1}")
    c = np.bincount(y, minlength=N_CLASSES).tolist()
    if per_class is not None and c != [per_class] * N_CLASSES:
        errs.append(f"{name}: class counts {c}, expected {per_class}/class")
    return errs


def label_conflicts(groups: list[np.ndarray], y: np.ndarray) -> list[np.ndarray]:
    """Exact-duplicate groups whose members carry different labels."""
    return [g for g in groups if len(set(y[g].tolist())) > 1]


def split_leaks(pairs: np.ndarray, a_idx: np.ndarray, b_idx: np.ndarray) -> int:
    """Number of pairs (into one pool) with one image in part A and the other in part B."""
    if not len(pairs):
        return 0
    in_a = np.isin(pairs, a_idx)
    in_b = np.isin(pairs, b_idx)
    return int(((in_a[:, 0] & in_b[:, 1]) | (in_a[:, 1] & in_b[:, 0])).sum())


# ---------- full run ----------
DROP_FILE = "fake_drop.txt"     # "<id>\t<reason>" per line; ids may hold spaces


def drop_path(artifacts) -> Path:
    return Path(artifacts) / "quality" / DROP_FILE


def run_qc(cifar_root, artifacts, near_thr: float = 0.98, device: str = "cpu",
           split_dir=None, rule: DegenerateRule = DegenerateRule(), expected_fake: int = 60000,
           report_dir=None) -> dict:
    """All checks on CIFAR-10 train/test + the cached FAKE pool. Writes the drop list to
    artifacts/quality/fake_drop.txt (read by load_pool) and summary.json, report.md, *.png to report_dir
    (default: artifacts/quality). Returns the summary; summary['errors'] lists hard failures."""
    from s2r.data.cifake import cache_path
    from s2r.data.cifar import load_cifar10

    Path(artifacts, "quality").mkdir(parents=True, exist_ok=True)
    out = Path(report_dir) if report_dir else Path(artifacts) / "quality"
    out.mkdir(parents=True, exist_ok=True)
    xtr, ytr = load_cifar10(cifar_root, "train")
    xte, yte = load_cifar10(cifar_root, "test")
    d = np.load(cache_path(artifacts))
    xf, ids = d["x"], d["ids"]
    sets = {"train": xtr, "test": xte, "fake": xf}

    errors = check_images("train", xtr) + check_images("test", xte) + check_images("fake", xf)
    errors += check_labels("train", ytr, 5000 if len(ytr) == 50000 else None)
    errors += check_labels("test", yte, 1000 if len(yte) == 10000 else None)
    warnings = []
    if len(xf) != expected_fake:
        warnings.append(f"FAKE pool has {len(xf)} images, CIFAKE ships {expected_fake}")

    # exact
    h = {k: pixel_hashes(x) for k, x in sets.items()}
    groups = {k: exact_groups(v) for k, v in h.items()}
    conflicts = {k: label_conflicts(groups[k], y) for k, y in (("train", ytr), ("test", yte))}
    x_exact = {"test-train": exact_cross(h["test"], h["train"]), "fake-train": exact_cross(h["fake"], h["train"]),
               "fake-test": exact_cross(h["fake"], h["test"])}

    # degenerate
    stats = {k: image_stats(x) for k, x in sets.items()}
    deg = {k: degenerate_reasons(s, rule) for k, s in stats.items()}
    deg_any = {k: np.any(np.stack(list(v.values())), 0) for k, v in deg.items()}

    # near (degenerate images excluded: flat images correlate with anything)
    feats = {k: thumb_features(x, device=device) for k, x in sets.items()}
    nn = {"train": nearest_neighbour(feats["train"]), "test": nearest_neighbour(feats["test"]),
          "fake": nearest_neighbour(feats["fake"]), "test-train": nearest_neighbour(feats["test"], feats["train"]),
          "fake-train": nearest_neighbour(feats["fake"], feats["train"]),
          "fake-test": nearest_neighbour(feats["fake"], feats["test"])}
    near = {k: near_pairs(*nn[k], near_thr, valid=deg_any[k] == 0) for k in ("train", "test", "fake")}
    x_near = {}
    for k in ("test-train", "fake-train", "fake-test"):
        s, j = nn[k]
        ok = (s >= near_thr) & ~deg_any[k.split("-")[0]] & ~deg_any[k.split("-")[1]][j]
        x_near[k] = np.flatnonzero(ok)

    # FAKE drop list: keep the first copy of every repeat
    reasons: dict[int, str] = {}
    for g in groups["fake"]:
        for i in g[1:]:
            reasons.setdefault(int(i), f"exact_dup_of:{ids[g[0]]}")
    for i, j in near["fake"]:
        if int(i) not in reasons:
            reasons.setdefault(int(j), f"near_dup_of:{ids[i]}")
    for k, ref in (("fake-train", "cifar_train"), ("fake-test", "cifar_test")):
        for i in x_exact[k]:
            reasons.setdefault(int(i), f"exact_dup_of:{ref}[{nn[k][1][i]}]")
        for i in x_near[k]:
            reasons.setdefault(int(i), f"near_dup_of:{ref}[{nn[k][1][i]}]")
    for name, m in deg["fake"].items():
        for i in np.flatnonzero(m):
            reasons.setdefault(int(i), name)
    drop = sorted(reasons)
    drop_path(artifacts).write_text("".join(f"{ids[i]}\t{reasons[i]}\n" for i in drop))

    # CIFAR repeats crossing split boundaries (spec never changes CIFAR: report only)
    leaks = {}
    if split_dir is not None and Path(split_dir, "test_ab.json").exists():
        from s2r.data.splits import load_fold, load_test_half
        train_pairs = np.concatenate([near["train"], *[np.stack([g[:-1], g[1:]], 1) for g in groups["train"]]]) \
            if groups["train"] else near["train"]
        for lv in (5, 10, 25, 100):
            p = Path(split_dir, f"p{lv}.json")
            if not p.exists():
                continue
            n_folds = json.loads(p.read_text())["n_folds"]
            leaks[f"p{lv}"] = [split_leaks(train_pairs, *load_fold(split_dir, lv, k)) for k in range(n_folds)]
        tt = np.union1d(x_near["test-train"], x_exact["test-train"])
        leaks["test_with_train_twin"] = {hn: int(np.isin(load_test_half(split_dir, hn), tt).sum())
                                         for hn in ("test_a", "test_b")}

    summary = {
        "near_threshold": near_thr, "degenerate_rule": rule.__dict__,
        "sizes": {k: int(len(x)) for k, x in sets.items()},
        "exact_dup_groups": {k: len(v) for k, v in groups.items()},
        "exact_dup_images": {k: int(sum(len(g) for g in v)) for k, v in groups.items()},
        "exact_cross": {k: int(len(v)) for k, v in x_exact.items()},
        "label_conflicts": {k: len(v) for k, v in conflicts.items()},
        "near_dup_pairs": {k: int(len(v)) for k, v in near.items()},
        "near_cross": {k: int(len(v)) for k, v in x_near.items()},
        "degenerate": {k: {n: int(m.sum()) for n, m in v.items()} for k, v in deg.items()},
        "pixel_stats": {k: {"mean": round(float(s["mean"].mean()), 2), "std": round(float(s["std"].mean()), 2),
                            "colours_median": int(np.median(s["colours"]))} for k, s in stats.items()},
        "cifar_split_leaks": leaks,
        "fake_dropped": len(drop),
        "fake_drop_by_reason": _count_reasons(reasons),
        "fake_kept": int(len(xf) - len(drop)),
        "warnings": warnings, "errors": errors,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if out != Path(artifacts) / "quality":                # pipeline reads the summary from artifacts too
        (Path(artifacts) / "quality" / "summary.json").write_text(json.dumps(summary, indent=2))
    _figures(out, sets, groups, near, nn, x_near, deg_any)
    (out / "report.md").write_text(_report_md(summary))
    return summary


def _count_reasons(reasons: dict[int, str]) -> dict[str, int]:
    c: dict[str, int] = {}
    for r in reasons.values():
        key = r.split(":")[0] + (":" + r.split("[")[0].split(":")[1] if "cifar_" in r else "")
        c[key] = c.get(key, 0) + 1
    return c


def _figures(out, sets, groups, near, nn, x_near, deg_any, n: int = 12) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    if groups["fake"]:
        rows.append(("FAKE exact", [(sets["fake"][g[0]], sets["fake"][g[1]], "1.000") for g in groups["fake"][:n]]))
    for k in ("train", "test", "fake"):
        p = near[k][np.argsort(nn[k][0][near[k][:, 0]])][:n] if len(near[k]) else []
        rows.append((f"{k} near", [(sets[k][i], sets[k][j], f"{nn[k][0][i]:.3f}") for i, j in p]))
    for k in ("test-train", "fake-train", "fake-test"):
        a, b = k.split("-")
        s, j = nn[k]
        rows.append((f"{k} near", [(sets[a][i], sets[b][j[i]], f"{s[i]:.3f}") for i in x_near[k][:n]]))
    rows = [r for r in rows if r[1]]
    if rows:
        fig, ax = plt.subplots(2 * len(rows), n, figsize=(n * 0.9, 2 * len(rows) * 0.95), squeeze=False)
        for r, (title, pairs) in enumerate(rows):
            for c in range(n):
                for k in (0, 1):
                    ax[2 * r + k, c].axis("off")
                if c < len(pairs):
                    ax[2 * r, c].imshow(pairs[c][0]); ax[2 * r + 1, c].imshow(pairs[c][1])
                    ax[2 * r, c].set_title(pairs[c][2], fontsize=6)
            ax[2 * r, 0].set_title(f"{title}\n{pairs[0][2]}", fontsize=6, loc="left")
        fig.savefig(out / "duplicates.png", dpi=110, bbox_inches="tight")
        plt.close(fig)

    bad = [(k, i) for k in sets for i in np.flatnonzero(deg_any[k])][:n]
    if bad:
        fig, ax = plt.subplots(1, len(bad), figsize=(len(bad) * 0.9, 1.2), squeeze=False)
        for c, (k, i) in enumerate(bad):
            ax[0, c].imshow(sets[k][i]); ax[0, c].axis("off"); ax[0, c].set_title(f"{k}[{i}]", fontsize=6)
        fig.savefig(out / "degenerate.png", dpi=110, bbox_inches="tight")
        plt.close(fig)


def _report_md(s: dict) -> str:
    L = ["# Data quality report", "",
         f"Near-duplicate = Pearson r of 16x16 thumbnails ≥ **{s['near_threshold']}**. "
         "Semantic near-copies (FAKE vs CIFAR-10 test and train) are covered by the leakage audit.", "",
         "| | train | test | fake |", "|---|---|---|---|",
         f"| images | {s['sizes']['train']} | {s['sizes']['test']} | {s['sizes']['fake']} |"]
    for key, label in (("exact_dup_groups", "exact-duplicate groups"), ("exact_dup_images", "images in those groups"),
                       ("near_dup_pairs", "near-duplicate pairs")):
        L.append(f"| {label} | " + " | ".join(str(s[key][k]) for k in ("train", "test", "fake")) + " |")
    L.append("| label conflicts (same pixels, two labels) | "
             f"{s['label_conflicts']['train']} | {s['label_conflicts']['test']} | – |")
    for name in ("low_contrast", "few_colours", "too_dark", "too_bright"):
        L.append(f"| degenerate: {name} | " + " | ".join(str(s["degenerate"][k][name]) for k in ("train", "test", "fake")) + " |")
    for k in ("mean", "std"):
        L.append(f"| mean pixel {k} | " + " | ".join(str(s["pixel_stats"][x][k]) for x in ("train", "test", "fake")) + " |")
    L += ["", "**Across sets** (images of the first set with a twin in the second):", "",
          "| pair | exact | near |", "|---|---|---|"]
    for k in ("test-train", "fake-train", "fake-test"):
        L.append(f"| {k} | {s['exact_cross'][k]} | {s['near_cross'][k]} |")
    L += ["", f"**FAKE pool:** {s['fake_dropped']} dropped → **{s['fake_kept']} kept** (`artifacts/quality/fake_drop.txt`). "
          f"By reason: {s['fake_drop_by_reason']}", ""]
    if s["cifar_split_leaks"]:
        L += ["**CIFAR-10 repeats crossing split boundaries** (reported, not fixed: the benchmark stays as is):", ""]
        for k, v in s["cifar_split_leaks"].items():
            L.append(f"- {k}: {v}" + (" (train↔val pairs per fold)" if k.startswith("p") else " (test images with a train twin)"))
        L.append("")
    if s["warnings"]:
        L += ["**Warnings:**", *[f"- {w}" for w in s["warnings"]], ""]
    L += ["**Errors:** " + ("none" if not s["errors"] else ""), *[f"- {e}" for e in s["errors"]], "",
          "![duplicates](duplicates.png)", "", "![degenerate](degenerate.png)", ""]
    return "\n".join(L)
