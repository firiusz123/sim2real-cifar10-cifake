"""One evaluation harness for every checkpoint: same preprocessing, same metrics, same corruptions."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score

from s2r.config import RunConfig, from_dict, git_state
from s2r.data import corruptions as C
from s2r.data.splits import load_test_half, load_train_val
from s2r.data.store import real_train, split_dir, test_set
from s2r.models import build_model

CSV_FIELDS = ["run", "backbone", "level", "fold", "variant", "tau", "split", "condition",
              "acc", "macro_f1", "macro_auc", "ece", "delta_acc", "n_real_seen", "n_synth_seen", "git"]


# ---------- metrics ----------
def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(np.float64)
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def metrics(probs: np.ndarray, y: np.ndarray) -> dict:
    assert probs.ndim == 2 and probs.shape[0] == len(y)
    assert np.isfinite(probs).all(), "non-finite probabilities"
    pred = probs.argmax(1)
    p = probs / probs.sum(1, keepdims=True)  # sklearn wants rows summing to 1 exactly
    return {
        "acc": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "macro_auc": float(roc_auc_score(y, p, multi_class="ovr", average="macro", labels=list(range(probs.shape[1])))),
        "ece": ece(probs, y),
    }


# ---------- inference ----------
@torch.no_grad()
def predict(model: torch.nn.Module, x: np.ndarray, mean, std, device: str, batch: int = 1000, amp: bool = True) -> np.ndarray:
    """x uint8 [N,32,32,3] -> softmax probs float32 [N,C]. Same preprocessing as eval_transform."""
    model.eval()
    m = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=device).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(x), batch):
        t = torch.from_numpy(x[i:i + batch]).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp and device.startswith("cuda")):
            logits = model((t - m) / s)
        out.append(torch.softmax(logits.float(), 1).cpu())
    return torch.cat(out).numpy()


def load_checkpoint(run_dir: Path, device: str, which: str = "best") -> tuple[torch.nn.Module, dict]:
    ck = torch.load(Path(run_dir) / f"{which}.pt", map_location=device, weights_only=False)
    model = build_model(ck["cfg"]["backbone"], pretrained=False)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


# ---------- split data ----------
def split_arrays(cfg: RunConfig, split: str, cond: str) -> tuple[np.ndarray, np.ndarray]:
    """val = fold k of the 100 % split (JPEG-matched pool, corrupted on the fly); test_a / test_b = raw test halves."""
    if split == "val":
        x_all, y_all = real_train(cfg)
        _, va = load_train_val(split_dir(cfg), cfg.level, cfg.fold)
        return C.corrupt(x_all[va], va, cond), y_all[va]
    if split in ("test_a", "test_b"):
        x_t, y_t = test_set(cfg)
        idx = load_test_half(split_dir(cfg), split)
        return C.load_test(cfg.paths.artifacts, x_t, cond)[idx], y_t[idx]
    raise ValueError(split)


def evaluate_run(run_dir: Path, split: str, conds: list[str] | None = None, device: str = "cuda",
                 results_csv: Path | None = None) -> list[dict]:
    run_dir = Path(run_dir)
    model, ck = load_checkpoint(run_dir, device)
    cfg = from_dict(ck["cfg"])
    summary = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
    conds = conds or C.conditions()
    assert conds[0] == "clean", "clean must come first (delta needs it)"
    rows, clean_acc = [], None
    for cond in conds:
        x, y = split_arrays(cfg, split, cond)
        probs = predict(model, x, ck["mean"], ck["std"], device, amp=cfg.amp)
        np.savez_compressed(run_dir / f"probs_{split}_{cond}.npz", probs=probs.astype(np.float32), y=y)
        m = metrics(probs, y)
        clean_acc = m["acc"] if cond == "clean" else clean_acc
        rows.append({
            "run": cfg.name(), "backbone": cfg.backbone, "level": cfg.level, "fold": cfg.fold,
            "variant": cfg.variant, "tau": cfg.tau if cfg.synth else "", "split": split, "condition": cond,
            **{k: round(v, 6) for k, v in m.items()}, "delta_acc": round(clean_acc - m["acc"], 6),
            "n_real_seen": summary.get("seen_real", ""), "n_synth_seen": summary.get("seen_synth", ""),
            "git": git_state(),
        })
    if results_csv:
        append_rows(results_csv, rows)
    return rows


def append_rows(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    if not new:                                     # older column set (e.g. synth_ratio): rewrite in the new one
        with open(path, newline="") as f:
            r = csv.DictReader(f)
            if r.fieldnames != CSV_FIELDS:
                old = [{k: row.get(k, "") for k in CSV_FIELDS} for row in r]
                with open(path, "w", newline="") as g:
                    w = csv.DictWriter(g, fieldnames=CSV_FIELDS)
                    w.writeheader(); w.writerows(old)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)
