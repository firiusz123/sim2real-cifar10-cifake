"""Leakage audit: FAKE vs CIFAR-10 test AND train (CV val folds) semantic near-copies via ResNet-50 embeddings.
Flagged FAKE images go to artifacts/audit/flagged.txt (load_pool drops them). Test vs train is reported only.
--reuse re-applies a new --threshold to the saved nearest neighbours without embedding again."""
from pathlib import Path

import torch
from _cli import parse

from s2r.audit.leakage import REFS, build_embedder, embed, load_nn, nearest, write_report
from s2r.data.cifake import load_pool
from s2r.data.cifar import load_cifar10
from s2r.data.splits import load_test_half
from s2r.data.store import split_dir


def extra(ap):
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--reuse", action="store_true", help="use artifacts/audit/nn.npz from the last run")


cfg, a = parse(__doc__, extra)
out = Path(cfg.paths.artifacts) / "audit"
x_fake, ids = load_pool(cfg.paths.artifacts, drop_flagged=False)
refs = {"test": load_cifar10(cfg.paths.cifar10, "test")[0], "train": load_cifar10(cfg.paths.cifar10, "train")[0]}

if a.reuse:
    nn, old_ids, tt = load_nn(out / "nn.npz")
    if list(old_ids) != list(ids):
        raise SystemExit("FAKE pool changed since nn.npz was written: run without --reuse")
else:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = build_embedder(dev)
    e_fake = embed(m, x_fake, dev)
    e_ref = {r: embed(m, refs[r], dev) for r in REFS}
    nn = {r: nearest(e_fake, e_ref[r]) for r in REFS}
    tt = nearest(e_ref["test"], e_ref["train"])

halves = None
if (split_dir(cfg) / "test_ab.json").exists():
    halves = {h: load_test_half(split_dir(cfg), h) for h in ("test_a", "test_b")}
s = write_report(out, nn, ids, x_fake, refs, a.threshold, tt=tt, test_halves=halves,
                 report_dir=Path(cfg.paths.docs) / "leakage_audit")
print(f"threshold {s['threshold']} | flagged {s['n_flagged']} of {s['n_fake']} FAKE | "
      + " | ".join(f"vs {r}: {s['per_ref'][r]['n_flagged']} (max {s['per_ref'][r]['sim_max']:.4f})" for r in REFS))
print(f"test vs train (report only): {s['test_vs_train']}")
print(f"Look at {cfg.paths.docs}/leakage_audit/top_pairs*.png + sim_hist.png; re-run with --reuse --threshold X to change the cut.")
