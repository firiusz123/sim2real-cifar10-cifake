"""Leakage audit: FAKE vs CIFAR-10 test near-duplicates via ResNet-50 embeddings."""
from pathlib import Path

import numpy as np
import torch
from _cli import parse

from s2r.audit.leakage import build_embedder, embed, nearest, write_report
from s2r.data.cifake import load_pool
from s2r.data.cifar import load_cifar10

cfg, a = parse(__doc__, lambda ap: ap.add_argument("--threshold", type=float, default=0.95))
dev = "cuda" if torch.cuda.is_available() else "cpu"
x_fake, ids = load_pool(cfg.paths.artifacts, drop_flagged=False)
x_test, _ = load_cifar10(cfg.paths.cifar10, "test")
m = build_embedder(dev)
sims, nn_idx = nearest(embed(m, x_fake, dev), embed(m, x_test, dev))
s = write_report(Path(cfg.paths.artifacts) / "audit", sims, nn_idx, ids, x_fake, x_test, a.threshold)
print({k: v for k, v in s.items() if k != "top"})
print("Look at artifacts/audit/top_pairs.png + sim_hist.png; re-run with --threshold if needed.")
