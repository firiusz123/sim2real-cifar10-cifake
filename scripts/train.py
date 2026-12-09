"""Train one run. Example: python scripts/train.py --config configs/v1.yaml backbone=cnn level=5 fold=0"""
from _cli import parse

from s2r.train import train

cfg, _ = parse(__doc__)
print("run dir:", train(cfg))
