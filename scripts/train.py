"""Train one run. Example: python scripts/train.py --config configs/s.yaml backbone=cnn level=40 fold=1 tau=0.7 teacher_run=runs/cnn_p100_UB_f1"""
from _cli import parse

from s2r.train import train

cfg, _ = parse(__doc__)
print("run dir:", train(cfg))
