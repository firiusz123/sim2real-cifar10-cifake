"""Cache the deterministic corruption suite for the full CIFAR-10 test set."""
from _cli import parse

from s2r.data.cifar import load_cifar10
from s2r.data.corruptions import build_test_cache

cfg, _ = parse(__doc__)
x_test, _ = load_cifar10(cfg.paths.cifar10, "test")
for p in build_test_cache(x_test, cfg.paths.artifacts):
    print("wrote", p)
