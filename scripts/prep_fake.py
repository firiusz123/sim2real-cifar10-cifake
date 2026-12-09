"""Cache the CIFAKE FAKE pool (train+test FAKE, ~60k) as one uint8 array. Never touches REAL."""
import numpy as np
from _cli import parse

from s2r.data.cifake import build_cache

cfg, _ = parse(__doc__)
p = build_cache(cfg.paths.cifake, cfg.paths.artifacts)
d = np.load(p)
print(f"wrote {p} | {d['x'].shape} {d['x'].dtype}")
