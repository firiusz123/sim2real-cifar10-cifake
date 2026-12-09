"""Estimate CIFAKE FAKE JPEG quality + chroma subsampling from quantisation tables."""
import json
from pathlib import Path

import numpy as np
from _cli import parse

from s2r.data.cifake import list_fake
from s2r.data.jpeg import summarize

cfg, a = parse(__doc__, lambda ap: ap.add_argument("--n", type=int, default=2000))
files = list_fake(cfg.paths.cifake)
rng = np.random.default_rng(0)
sample = [files[i] for i in rng.choice(len(files), size=min(a.n, len(files)), replace=False)]
s = summarize(sample)
out = Path(cfg.paths.artifacts) / "jpeg_quality.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(s, indent=2))
print(json.dumps(s, indent=2))
if s["share_at_mode"] < 0.95 or s["exact_ijg_share"] < 0.95:
    print("WARNING: quality not uniform or not IJG-scaled; check quality_counts before trusting the mode")
