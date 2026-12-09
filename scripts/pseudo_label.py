"""Label the FAKE pool with one fold's V1 teacher; write pool npz + diagnostics into the teacher run dir."""
import argparse
import json

import torch

from s2r.pseudo.label import label_pool

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--teacher", required=True)
ap.add_argument("--tau", type=float, default=0.90)
a = ap.parse_args()
print(json.dumps(label_pool(a.teacher, "cuda" if torch.cuda.is_available() else "cpu", a.tau), indent=2))
