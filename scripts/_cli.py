"""Shared CLI bits: `--config file.yaml key=value ...`."""
from __future__ import annotations

import argparse

from s2r.config import RunConfig, load_config


def parse(desc: str, extra=None) -> tuple[RunConfig, argparse.Namespace]:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default="configs/base.yaml")
    if extra:
        extra(ap)
    ap.add_argument("overrides", nargs="*", help="key=value (dotted keys ok, e.g. paths.cifar10=/data/c10)")
    a = ap.parse_args()
    return load_config(a.config, a.overrides), a
