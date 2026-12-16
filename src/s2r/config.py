"""Run config: one YAML file per run, plus `key=value` overrides from the CLI."""
from __future__ import annotations

import dataclasses
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

LEVELS = (5, 10, 25, 100)  # % of CIFAR-10 train per class
VARIANTS = ("V0", "V1", "V2", "V3", "V4", "UB")


@dataclass
class Paths:
    cifar10: str = "dataset"                  # holds cifar-10-batches-py/
    cifake: str = "dataset/cifake"            # holds {train,test}/{REAL,FAKE}/
    artifacts: str = "artifacts"
    runs: str = "runs"
    docs: str = "docs"                        # human-readable reports (committed); pipeline files stay in artifacts


@dataclass
class RunConfig:
    paths: Paths = field(default_factory=Paths)
    run_name: str = ""                        # auto-built if empty
    backbone: str = "cnn"                     # cnn | resnet18
    variant: str = "V1"
    level: int = 5                            # 5 | 10 | 25 | 100
    fold: int = 0                             # 0..n_folds-1; also the run seed
    n_folds: int = 3
    split_seed: int = 1234                    # fixes subsets, folds, test halves. Never changes.

    # synthetic data (V2+)
    teacher_run: str = ""                     # run dir of the fold's UB teacher
    synth_ratio: int = 0                      # synthetic images per real image in a batch (0 = real only)
    tau: float = 0.90                         # V3+: confidence filter
    class_cap: bool = True                    # V3+: per-class cap
    loss: str = "ce"                          # ce | sce
    sce_alpha: float = 0.1
    sce_beta: float = 1.0

    # augmentation
    augment: bool = True                      # False for V0
    randaugment_n: int = 2
    randaugment_m: int = 9
    mix_prob: float = 0.5                     # chance a batch gets MixUp or CutMix
    mixup_alpha: float = 0.2
    cutmix_alpha: float = 1.0

    # optimisation (same for all variants at a given backbone x level)
    steps: dict[int, int] = field(default_factory=lambda: {5: 4000, 10: 6000, 25: 10000, 100: 20000})
    batch_size: int = 128
    lr: dict[str, float] = field(default_factory=lambda: {"cnn": 0.05, "resnet18": 0.02})
    momentum: float = 0.9
    weight_decay: float = 5e-4
    warmup_steps: int = 200
    eval_every: int = 250
    num_workers: int = 4
    amp: bool = True
    device: str = "cuda"

    @property
    def total_steps(self) -> int:
        return int(self.steps[self.level])

    @property
    def base_lr(self) -> float:
        return float(self.lr[self.backbone])

    @property
    def seed(self) -> int:
        return self.fold

    def name(self) -> str:
        if self.run_name:
            return self.run_name
        tag = f"{self.backbone}_p{self.level}_{self.variant}_f{self.fold}"
        if self.synth_ratio > 1:
            tag += f"_r{self.synth_ratio}"
        return tag

    def run_dir(self) -> Path:
        return Path(self.paths.runs) / self.name()


def _set_dotted(d: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = value


def _from_dict(cls, d: dict):
    kwargs = {}
    fields = {f.name: f for f in dataclasses.fields(cls)}
    for k, v in d.items():
        if k not in fields:
            raise KeyError(f"unknown config key '{k}' for {cls.__name__}")
        if k == "paths":
            v = _from_dict(Paths, v)
        elif k == "steps":
            v = {int(a): int(b) for a, b in v.items()}
        kwargs[k] = v
    return cls(**kwargs)


def from_dict(d: dict) -> RunConfig:
    return _from_dict(RunConfig, d)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> RunConfig:
    d: dict = {}
    if path:
        d = yaml.safe_load(Path(path).read_text()) or {}
        base = d.pop("base", None)
        if base:
            parent = yaml.safe_load((Path(path).parent / base).read_text()) or {}
            parent.update(d)
            d = parent
    for o in overrides or []:
        if "=" not in o:
            raise ValueError(f"override must be key=value, got '{o}'")
        k, v = o.split("=", 1)
        _set_dotted(d, k, yaml.safe_load(v))
    cfg = _from_dict(RunConfig, d)
    validate(cfg)
    return cfg


def validate(cfg: RunConfig) -> None:
    assert cfg.backbone in ("cnn", "resnet18"), cfg.backbone
    assert cfg.variant in VARIANTS, cfg.variant
    assert cfg.level in LEVELS, cfg.level
    assert 0 <= cfg.fold < cfg.n_folds, cfg.fold
    assert cfg.loss in ("ce", "sce"), cfg.loss
    assert cfg.level in cfg.steps, f"no step budget for level {cfg.level}"
    if cfg.synth_ratio > 0:
        assert cfg.teacher_run, "synthetic runs need teacher_run"


def to_dict(cfg: RunConfig) -> dict:
    return dataclasses.asdict(cfg)


def dump_config(cfg: RunConfig, path: Path) -> None:
    path.write_text(yaml.safe_dump(to_dict(cfg), sort_keys=False))


def git_state() -> str:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD"], stderr=subprocess.DEVNULL) != 0
        return f"{commit}{' (dirty)' if dirty else ''}"
    except Exception:
        return "unknown"
