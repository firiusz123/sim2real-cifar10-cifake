"""Run config: one YAML file per run, plus `key=value` overrides from the CLI."""
from __future__ import annotations

import dataclasses
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

LEVELS = (0, 20, 40, 60, 80, 100)  # % of CIFAR-10 train per class (real subset size)
VARIANTS = ("V1", "S", "UB")       # V1 = real only + aug, S = real + pseudo-labelled FAKE, UB = teacher
TAUS = (0.0, 0.70, 0.90)           # S: confidence filter levels (0 = all FAKE images)
LEGACY_KEYS = ("synth_ratio",)     # in configs of runs made before rev. 4; read, then dropped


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
    level: int = 100                          # one of LEVELS
    fold: int = 0                             # 0..n_folds-1; also the run seed
    n_folds: int = 3
    split_seed: int = 1234                    # fixes subsets, folds, test halves. Never changes.

    # synthetic data (variant S)
    teacher_run: str = ""                     # run dir of the best-fold UB teacher of this backbone
    synth: bool = False                       # add the pseudo-labelled FAKE set, pooled with the real subset
    tau: float = 0.0                          # confidence filter (0 = keep all)
    class_cap: bool = True                    # per-class cap after the filter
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
    steps: dict[int, int] = field(default_factory=lambda: {lv: 20000 for lv in LEVELS})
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
        if self.synth:
            return f"{self.backbone}_p{self.level}_S_t{round(self.tau * 100):02d}_f{self.fold}"
        return f"{self.backbone}_p{self.level}_{self.variant}_f{self.fold}"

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
    if cls is RunConfig and "synth_ratio" in d:        # pre-rev.-4 run config
        d = dict(d)
        d.setdefault("synth", d["synth_ratio"] > 0)
    for k, v in d.items():
        if cls is RunConfig and k in LEGACY_KEYS:
            continue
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
    assert cfg.synth == (cfg.variant == "S"), "variant S <=> synth: true"
    assert 0.0 <= cfg.tau < 1.0, cfg.tau
    if cfg.synth:
        assert cfg.teacher_run, "synthetic runs need teacher_run"
    if cfg.level == 0:
        assert cfg.synth, "level 0 has no real images: only variant S"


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
