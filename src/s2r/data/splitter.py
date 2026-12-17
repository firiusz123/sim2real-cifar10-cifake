"""Torch data splitter for the plan's data spec (plans/revised_plan.md, Section 2).

    real subsets   stratified 0, 20, 40, 60, 80, 100 % of CIFAR-10 train (0 to 5,000/class),
                   nested, one fixed subset per level (index files, `split_seed` only)
    CV folds       n_folds stratified folds per subset; nested: each image keeps its 100 % fold.
                   A run trains on the fold-k train part of its level and validates on fold-k of the 100 %
                   split, so its val is never in the fold-k UB teacher's train
    test halves    CIFAR-10 test split once into Test-A / Test-B: disjoint, stratified, 500/class each
    synthetic      CIFAKE FAKE only (never REAL), minus the leakage-audit and quality drop lists

The index files written by `s2r.data.splits` stay the single source of truth; this class builds them,
checks every rule above on what is on disk (`verify`), and serves torch `Dataset`s cut from them.

    sp = DataSplitter.from_config(cfg)
    sp.build()                                  # once; writes artifacts/splits/*.json, then verifies
    ds = sp.datasets(level=40, fold=0, train_tf=tf_train, eval_tf=tf_eval)
    DataLoader(ds.train, ...); ds.val; ds.test_a; ds.test_b
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from s2r.config import LEVELS, RunConfig
from s2r.data.cifar import load_cifar10
from s2r.data.mixed import ArrayDataset
from s2r.data.splits import (N_CLASSES, load_fold, load_test_half, load_train_val, make_all, nested_splits,
                             split_test_halves)
from s2r.data.store import real_train, split_dir, test_set

TRAIN_PER_CLASS = 5000
TEST_PER_CLASS = 1000
Transform = Callable[[torch.Tensor], torch.Tensor]


class SplitError(AssertionError):
    """An index file breaks the data spec."""


@dataclass
class SplitDatasets:
    train: Subset           # real train part of the fold at this level (JPEG-matched pool; empty at 0 %)
    val: Subset             # real val fold of the 100 % split (JPEG-matched pool)
    test_a: Subset          # raw CIFAR-10 test, half A (V1, UB)
    test_b: Subset          # raw CIFAR-10 test, half B (V1, UB, S)

    def sizes(self) -> dict[str, int]:
        return {k: len(getattr(self, k)) for k in ("train", "val", "test_a", "test_b")}


def _identity(t: torch.Tensor) -> torch.Tensor:
    return t


class DataSplitter:
    def __init__(self, split_dir: str | Path, y_train: np.ndarray, y_test: np.ndarray,
                 n_folds: int = 5, seed: int = 1234, levels=LEVELS):
        self.dir = Path(split_dir)
        self.y_train = np.asarray(y_train, dtype=np.int64)
        self.y_test = np.asarray(y_test, dtype=np.int64)
        self.n_folds, self.seed, self.levels = n_folds, seed, tuple(levels)
        self._cfg: RunConfig | None = None

    @classmethod
    def from_config(cls, cfg: RunConfig) -> "DataSplitter":
        _, y_tr = load_cifar10(cfg.paths.cifar10, "train")
        _, y_te = load_cifar10(cfg.paths.cifar10, "test")
        sp = cls(split_dir(cfg), y_tr, y_te, cfg.n_folds, cfg.split_seed)
        sp._cfg = cfg
        return sp

    # ---------- index files ----------
    def build(self, overwrite: bool = False) -> dict:
        """Write the index files (refuses to change existing ones unless overwrite), then verify them."""
        if not overwrite and (self.dir / "test_ab.json").exists():
            return self.verify()
        make_all(self.y_train, self.y_test, self.dir, self.levels, self.n_folds, self.seed)
        return self.verify()

    def fold_indices(self, level: int, fold: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(train_idx, val_idx) into the 50k CIFAR-10 train set, as int64 tensors (val = 100 % fold)."""
        tr, va = load_train_val(self.dir, level, fold, top=max(self.levels))
        return torch.as_tensor(tr, dtype=torch.long), torch.as_tensor(va, dtype=torch.long)

    def test_indices(self, half: str) -> torch.Tensor:
        return torch.as_tensor(load_test_half(self.dir, half), dtype=torch.long)

    # ---------- spec checks ----------
    def verify(self) -> dict:
        """Check every spec rule on the files on disk. Raises SplitError listing all failures."""
        errs: list[str] = []
        y, yt = self.y_train, self.y_test
        # full CIFAR-10: 5000 / 1000 per class; smaller look-alike data (smoke --dummy) only has to be balanced
        ctr, cte = np.bincount(y, minlength=N_CLASSES), np.bincount(yt, minlength=N_CLASSES)
        n_tr, n_te = int(ctr[0]), int(cte[0])
        for name, c, full in (("train", ctr, TRAIN_PER_CLASS), ("test", cte, TEST_PER_CLASS)):
            if len(set(c.tolist())) != 1:
                errs.append(f"{name} labels are not class-balanced: {c.tolist()}")
            elif c.sum() == full * N_CLASSES and c[0] != full:
                errs.append(f"{name}: expected {full}/class, got {c.tolist()}")

        expected = make_all_in_memory(y, yt, self.levels, self.n_folds, self.seed)
        report: dict = {"levels": {}}
        prev: set[int] | None = None
        top_fold: dict[int, int] | None = None              # image -> fold in the 100% split (teacher folds)
        p_top = self.dir / f"p{max(self.levels)}.json"
        if p_top.exists():
            d_top = json.loads(p_top.read_text())
            top_fold = dict(zip(d_top["indices"], d_top["fold"]))
        for lv in self.levels:
            p = self.dir / f"p{lv}.json"
            if not p.exists():
                errs.append(f"{p} missing: run scripts/make_splits.py")
                continue
            d = json.loads(p.read_text())
            idx, fold = np.asarray(d["indices"], dtype=np.int64), np.asarray(d["fold"], dtype=np.int64)
            tag = f"p{lv}"
            if d.get("split_seed") != self.seed or d.get("n_folds") != self.n_folds:
                errs.append(f"{tag}: split_seed/n_folds {d.get('split_seed')}/{d.get('n_folds')} "
                            f"!= config {self.seed}/{self.n_folds}")
            if len(idx) != len(fold):
                errs.append(f"{tag}: {len(idx)} indices but {len(fold)} fold ids")
                continue
            if len(np.unique(idx)) != len(idx):
                errs.append(f"{tag}: repeated indices")
            if idx.min(initial=0) < 0 or idx.max(initial=0) >= len(y):
                errs.append(f"{tag}: index out of range [0, {len(y)})")
                continue
            per_class = round(n_tr * lv / 100)        # 0 / 1000 / ... / 5000 on CIFAR-10
            counts = np.bincount(y[idx], minlength=N_CLASSES).tolist()
            if counts != [per_class] * N_CLASSES:
                errs.append(f"{tag}: per-class counts {counts}, spec says {per_class}/class")
            s = set(idx.tolist())
            if prev is not None and not prev <= s:
                errs.append(f"{tag}: smaller subset is not nested inside it")
            prev = s
            if top_fold is not None and any(top_fold.get(i) != f for i, f in zip(idx.tolist(), fold.tolist())):
                errs.append(f"{tag}: folds not nested in p{max(self.levels)} folds "
                            "(student val would be in the UB teacher's training data)")
            if len(idx) and sorted(set(fold.tolist())) != list(range(self.n_folds)):
                errs.append(f"{tag}: fold ids {sorted(set(fold.tolist()))}, expected 0..{self.n_folds - 1}")
            fc = np.stack([np.bincount(y[idx[fold == k]], minlength=N_CLASSES) for k in range(self.n_folds)])
            if (fc.max(0) - fc.min(0)).max() > 1:
                errs.append(f"{tag}: folds not stratified (per-class counts differ by >1 across folds)")
            for k in range(self.n_folds):
                tr, va = load_fold(self.dir, lv, k)
                if np.intersect1d(tr, va).size:
                    errs.append(f"{tag} fold {k}: train and val overlap")
                if len(tr) + len(va) != len(idx):
                    errs.append(f"{tag} fold {k}: train+val != subset")
            exp = expected[f"p{lv}"]
            if not (np.array_equal(idx, exp["indices"]) and np.array_equal(fold, exp["fold"])):
                errs.append(f"{tag}: file differs from what split_seed={self.seed} gives (edited by hand?)")
            report["levels"][tag] = {"n": len(idx), "per_class": per_class,
                                     "val_per_fold": [int((fold == k).sum()) for k in range(self.n_folds)]}

        p = self.dir / "test_ab.json"
        if not p.exists():
            errs.append(f"{p} missing: run scripts/make_splits.py")
        else:
            d = json.loads(p.read_text())
            a, b = np.asarray(d["test_a"]), np.asarray(d["test_b"])
            if np.intersect1d(a, b).size:
                errs.append("test_a and test_b overlap")
            if sorted(np.concatenate([a, b]).tolist()) != list(range(len(yt))):
                errs.append("test_a + test_b do not cover the test set exactly once")
            for name, h in (("test_a", a), ("test_b", b)):
                c = np.bincount(yt[h], minlength=N_CLASSES).tolist()
                if c != [n_te // 2] * N_CLASSES:                # 500/class on CIFAR-10
                    errs.append(f"{name}: per-class counts {c}, spec says {n_te // 2}/class")
            if not (np.array_equal(a, expected["test_a"]) and np.array_equal(b, expected["test_b"])):
                errs.append(f"test halves differ from what split_seed={self.seed} gives (edited by hand?)")
            report["test"] = {"test_a": len(a), "test_b": len(b)}

        if errs:
            raise SplitError("data split breaks the spec:\n  - " + "\n  - ".join(errs))
        report["ok"] = True
        return report

    # ---------- torch datasets ----------
    def datasets(self, level: int, fold: int, train_tf: Transform | None = None, eval_tf: Transform | None = None,
                 x_train: np.ndarray | None = None, x_test: np.ndarray | None = None) -> SplitDatasets:
        """Torch Subsets for one (level, fold). Images default to the JPEG-matched train pool and the raw test set
        (needs `from_config`); pass arrays to use others. Transforms get a uint8 CHW tensor."""
        if x_train is None or x_test is None:
            if self._cfg is None:
                raise ValueError("pass x_train and x_test, or build the splitter with from_config(cfg)")
            x_train = real_train(self._cfg)[0] if x_train is None else x_train
            x_test = test_set(self._cfg)[0] if x_test is None else x_test
        if len(x_train) != len(self.y_train) or len(x_test) != len(self.y_test):
            raise ValueError("image arrays do not match the label arrays the splits were built on")
        train_tf, eval_tf = train_tf or _identity, eval_tf or _identity
        tr, va = self.fold_indices(level, fold)
        base_tr = ArrayDataset(x_train, self.y_train, train_tf)
        base_ev = ArrayDataset(x_train, self.y_train, eval_tf)       # same array, eval transform
        base_te = ArrayDataset(x_test, self.y_test, eval_tf)
        return SplitDatasets(train=Subset(base_tr, tr.tolist()), val=Subset(base_ev, va.tolist()),
                             test_a=Subset(base_te, self.test_indices("test_a").tolist()),
                             test_b=Subset(base_te, self.test_indices("test_b").tolist()))

    def fake_pool(self, transform: Transform | None = None) -> Dataset:
        """Cleaned CIFAKE FAKE pool (audit + quality drop lists applied), label -1 (unlabelled)."""
        from s2r.data.cifake import load_pool
        if self._cfg is None:
            raise ValueError("build the splitter with from_config(cfg)")
        x, _ = load_pool(self._cfg.paths.artifacts, drop_flagged=True)
        return ArrayDataset(x, np.full(len(x), -1), transform or _identity)


def make_all_in_memory(y_train, y_test, levels, n_folds: int, seed: int) -> dict:
    """What make_all would write, without touching disk (for the hand-edit check)."""
    out = {f"p{lv}": {"indices": idx, "fold": fold}
           for lv, (idx, fold) in nested_splits(y_train, levels, n_folds, seed).items()}
    out["test_a"], out["test_b"] = split_test_halves(y_test, seed)
    return out
