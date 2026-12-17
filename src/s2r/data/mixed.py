"""Datasets and the fixed-step batch stream: real only, or real + synthetic pooled into one dataset."""
from __future__ import annotations

from typing import Iterator

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, RandomSampler

from s2r.seed import worker_init_fn


class ArrayDataset(Dataset):
    """uint8 NHWC array + int labels -> (CHW tensor after transform, label[, is_synth])."""

    def __init__(self, x: np.ndarray, y: np.ndarray, transform, synth_flag: bool | None = None):
        assert x.ndim == 4 and x.shape[1:] == (32, 32, 3) and x.dtype == np.uint8, (x.shape, x.dtype)
        assert len(x) == len(y)
        self.x, self.y, self.t = x, np.asarray(y, dtype=np.int64), transform
        self.flag = synth_flag                      # None: plain (x, y) items; bool: (x, y, is_synth)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i):
        img = torch.from_numpy(self.x[i]).permute(2, 0, 1).contiguous()
        if self.flag is None:
            return self.t(img), int(self.y[i])
        return self.t(img), int(self.y[i]), self.flag


def _infinite(ds: Dataset, batch: int, gen: torch.Generator, workers: int) -> Iterator:
    sampler = RandomSampler(ds, replacement=False, generator=gen)
    dl = DataLoader(ds, batch_size=batch, sampler=sampler, num_workers=workers, drop_last=True,
                    worker_init_fn=worker_init_fn, generator=gen, persistent_workers=workers > 0,
                    pin_memory=torch.cuda.is_available())
    while True:
        yield from dl


def split_batch(batch_size: int, ratio: int) -> tuple[int, int]:
    """ratio = synthetic per real. 0 -> all real."""
    if ratio == 0:
        return batch_size, 0
    n_real = max(1, round(batch_size / (1 + ratio)))
    return n_real, batch_size - n_real


class PooledStream:
    """Real subset + synthetic set as ONE dataset, sampled uniformly without replacement per pass.
    The synthetic share of a batch follows the set sizes; works with an empty real set (0 % real).
    Yields (x, y, is_synth) forever and counts real / synthetic images seen."""

    def __init__(self, real: Dataset | None, synth: Dataset, batch_size: int, gen: torch.Generator, workers: int):
        parts = [d for d in (real, synth) if d is not None and len(d)]
        pool = ConcatDataset(parts)
        if len(pool) < batch_size:
            raise ValueError(f"pooled set has {len(pool)} images < batch {batch_size}")
        self.n_real_set = len(real) if real is not None else 0
        self.n_synth_set = len(synth)
        self.it = _infinite(pool, batch_size, gen, workers)
        self.seen_real = 0
        self.seen_synth = 0

    def __iter__(self):
        return self

    def __next__(self):
        x, y, flag = next(self.it)
        flag = flag.bool()
        n_s = int(flag.sum())
        self.seen_synth += n_s
        self.seen_real += len(y) - n_s
        return x, y, flag


class BatchStream:
    """Real only (or real:synthetic at a fixed ratio). Yields (x, y, is_synth) forever. Counts images seen."""

    def __init__(self, real: Dataset, synth: Dataset | None, batch_size: int, ratio: int,
                 gen: torch.Generator, workers: int):
        self.n_real, self.n_synth = split_batch(batch_size, ratio if synth is not None else 0)
        for name, ds, n in (("real", real, self.n_real), ("synth", synth, self.n_synth)):
            if n and len(ds) < n:
                raise ValueError(f"{name} set has {len(ds)} images < per-batch {n}")
        w_r = workers if self.n_synth == 0 else max(1, workers // 2)
        self.real_it = _infinite(real, self.n_real, gen, w_r)
        self.synth_it = _infinite(synth, self.n_synth, gen, max(1, workers - w_r)) if self.n_synth else None
        self.seen_real = 0
        self.seen_synth = 0

    def __iter__(self):
        return self

    def __next__(self):
        xr, yr = next(self.real_it)
        self.seen_real += len(yr)
        if self.synth_it is None:
            return xr, yr, torch.zeros(len(yr), dtype=torch.bool)
        xs, ys = next(self.synth_it)
        self.seen_synth += len(ys)
        flag = torch.cat([torch.zeros(len(yr), dtype=torch.bool), torch.ones(len(ys), dtype=torch.bool)])
        return torch.cat([xr, xs]), torch.cat([yr, ys]), flag
