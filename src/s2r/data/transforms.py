"""Normalisation (train split stats only) and classical augmentation (train only)."""
from __future__ import annotations

import numpy as np
import torch
from torchvision.transforms import v2

N_CLASSES = 10


def norm_stats(x_train: np.ndarray, chunk: int = 4096) -> tuple[list[float], list[float]]:
    """Per-channel mean/std on [0,1] scale, from the training images of this run only.
    Chunked sums, so large pooled sets (real + FAKE) don't need a float64 copy of the whole array."""
    s, s2, n = np.zeros(3), np.zeros(3), 0
    for i in range(0, len(x_train), chunk):
        x = x_train[i:i + chunk].reshape(-1, 3).astype(np.float64) / 255.0
        s += x.sum(0); s2 += (x * x).sum(0); n += len(x)
    mean = s / n
    return mean.tolist(), np.sqrt(np.maximum(s2 / n - mean ** 2, 0.0)).tolist()


def eval_transform(mean, std) -> v2.Compose:
    return v2.Compose([v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)])


def train_transform(mean, std, augment: bool, ra_n: int = 2, ra_m: int = 9) -> v2.Compose:
    if not augment:
        return eval_transform(mean, std)
    return v2.Compose([
        v2.RandomCrop(32, padding=4, padding_mode="reflect"),
        v2.RandomHorizontalFlip(),
        v2.RandAugment(num_ops=ra_n, magnitude=ra_m),   # on uint8, before scaling
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean, std),
    ])


class BatchMix:
    """MixUp or CutMix on a whole batch with probability p. Returns soft targets [B, C] always."""

    def __init__(self, p: float, mixup_alpha: float, cutmix_alpha: float, enabled: bool):
        self.p = p if enabled else 0.0
        self.mix = v2.RandomChoice([
            v2.MixUp(alpha=mixup_alpha, num_classes=N_CLASSES),
            v2.CutMix(alpha=cutmix_alpha, num_classes=N_CLASSES),
        ])

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.p > 0 and torch.rand(()) < self.p:
            return self.mix(x, y)
        return x, torch.nn.functional.one_hot(y, N_CLASSES).float()
