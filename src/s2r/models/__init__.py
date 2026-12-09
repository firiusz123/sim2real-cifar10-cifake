from __future__ import annotations

import torch

from s2r.models.cnn import SmallCNN
from s2r.models.resnet import resnet18_cifar


def build_model(backbone: str, num_classes: int = 10, pretrained: bool = True) -> torch.nn.Module:
    if backbone == "cnn":
        return SmallCNN(num_classes)
    if backbone == "resnet18":
        return resnet18_cifar(num_classes, pretrained=pretrained)
    raise ValueError(backbone)
