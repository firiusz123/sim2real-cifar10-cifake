"""ImageNet ResNet-18 adapted to 32x32: 3x3 stride-1 stem, no max-pool, full fine-tuning."""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def resnet18_cifar(num_classes: int = 10, pretrained: bool = True) -> nn.Module:
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    old = m.conv1.weight.data                                # [64, 3, 7, 7]
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    if pretrained:
        with torch.no_grad():
            m.conv1.weight.copy_(old[:, :, 2:5, 2:5])        # centre 3x3 of the pretrained 7x7 kernel
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m
