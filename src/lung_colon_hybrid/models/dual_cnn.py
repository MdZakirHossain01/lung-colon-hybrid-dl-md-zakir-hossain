"""Two parallel convolutional branches (3x3 and 5x5), merged, pooled and classified."""

from __future__ import annotations

import torch
from torch import nn


def make_branch(channels, kernel: int, batch_norm: bool) -> nn.Sequential:
    layers, previous = [], 3
    for width in channels:
        layers.append(nn.Conv2d(previous, width, kernel, padding=kernel // 2))
        if batch_norm:
            layers.append(nn.BatchNorm2d(width))
        layers += [nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        previous = width
    return nn.Sequential(*layers)


class DualCNN(nn.Module):
    """``branches`` selects "both" (the proposed model), "a" or "b" (ablations)."""

    def __init__(
        self,
        num_classes=5,
        channels_a=(32, 64, 128),
        channels_b=(32, 64, 128),
        dense_dim=256,
        dropout=0.5,
        batch_norm=False,
        branches="both",
    ):
        super().__init__()
        if num_classes != 5:
            raise ValueError(f"this is a five-class task; got num_classes={num_classes}")
        if len(channels_a) != 3 or len(channels_b) != 3:
            raise ValueError("each branch needs exactly three convolution blocks")
        if branches not in ("both", "a", "b"):
            raise ValueError(f"unknown branches value: {branches}")
        self.branch_a = make_branch(channels_a, 3, batch_norm) if branches != "b" else None
        self.branch_b = make_branch(channels_b, 5, batch_norm) if branches != "a" else None
        merged = (channels_a[-1] if self.branch_a else 0) + (channels_b[-1] if self.branch_b else 0)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dense = nn.Sequential(
            nn.Linear(merged, dense_dim), nn.ReLU(inplace=True), nn.Dropout(dropout)
        )
        self.classifier = nn.Linear(dense_dim, num_classes)

    def feature_maps(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        maps = {}
        if self.branch_a:
            maps["3x3"] = self.branch_a(x)
        if self.branch_b:
            maps["5x5"] = self.branch_b(x)
        return maps

    def embed_maps(self, maps: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.pool(torch.cat(list(maps.values()), dim=1)).flatten(1)

    def classify(self, maps: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.classifier(self.dense(self.embed_maps(maps)))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Pooled merged features, used by the PCA branch."""
        return self.embed_maps(self.feature_maps(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Class logits; apply softmax for probabilities."""
        return self.classify(self.feature_maps(x))
