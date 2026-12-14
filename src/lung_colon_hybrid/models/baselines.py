"""Comparison models."""

from __future__ import annotations

from torch import nn
from torchvision import models

BASELINES = (
    "simple_cnn",
    "vgg16",
    "vgg19",
    "resnet50",
    "densenet121",
    "efficientnet_b0",
)


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        layers, previous = [], 3
        for width in (32, 64, 128):
            layers += [
                nn.Conv2d(previous, width, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            previous = width
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifier = nn.Linear(previous, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x))


def build_baseline(name: str, num_classes: int = 5, pretrained: bool = True) -> nn.Module:
    if name == "simple_cnn":
        return SimpleCNN(num_classes)
    if name not in BASELINES:
        raise ValueError(f"unknown baseline: {name}")
    model = getattr(models, name)(weights="DEFAULT" if pretrained else None)
    if name.startswith("vgg"):
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
        if pretrained:
            # Freeze everything before the last convolution block.
            pools = [i for i, m in enumerate(model.features) if isinstance(m, nn.MaxPool2d)]
            for layer in model.features[: pools[-2] + 1]:
                layer.requires_grad_(False)
    elif name == "resnet50":
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "densenet121":
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    else:
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model
