"""Batch augmentation and normalisation on the training device."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def to_float(batch: torch.Tensor) -> torch.Tensor:
    """uint8 NHWC to float NCHW in [0, 1] (min-max normalisation of 8-bit pixels)."""
    return batch.permute(0, 3, 1, 2).float().div_(255.0)


def augment(batch: torch.Tensor, cfg: dict, generator: torch.Generator) -> torch.Tensor:
    """Random rotation, shift, zoom, shear, flips, brightness and contrast. Training only."""
    n, device = batch.shape[0], batch.device

    def uniform(limit: float) -> torch.Tensor:
        return (torch.rand(n, generator=generator, device=device) * 2 - 1) * limit

    angle = uniform(math.radians(cfg["rotation_degrees"]))
    shear = uniform(math.radians(cfg["shear_degrees"]))
    scale = 1 + uniform(cfg["zoom"])
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = cos / scale
    theta[:, 0, 1] = (-sin + cos * torch.tan(shear)) / scale
    theta[:, 1, 0] = sin / scale
    theta[:, 1, 1] = (cos + sin * torch.tan(shear)) / scale
    theta[:, 0, 2] = uniform(2 * cfg["translation"])
    theta[:, 1, 2] = uniform(2 * cfg["translation"])
    for flag, column in (("horizontal_flip", 0), ("vertical_flip", 1)):
        if cfg[flag]:
            flip = torch.rand(n, generator=generator, device=device) < 0.5
            sign = 1.0 - 2.0 * flip.float()
            theta[:, :, column] *= sign[:, None]
    grid = F.affine_grid(theta, list(batch.shape), align_corners=False)
    out = F.grid_sample(batch, grid, padding_mode="reflection", align_corners=False)
    brightness = (1 + uniform(cfg["brightness"]))[:, None, None, None]
    contrast = (1 + uniform(cfg["contrast"]))[:, None, None, None]
    mean = out.mean(dim=(1, 2, 3), keepdim=True)
    return (((out - mean) * contrast + mean) * brightness).clamp_(0.0, 1.0)


def normalize(batch: torch.Tensor, mode: str, stats: tuple | None = None) -> torch.Tensor:
    if mode == "minmax":
        return batch
    if mode == "imagenet":
        stats = (IMAGENET_MEAN, IMAGENET_STD)
    elif mode != "zscore":
        raise ValueError(f"unknown normalisation: {mode}")
    if stats is None:
        raise ValueError("z-score normalisation needs training-set statistics")
    mean, std = (torch.tensor(s, device=batch.device).view(1, 3, 1, 1) for s in stats)
    return (batch - mean) / std
