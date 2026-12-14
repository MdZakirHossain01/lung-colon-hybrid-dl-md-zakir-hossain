"""Grad-CAM for each branch of the dual CNN."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .models import DualCNN


def grad_cam(model: DualCNN, x: torch.Tensor, target: int | None = None):
    """Return ({branch: H x W map in [0, 1]}, class index) for one image (1 x 3 x H x W)."""
    model.eval()
    with torch.enable_grad():
        maps = {k: v.detach().requires_grad_(True) for k, v in model.feature_maps(x).items()}
        logits = model.classify(maps)
        target = int(logits.argmax(1)) if target is None else target
        grads = torch.autograd.grad(logits[0, target], list(maps.values()))
    heat = {}
    for (name, activation), grad in zip(maps.items(), grads, strict=True):
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activation).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        heat[name] = np.asarray((cam / (cam.max() + 1e-8)).detach().cpu())
    return heat, target
