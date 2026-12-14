"""Tiny synthetic image set: textured images per class plus rotated and flipped copies."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from lung_colon_hybrid.config import load_config

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ["colon_aca", "colon_n", "lung_aca", "lung_n", "lung_scc"]


def textured(seed: int, size: int = 192) -> Image.Image:
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (size, size), (225, 190, 215))
    draw = ImageDraw.Draw(image)
    for _ in range(160):
        x, y = rng.integers(0, size, 2)
        w, h = rng.integers(4, 18, 2)
        colour = tuple(int(c) for c in rng.integers(40, 200, 3))
        draw.ellipse([x, y, x + w, y + h], fill=colour)
    return image


def variants(image: Image.Image) -> list[Image.Image]:
    return [
        image,
        image.rotate(12, resample=Image.BICUBIC),
        image.transpose(Image.FLIP_LEFT_RIGHT),
        image.transpose(Image.FLIP_TOP_BOTTOM),
    ]


@pytest.fixture(scope="session")
def image_dir(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("images")
    for c, folder in enumerate(FOLDERS):
        (root / folder).mkdir()
        for source in range(5):
            for v, image in enumerate(variants(textured(100 * c + source))):
                image.save(root / folder / f"{folder}_{source}_{v}.png")
    return root


@pytest.fixture()
def project(tmp_path, image_dir):
    """A copy of the configuration pointing at the synthetic images, sized for the CPU."""
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    path = tmp_path / "configs" / "project.yaml"
    data = yaml.safe_load(path.read_text())
    data["dataset"]["path"] = str(image_dir)
    data["dataset"]["image_size"] = [64, 64]
    data["training"].update(epochs=2, batch_size=8, amp=False, learning_rate=0.001)
    data["grouping"].update(candidates=8, workers=2)
    path.write_text(yaml.safe_dump(data))
    path = tmp_path / "configs" / "hybrid_cnn.yaml"
    data = yaml.safe_load(path.read_text())
    data["model"].update(channels_a=[4, 8, 8], channels_b=[4, 8, 8], dense_dim=16)
    data["reductions"].update(
        autoencoder_epochs=1,
        head_epochs=5,
        autoencoder_latent=8,
        autoencoder_image_size=32,
    )
    path.write_text(yaml.safe_dump(data))
    return load_config(tmp_path)
