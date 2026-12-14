"""Classify histology image tiles with a trained checkpoint. Research only, not for diagnosis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from lung_colon_hybrid.config import load_config  # noqa: E402
from lung_colon_hybrid.train import load_checkpoint  # noqa: E402
from lung_colon_hybrid.transforms import normalize, to_float  # noqa: E402

DISCLAIMER = (
    "Research output only. Not clinically validated. Do not use to diagnose cancer "
    "or guide patient treatment."
)


def classify(cfg, checkpoint: Path, images: list[Path]) -> list[dict]:
    model, state = load_checkpoint(cfg, checkpoint)
    size = cfg.project["dataset"]["image_size"][0]
    results = []
    for path in images:
        with Image.open(path) as image:
            pixels = np.array(image.convert("RGB").resize((size, size), Image.BILINEAR))
        x = to_float(torch.from_numpy(pixels[None]))
        x = normalize(x, state["run"]["normalization"], state["normalization_stats"])
        with torch.no_grad():
            probabilities = model(x).softmax(1)[0].numpy()
        best = int(probabilities.argmax())
        results.append(
            {"image": path.name, "class": cfg.class_names[best], "p": float(probabilities[best])}
        )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/best_dual_cnn.pt", type=Path)
    args = parser.parse_args(argv)
    print(DISCLAIMER, file=sys.stderr)
    try:
        for row in classify(load_config(ROOT), ROOT / args.checkpoint, args.images):
            print(f"{row['image']}\t{row['class']}\t{row['p']:.4f}")
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
