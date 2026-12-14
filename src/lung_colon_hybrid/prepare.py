"""Build the manifest, pixel cache, source groups and both splits."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from torchvision import models

from .config import Config
from .data import ImageSource, build_manifest, duplicate_audit, file_sha256
from .groups import group_images
from .splits import assign_split, leakage_check
from .transforms import normalize, to_float


def cache_path(cfg: Config):
    return cfg.path("data", "interim", "pixels.npy")


def manifest_path(cfg: Config):
    return cfg.path("artifacts", "manifests", "manifest.csv")


@torch.no_grad()
def retrieval_features(pixels: np.ndarray, device: str, batch: int = 96) -> np.ndarray:
    """ImageNet ResNet50 features of each image and its three flips (views x n x 2048)."""
    model = models.resnet50(weights="DEFAULT")
    model.fc = torch.nn.Identity()
    model = model.to(device).eval()
    views = ((), (3,), (2,), (2, 3))
    out = np.empty((len(views), len(pixels), 2048), dtype=np.float16)
    for start in range(0, len(pixels), batch):
        x = to_float(torch.from_numpy(np.array(pixels[start : start + batch])).to(device))
        for v, dims in enumerate(views):
            flipped = torch.flip(x, dims) if dims else x
            out[v, start : start + len(x)] = model(normalize(flipped, "imagenet")).cpu().numpy()
    return out


def prepare(cfg: Config, device: str | None = None, log=print) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dataset = cfg.project["dataset"]
    path = cfg.path(dataset["path"])
    source = ImageSource(path)
    size = dataset["image_size"][0]
    log("reading images")
    manifest, unreadable = build_manifest(source, cfg.class_names, size, cache_path(cfg))
    checksum = file_sha256(path) if path.is_file() else "directory"
    pixels = np.load(cache_path(cfg), mmap_mode="r")[: len(manifest)]

    log("retrieval features")
    features = retrieval_features(pixels, device)
    log("recovering source groups")
    manifest["group_id"] = ""
    for index, name in enumerate(cfg.class_names):
        rows = np.flatnonzero(manifest["class_index"].to_numpy() == index)
        labels = group_images(
            source,
            manifest["path"].iloc[rows].tolist(),
            features[:, rows],
            cfg.project["grouping"],
        )
        manifest.loc[rows, "group_id"] = [f"{name}_{label:04d}" for label in labels]
        log(f"  {name}: {len(rows)} images -> {labels.max() + 1} groups")

    fractions = cfg.project["split"]
    manifest["split"] = assign_split(manifest, fractions, cfg.seed)
    manifest["split_random"] = assign_split(manifest, fractions, cfg.seed, group_column=None)

    out = manifest_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out, index=False)
    unreadable.to_csv(out.with_name("unreadable_images.csv"), index=False)

    sizes = manifest.groupby("group_id").size()
    audit = {
        "dataset_sha256": checksum,
        "unreadable_images": int(len(unreadable)),
        "duplicates": duplicate_audit(manifest),
        "groups": {
            "count": int(len(sizes)),
            "per_class": manifest.groupby("class_name")["group_id"].nunique().to_dict(),
            "size_min": int(sizes.min()),
            "size_median": float(sizes.median()),
            "size_max": int(sizes.max()),
            "singletons": int((sizes == 1).sum()),
        },
        "leakage_group_split": leakage_check(manifest, manifest["split"]),
        "leakage_random_split": leakage_check(manifest, manifest["split_random"]),
    }
    out.with_name("audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def load_manifest(cfg: Config) -> tuple[pd.DataFrame, np.ndarray, dict]:
    if not manifest_path(cfg).is_file() or not cache_path(cfg).is_file():
        raise FileNotFoundError("run the 'prepare' command first")
    manifest = pd.read_csv(manifest_path(cfg))
    audit = json.loads(manifest_path(cfg).with_name("audit.json").read_text(encoding="utf-8"))
    pixels = np.load(cache_path(cfg), mmap_mode="r")[: len(manifest)]
    return manifest, pixels, audit
