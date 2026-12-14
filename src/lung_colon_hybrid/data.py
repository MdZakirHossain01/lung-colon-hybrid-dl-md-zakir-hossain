"""Index the image collection, audit it and cache resized pixels.

The source may be the downloaded zip file or an extracted directory.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn

FOLDER_ALIASES = {
    "colon_aca": "colon_adenocarcinoma",
    "colon_n": "colon_benign_tissue",
    "lung_aca": "lung_adenocarcinoma",
    "lung_n": "lung_benign_tissue",
    "lung_scc": "lung_squamous_cell_carcinoma",
}
SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, target: Path, expected_sha256: str | None = None) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        partial = target.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)  # noqa: S310 - fixed https URL from config
        partial.replace(target)
    digest = file_sha256(target)
    if expected_sha256 and not expected_sha256.startswith("SET_") and digest != expected_sha256:
        raise ValueError(f"checksum mismatch for {target}: {digest}")
    return digest


class ImageSource:
    """Read images by relative path from a zip archive or a directory."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"dataset not found: {self.path}")
        self._zip = zipfile.ZipFile(self.path) if self.path.is_file() else None

    def names(self) -> list[str]:
        if self._zip:
            found = self._zip.namelist()
        else:
            found = [p.relative_to(self.path).as_posix() for p in self.path.rglob("*")]
        return sorted(n for n in found if PurePosixPath(n).suffix.lower() in SUFFIXES)

    def read(self, name: str) -> bytes:
        return self._zip.read(name) if self._zip else (self.path / name).read_bytes()


def class_of(name: str, class_names: list[str]) -> str | None:
    folder = PurePosixPath(name).parent.name.lower()
    folder = FOLDER_ALIASES.get(folder, folder)
    return folder if folder in class_names else None


def perceptual_hash(image: Image.Image) -> str:
    """64-bit DCT hash."""
    small = np.asarray(image.convert("L").resize((32, 32), Image.BILINEAR), dtype=float)
    low = dctn(small, norm="ortho")[:8, :8]
    bits = (low > np.median(low)).ravel()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def _read_one(source: ImageSource, name: str, size: int):
    raw = source.read(name)
    record = {"path": name, "sha256": hashlib.sha256(raw).hexdigest(), "error": ""}
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            record.update(width=image.width, height=image.height, channels=len(image.getbands()))
            rgb = image.convert("RGB")
        record["perceptual_hash"] = perceptual_hash(rgb)
        pixels = np.asarray(rgb.resize((size, size), Image.BILINEAR), dtype=np.uint8)
    except (OSError, ValueError) as error:
        record["error"] = f"{type(error).__name__}: {error}"
        pixels = None
    return record, pixels


def build_manifest(
    source: ImageSource,
    class_names: list[str],
    size: int,
    cache: Path,
    workers: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (manifest, unreadable) and write a pixel cache of size x size RGB images.

    Row i of the manifest is row i of the cache.
    """
    names = [n for n in source.names() if class_of(n, class_names)]
    present = {class_of(n, class_names) for n in names}
    missing = sorted(set(class_names) - present)
    if missing:
        raise ValueError(f"missing class folders: {missing}")

    cache.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.lib.format.open_memmap(
        cache, mode="w+", dtype=np.uint8, shape=(len(names), size, size, 3)
    )
    rows, bad = [], []
    with ThreadPoolExecutor(workers) as pool:
        for record, image in pool.map(lambda n: _read_one(source, n, size), names):
            if image is None:
                bad.append(record)
                continue
            label = class_of(record["path"], class_names)
            pixels[len(rows)] = image
            rows.append(
                {
                    "sample_id": PurePosixPath(record["path"]).stem,
                    "path": record["path"],
                    "class_name": label,
                    "class_index": class_names.index(label),
                    "width": record["width"],
                    "height": record["height"],
                    "channels": record["channels"],
                    "sha256": record["sha256"],
                    "perceptual_hash": record["perceptual_hash"],
                }
            )
    pixels.flush()
    return pd.DataFrame(rows), pd.DataFrame(bad, columns=["path", "sha256", "error"])


def duplicate_audit(manifest: pd.DataFrame) -> dict:
    exact = manifest.duplicated("sha256", keep=False)
    near = manifest.duplicated("perceptual_hash", keep=False)
    return {
        "images": int(len(manifest)),
        "exact_duplicate_files": int(exact.sum()),
        "exact_duplicate_sets": int(manifest.loc[exact, "sha256"].nunique()),
        "identical_perceptual_hash_files": int(near.sum()),
        "identical_perceptual_hash_sets": int(manifest.loc[near, "perceptual_hash"].nunique()),
    }
