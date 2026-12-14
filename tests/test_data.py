import shutil
import zipfile

import numpy as np

from lung_colon_hybrid.data import (
    ImageSource,
    build_manifest,
    class_of,
    duplicate_audit,
)

NAMES = [
    "colon_adenocarcinoma",
    "colon_benign_tissue",
    "lung_adenocarcinoma",
    "lung_benign_tissue",
    "lung_squamous_cell_carcinoma",
]


def test_class_mapping_is_deterministic():
    assert class_of("x/lung_image_sets/lung_scc/a.jpeg", NAMES) == NAMES[4]
    assert class_of("colon_n/a.png", NAMES) == NAMES[1]
    assert class_of("other/a.png", NAMES) is None


def test_unreadable_images_are_logged_and_duplicates_found(tmp_path, image_dir):
    root = tmp_path / "data"
    shutil.copytree(image_dir, root)
    (root / "colon_n" / "broken.png").write_bytes(b"not an image")
    shutil.copy(root / "lung_n" / "lung_n_0_0.png", root / "lung_n" / "copy.png")
    manifest, bad = build_manifest(ImageSource(root), NAMES, 32, tmp_path / "c.npy", workers=2)
    assert bad["path"].tolist() == ["colon_n/broken.png"]
    assert len(manifest) == 101
    audit = duplicate_audit(manifest)
    assert audit["exact_duplicate_sets"] == 1 and audit["exact_duplicate_files"] == 2
    assert audit["identical_perceptual_hash_files"] >= 2
    assert np.load(tmp_path / "c.npy").shape[1:] == (32, 32, 3)


def test_zip_and_directory_sources_agree(tmp_path, image_dir):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        for path in image_dir.rglob("*.png"):
            handle.write(path, path.relative_to(image_dir).as_posix())
    zipped, plain = ImageSource(archive), ImageSource(image_dir)
    assert zipped.names() == plain.names()
    assert zipped.read(plain.names()[0]) == plain.read(plain.names()[0])
