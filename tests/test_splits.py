import numpy as np
import pandas as pd

from lung_colon_hybrid.data import ImageSource
from lung_colon_hybrid.groups import group_images
from lung_colon_hybrid.splits import assign_split, leakage_check

FRACTIONS = {"train_fraction": 0.7, "validation_fraction": 0.15, "test_fraction": 0.15}


def manifest(groups=40, copies=5):
    rows = [
        {"class_index": c, "group_id": f"{c}_{g}", "sha256": f"{c}_{g}_{i}"}
        for c in range(2)
        for g in range(groups)
        for i in range(copies)
    ]
    return pd.DataFrame(rows)


def test_group_split_keeps_groups_together_and_is_deterministic():
    frame = manifest()
    split = assign_split(frame, FRACTIONS, 1)
    assert split.equals(assign_split(frame, FRACTIONS, 1))
    check = leakage_check(frame, split)
    assert check["group_id_in_several_partitions"] == 0
    assert check["test_images_with_a_sibling_in_train"] == 0
    share = split.value_counts(normalize=True)
    assert abs(share["train"] - 0.7) < 0.03 and abs(share["test"] - 0.15) < 0.03


def test_random_split_leaks_augmented_copies():
    frame = manifest()
    check = leakage_check(frame, assign_split(frame, FRACTIONS, 1, group_column=None))
    assert check["test_images_with_a_sibling_in_train"] > 0.8 * check["test_images"]


def test_rotated_and_flipped_copies_are_grouped(image_dir):
    source = ImageSource(image_dir)
    paths = [n for n in source.names() if n.startswith("colon_aca/")]
    # Uninformative features: every pair becomes a candidate and geometry must decide.
    features = np.random.default_rng(0).random((4, len(paths), 16)).astype(np.float32)
    settings = {
        "candidates": len(paths),
        "keypoints": 300,
        "match_size": 192,
        "min_inliers": 25,
        "max_scale_change": 0.08,
        "workers": 2,
    }
    labels = group_images(source, paths, features, settings)
    truth = [p.split("_")[-2] for p in paths]
    assert len(set(labels)) == 5
    assert pd.Series(labels).groupby(truth).nunique().max() == 1
