"""Stratified train/validation/test assignment, group-aware or per image."""

from __future__ import annotations

import numpy as np
import pandas as pd

PARTS = ("train", "validation", "test")


def assign_split(
    manifest: pd.DataFrame,
    fractions: dict,
    seed: int,
    group_column: str | None = "group_id",
) -> pd.Series:
    """Assign whole groups (or single images) to partitions, class by class.

    Each class is filled greedily towards its target image counts.
    """
    rng = np.random.default_rng(seed)
    split = pd.Series("", index=manifest.index, dtype=object)
    for _, rows in manifest.groupby("class_index", sort=True):
        keys = rows[group_column] if group_column else pd.Series(rows.index, index=rows.index)
        sizes = keys.value_counts(sort=False).sort_index()
        target = {p: fractions[f"{p}_fraction"] * len(rows) for p in PARTS}
        filled = dict.fromkeys(PARTS, 0)
        chosen = {}
        for position in rng.permutation(len(sizes)):
            key, size = sizes.index[position], int(sizes.iloc[position])
            part = max(PARTS, key=lambda p: (target[p] - filled[p]) / target[p])
            chosen[key] = part
            filled[part] += size
        split.loc[rows.index] = keys.map(chosen)
    return split


def leakage_check(manifest: pd.DataFrame, split: pd.Series) -> dict:
    """Count groups and exact file hashes that appear in more than one partition."""
    frame = manifest.assign(split=split.values)
    out = {}
    for column in ("group_id", "sha256"):
        spread = frame.groupby(column)["split"].nunique()
        out[f"{column}_in_several_partitions"] = int((spread > 1).sum())
    test = frame[frame["split"] == "test"]
    train_groups = set(frame.loc[frame["split"] == "train", "group_id"])
    out["test_images_with_a_sibling_in_train"] = int(test["group_id"].isin(train_groups).sum())
    out["test_images"] = int(len(test))
    return out
