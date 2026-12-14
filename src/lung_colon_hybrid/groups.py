"""Recover which pre-augmented files come from the same original image.

LC25000 ships augmented copies (rotations and flips) without source identifiers. Candidate
pairs come from CNN features; a pair is linked only if keypoint matching finds a rigid
rotation/translation (optionally after mirroring) with many inliers and almost no scaling.
Connected components of those links are the groups.
"""

from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)

    def labels(self) -> np.ndarray:
        roots = [self.find(i) for i in range(len(self.parent))]
        return np.unique(roots, return_inverse=True)[1]


def describe(gray: np.ndarray, keypoints: int):
    """SIFT points and descriptors for an image and its mirror image."""
    sift = cv2.SIFT_create(nfeatures=keypoints)
    out = []
    for view in (gray, gray[:, ::-1].copy()):
        points, descriptors = sift.detectAndCompute(view, None)
        xy = np.float32([p.pt for p in points]) if points else np.empty((0, 2), np.float32)
        # OpenCV SIFT values are whole numbers in 0..255: uint8 is lossless and 4x smaller.
        if descriptors is not None:
            descriptors = descriptors.astype(np.uint8)
        out.append((xy, descriptors))
    return out


def inliers(first, second, max_scale_change: float) -> int:
    """Inlier count of a near-rigid transform between two described views."""
    (xy_a, desc_a), (xy_b, desc_b) = first, second
    if desc_a is None or desc_b is None or len(desc_a) < 8 or len(desc_b) < 8:
        return 0
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_a, desc_b, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return 0
    matrix, mask = cv2.estimateAffinePartial2D(
        np.float32([xy_a[m.queryIdx] for m in good]),
        np.float32([xy_b[m.trainIdx] for m in good]),
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
    )
    if matrix is None or abs(np.hypot(matrix[0, 0], matrix[1, 0]) - 1.0) > max_scale_change:
        return 0
    return int(mask.sum())


def candidate_pairs(features: np.ndarray, k: int) -> list[tuple[int, int]]:
    """Top-k neighbours per image. ``features`` is views x n x d, view 0 unflipped."""
    features = features.astype(np.float32)
    base = features[0] / np.linalg.norm(features[0], axis=1, keepdims=True)
    best = None
    for view in features:
        view = view / np.linalg.norm(view, axis=1, keepdims=True)
        similarity = view @ base.T
        best = similarity if best is None else np.maximum(best, similarity)
    np.fill_diagonal(best, -np.inf)
    k = min(k, len(base) - 1)
    near = np.argpartition(-best, k - 1, axis=1)[:, :k]
    pairs = {(min(i, int(j)), max(i, int(j))) for i in range(len(base)) for j in near[i]}
    return sorted(pairs, key=lambda p: -best[p[0], p[1]])


def group_images(source, paths: list[str], features: np.ndarray, settings: dict) -> np.ndarray:
    """Return a group label per path. All paths must belong to one class."""
    cv2.setNumThreads(1)
    size = settings["match_size"]

    def load(path):
        with Image.open(io.BytesIO(source.read(path))) as image:
            gray = np.asarray(image.convert("L").resize((size, size), Image.BILINEAR))
        return describe(gray, settings["keypoints"])

    limit = settings["max_scale_change"]
    needed = settings["min_inliers"]
    with ThreadPoolExecutor(settings["workers"]) as pool:
        described = list(pool.map(load, paths))
        pairs = candidate_pairs(features, settings["candidates"])
        groups = UnionFind(len(paths))

        def linked(pair):
            a, b = pair
            direct = inliers(described[a][0], described[b][0], limit)
            return direct >= needed or inliers(described[a][1], described[b][0], limit) >= needed

        for start in range(0, len(pairs), 2000):
            # Pairs already joined through other links need no matching.
            chunk = [
                p for p in pairs[start : start + 2000] if groups.find(p[0]) != groups.find(p[1])
            ]
            for (a, b), ok in zip(chunk, pool.map(linked, chunk), strict=True):
                if ok:
                    groups.union(a, b)
    return groups.labels()
