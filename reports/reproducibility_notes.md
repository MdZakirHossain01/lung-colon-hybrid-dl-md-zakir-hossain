# Reproducibility notes

No full training run is recorded in this repository. The points below come from reading the
article and from inspecting the dataset.

## Points in the article that need confirmation by the authors

1. The task has five classes, but the methods section describes a two-class softmax output.
2. Dataset size is given as 20,000 images; the public LC25000 release has 25,000.
3. Original image counts do not add up: 500 + 250 + 250 lung originals is 1,000, not 750.
4. The reported test support (500 per class, 2,500 total) exceeds the 1,250 originals, so
   the test set must include augmented images.
5. The printed confusion counts give lung adenocarcinoma precision 491/505 = 0.97, while
   the report table prints 0.98. The matrix itself gives 99% accuracy.
6. Channel widths, optimiser, random seed, split procedure and the PCA and autoencoder
   settings are not stated. The values in `configs/` are choices made for this repository.

The article does not name its dataset source in a way that confirms it; that it is LC25000
is an inference from the class list and wording.

## Leakage in LC25000

The dataset was augmented before release and ships without source identifiers.

- The archive has 2,523 files that are byte-identical duplicates, in 1,243 sets.
- With a random image split (seed 42), 3,529 of 3,750 test images had a detected sibling
  in the training set. That count used a stricter matching rule than the current one, which
  misses links, so it is a lower bound.

A high test accuracy under a random split should not be read as performance on new tissue.

## Source grouping

`prepare` links two images when keypoint matching finds a rotation and translation, with or
without mirroring, between them, and takes connected components as groups.

- A first setting (`max_scale_change` 0.08, `min_inliers` 25) split the data into 3,803
  groups, far above the 1,250 originals. The augmentation rotates by up to 25 degrees and
  crops, which rescales the image.
- The current setting (0.45, 15) gave 269 groups for the 5,000 lung benign images, against
  250 expected. A visual check of six groups showed one tissue field per group.
- The current setting has **not** been run to completion on the other four classes. Check
  `artifacts/manifests/audit.json` after `prepare` before relying on the split.

Groups are recovered by image matching and are not patient identifiers. LC25000 has none.
