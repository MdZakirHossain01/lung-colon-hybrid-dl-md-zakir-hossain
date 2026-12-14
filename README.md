# Lung and colon histopathology classification with a dual-branch CNN

Research code accompanying:

> Abdus Sobur, Md Imran Chowdhury Rana, Md Zakir Hossain, Anwar Hossain, Md Firoz Kabir.
> *Advancing Cancer Classification with Hybrid Deep Learning: Image Analysis for Lung and
> Colon Cancer Detection.* International Journal of Advanced Research and Interdisciplinary
> Scientific Endeavours, 1(1), 2024. DOI: [10.61359/11.2206-2402](https://doi.org/10.61359/11.2206-2402)

The article is joint work of its five authors. This repository is maintained by
Md Zakir Hossain.

> **Disclaimer.** This repository is for academic research only. It has not been clinically
> validated and must not be used to diagnose cancer or guide patient treatment.

## Status

This repository publishes **code only**. No measured results, trained weights, tables or
figures are committed, so nothing here confirms or refutes the numbers in the article.
The tests run on small synthetic images and check the software, not model performance.

## Task

Five classes: colon adenocarcinoma, colon benign tissue, lung adenocarcinoma, lung benign
tissue, lung squamous cell carcinoma.

## What is implemented

- Dual-branch CNN (3x3 and 5x5 branches, three blocks each, fusion, global average
  pooling, dense, dropout, five-class output).
- Baselines: simple CNN, VGG16, VGG19, ResNet50, DenseNet121, EfficientNet-B0.
- Ablations: each branch alone, z-score normalisation, random image split.
- Two separate reduction branches (PCA and convolutional autoencoder), fitted on training
  images only.
- Source-image grouping so that augmented copies of one image stay in one partition.
- Per-sample prediction files, classification metrics, calibration, ROC and
  precision-recall curves, Grad-CAM, 13 tables and 14 figures.

## Data

[LC25000](https://github.com/tampapath/lung_colon_image_set) (Borkowski et al.,
arXiv:1912.12142), downloaded from the
[Kaggle mirror](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images)
(CC BY-SA 4.0 as listed there). The images are not redistributed here. The expected
SHA-256 of the archive is in `configs/project.yaml`.

LC25000 contains 25,000 images made by augmenting 1,250 originals and gives no source
identifiers. A random image split therefore puts copies of one image in both training and
test. See `reports/reproducibility_notes.md`.

## Setup

Python 3.11 or newer. A CUDA GPU is recommended for training.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,notebook]"
```

## Run

```bash
python -m lung_colon_hybrid.cli download   # about 1.9 GB
python -m lung_colon_hybrid.cli prepare    # manifest, groups, splits (needs about 4 GB disk)
python -m lung_colon_hybrid.cli validate
python -m lung_colon_hybrid.cli train --model dual_cnn
python -m lung_colon_hybrid.cli train --model all --skip-done
python -m lung_colon_hybrid.cli evaluate --checkpoint artifacts/checkpoints/best_dual_cnn.pt
python -m lung_colon_hybrid.cli reduce
python -m lung_colon_hybrid.cli report     # tables/ and figures/
python app.py path/to/tile.jpeg
```

Settings are in `configs/`. Grouping 25,000 images takes about an hour and several GB of
free memory.

## Layout

```
configs/    dataset, training and model settings
src/        the lung_colon_hybrid package
tests/      pytest suite on synthetic images
notebooks/  walk-through of the pipeline
reports/    reproducibility notes
```

## Tests

```bash
pytest -q
ruff check .
```

## Licence

MIT for the code (see `LICENSE`). The article and the dataset keep their own licences.

AI assistance was used in preparing this code.
