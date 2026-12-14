"""PCA and convolutional-autoencoder feature reduction, evaluated as separate branches.

The article names both techniques without saying how they were connected to the CNN, so
these are reproduction branches. Each is fitted on training images only.
"""

from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from torch import nn

from .config import Config
from .evaluate import compute_metrics
from .prepare import load_manifest
from .train import PRIMARY, fetch, load_checkpoint, prediction_frame, seed_everything


def fit_pca(train_features: np.ndarray, variance: float, seed: int) -> PCA:
    return PCA(n_components=variance, svd_solver="full", random_state=seed).fit(train_features)


class ConvAutoencoder(nn.Module):
    def __init__(self, latent: int = 128, size: int = 64):
        super().__init__()
        side = size // 8
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * side * side, latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, 128 * side * side),
            nn.ReLU(),
            nn.Unflatten(1, (128, side, side)),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


@torch.no_grad()
def batched(function, pixels, rows, device, size=None, batch=64) -> np.ndarray:
    out = []
    for start in range(0, len(rows), batch):
        x = fetch(pixels, rows[start : start + batch], device)
        if size:
            x = F.interpolate(x, size=size, mode="area")
        out.append(function(x).float().cpu().numpy())
    return np.concatenate(out)


def evaluate_head(cfg, manifest, test_rows, probabilities, name, checkpoint) -> dict:
    frame = prediction_frame(cfg, manifest, test_rows, probabilities, name, "test", checkpoint)
    out = cfg.path("artifacts", "predictions", f"{name}_test.csv")
    frame.to_csv(out, index=False, float_format="%.7g")
    return compute_metrics(frame, cfg.class_names)


def run_reductions(cfg: Config, device: str | None = None, log=print) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(cfg.seed)
    settings = cfg.hybrid["reductions"]
    manifest, pixels, _ = load_manifest(cfg)
    parts = manifest["split"].to_numpy()
    rows = {p: np.flatnonzero(parts == p) for p in ("train", "validation", "test")}
    y = manifest["class_index"].to_numpy()
    directory = cfg.path("artifacts", "reductions")
    directory.mkdir(parents=True, exist_ok=True)
    results = {}

    # PCA on the pooled features of the trained dual CNN.
    checkpoint = cfg.path("artifacts", "checkpoints", f"best_{PRIMARY}.pt")
    model, _ = load_checkpoint(cfg, checkpoint, device)
    features = {p: batched(model.embed, pixels, rows[p], device) for p in ("train", "test")}
    pca = fit_pca(features["train"], settings["pca_variance"], cfg.seed)
    head = LogisticRegression(max_iter=5000).fit(pca.transform(features["train"]), y[rows["train"]])
    probabilities = head.predict_proba(pca.transform(features["test"]))
    np.savez_compressed(
        directory / "pca.npz",
        components=pca.components_,
        mean=pca.mean_,
        explained_variance_ratio=pca.explained_variance_ratio_,
    )
    results["dual_cnn__pca"] = evaluate_head(
        cfg, manifest, rows["test"], probabilities, "dual_cnn__pca", "pca.npz"
    )
    results["dual_cnn__pca"].update(
        {
            "input_dimension": int(features["train"].shape[1]),
            "output_dimension": int(pca.n_components_),
            "explained_variance": float(pca.explained_variance_ratio_.sum()),
        }
    )
    log(f"PCA {pca.n_components_} components acc {results['dual_cnn__pca']['accuracy']:.4f}")

    # Convolutional autoencoder, then a classifier on its latent code.
    size, latent = settings["autoencoder_image_size"], settings["autoencoder_latent"]
    autoencoder = ConvAutoencoder(latent, size).to(device)
    optimizer = torch.optim.Adam(autoencoder.parameters(), lr=1e-3)
    rng = np.random.default_rng(cfg.seed)
    for epoch in range(settings["autoencoder_epochs"]):
        autoencoder.train()
        total = 0.0
        order = rng.permutation(rows["train"])
        for start in range(0, len(order), 64):
            index = order[start : start + 64]
            x = F.interpolate(fetch(pixels, index, device), size=size, mode="area")
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(autoencoder(x), x)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
        log(f"autoencoder epoch {epoch + 1} mse {total / len(order):.5f}")
    autoencoder.eval()
    torch.save(autoencoder.encoder.state_dict(), directory / "autoencoder_encoder.pt")
    codes = {
        p: batched(autoencoder.encoder, pixels, rows[p], device, size) for p in ("train", "test")
    }
    with torch.no_grad():
        errors = batched(
            lambda x: ((autoencoder(x) - x) ** 2).mean((1, 2, 3)),
            pixels,
            rows["test"],
            device,
            size,
        )
    mean, std = codes["train"].mean(0), codes["train"].std(0) + 1e-8
    head = MLPClassifier((128,), max_iter=settings["head_epochs"], random_state=cfg.seed)
    head.fit((codes["train"] - mean) / std, y[rows["train"]])
    probabilities = head.predict_proba((codes["test"] - mean) / std)
    results["autoencoder"] = evaluate_head(
        cfg,
        manifest,
        rows["test"],
        probabilities,
        "autoencoder",
        "autoencoder_encoder.pt",
    )
    results["autoencoder"].update(
        {
            "input_dimension": 3 * size * size,
            "output_dimension": latent,
            "test_reconstruction_mse": float(errors.mean()),
        }
    )
    log(f"autoencoder acc {results['autoencoder']['accuracy']:.4f}")
    (directory / "reductions.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    return results
