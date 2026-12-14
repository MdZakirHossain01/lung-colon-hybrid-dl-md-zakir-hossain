"""Figures 01-14. Each PNG gets a JSON sidecar describing where its data came from."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import precision_recall_curve, roc_curve

from .config import Config
from .evaluate import probability_columns
from .explain import grad_cam
from .prepare import load_manifest
from .train import PRIMARY, load_checkpoint
from .transforms import augment, to_float

SHORT = ["Colon ACA", "Colon benign", "Lung ACA", "Lung benign", "Lung SCC"]


class Figures:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.manifest, self.pixels, self.audit = load_manifest(cfg)
        self.out = cfg.path("figures")
        self.out.mkdir(exist_ok=True)
        summary = cfg.path("artifacts", "metrics", f"{PRIMARY}_summary.json")
        self.summary = json.loads(summary.read_text(encoding="utf-8"))

    def save(self, fig, name: str, source: str, branch: str = "none", model: str = PRIMARY):
        fig.savefig(self.out / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        sidecar = {
            "figure": name,
            "dataset_sha256": self.audit["dataset_sha256"],
            "split": "group",
            "seed": self.cfg.seed,
            "model": model,
            "checkpoint_sha256": self.summary["checkpoint_sha256"] if model == PRIMARY else None,
            "class_order": self.cfg.class_names,
            "reduction_branch": branch,
            "source_artifact": source,
        }
        (self.out / f"{name}.json").write_text(json.dumps(sidecar, indent=2) + "\n")

    def boxes(self, name: str, rows: list[list[str]], title: str):
        fig, ax = plt.subplots(figsize=(10, 1.3 * len(rows) + 0.6))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, len(rows))
        ax.axis("off")
        ax.set_title(title)
        for level, row in enumerate(rows):
            y = len(rows) - level - 0.5
            width = 9.0 / len(row)
            for i, text in enumerate(row):
                x = 0.5 + i * width + 0.1
                ax.add_patch(
                    FancyBboxPatch(
                        (x, y - 0.3),
                        width - 0.2,
                        0.6,
                        boxstyle="round,pad=0.02",
                        facecolor="#e8eef7",
                        edgecolor="#34495e",
                    )
                )
                ax.text(
                    x + (width - 0.2) / 2,
                    y,
                    text,
                    ha="center",
                    va="center",
                    fontsize=8.5,
                )
            if level:
                ax.annotate(
                    "",
                    xy=(5, y + 0.33),
                    xytext=(5, y + 0.68),
                    arrowprops={"arrowstyle": "->"},
                )
        self.save(fig, name, "configs/hybrid_cnn.yaml")

    def workflow(self):
        self.boxes(
            "figure_01_workflow",
            [
                ["LC25000 images"],
                ["Audit and recover source-image groups"],
                ["Group-aware 70 / 15 / 15 split"],
                ["Augment training images only"],
                ["Dual CNN, ablations, baselines"],
                ["Metrics from saved predictions"],
            ],
            "Workflow",
        )

    def architecture(self):
        m = self.cfg.hybrid["model"]
        a, b = m["channels_a"], m["channels_b"]
        rows = [["Input 224 x 224 x 3"]]
        rows += [
            [f"3x3 conv {x}, ReLU, max-pool", f"5x5 conv {y}, ReLU, max-pool"]
            for x, y in zip(a, b, strict=True)
        ]
        rows += [
            [f"Channel concatenation ({a[-1] + b[-1]})"],
            ["Global average pooling"],
            [f"Dense {m['dense_dim']}, ReLU, dropout {m['dropout']}"],
            ["5-class softmax"],
        ]
        self.boxes("figure_05_dual_cnn_architecture", rows, "Dual-branch CNN")

    def distribution(self):
        counts = self.manifest.groupby(["class_index", "split"]).size().unstack(fill_value=0)
        fig, ax = plt.subplots(figsize=(8, 4))
        counts[["train", "validation", "test"]].plot.bar(stacked=True, ax=ax)
        ax.set_xticklabels(SHORT, rotation=20)
        ax.set(xlabel="", ylabel="images", title="Class distribution by partition")
        self.save(fig, "figure_02_class_distribution", "artifacts/manifests/manifest.csv")

    def samples(self):
        rng = np.random.default_rng(self.cfg.seed)
        fig, axes = plt.subplots(5, 4, figsize=(8, 10))
        for index, row in enumerate(axes):
            rows = np.flatnonzero(self.manifest["class_index"].to_numpy() == index)
            for ax, i in zip(row, rng.choice(rows, 4, replace=False), strict=True):
                ax.imshow(self.pixels[i])
                ax.set_xticks([])
                ax.set_yticks([])
            row[0].set_ylabel(SHORT[index])
        fig.suptitle("Sample images (LC25000, CC BY-SA 4.0)")
        fig.tight_layout()
        self.save(fig, "figure_03_sample_images", "artifacts/manifests/manifest.csv")

    def augmentation(self):
        train = self.manifest["split"].to_numpy() == "train"
        generator = torch.Generator().manual_seed(self.cfg.seed)
        fig, axes = plt.subplots(5, 5, figsize=(10, 10.5))
        for index, row in enumerate(axes):
            i = np.flatnonzero(train & (self.manifest["class_index"].to_numpy() == index))[0]
            original = to_float(torch.from_numpy(np.array(self.pixels[[i]])))
            views = [original] + [
                augment(original, self.cfg.project["augmentation"], generator) for _ in range(4)
            ]
            for ax, view in zip(row, views, strict=True):
                ax.imshow(view[0].permute(1, 2, 0).numpy())
                ax.set_xticks([])
                ax.set_yticks([])
            row[0].set_ylabel(SHORT[index])
        axes[0, 0].set_title("original")
        axes[0, 2].set_title("augmented (training only)")
        fig.tight_layout()
        self.save(fig, "figure_04_augmentation_examples", "configs/project.yaml")

    def pca(self):
        source = self.cfg.path("artifacts", "reductions", "pca.npz")
        ratio = np.load(source)["explained_variance_ratio"]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(np.arange(1, len(ratio) + 1), np.cumsum(ratio), marker=".")
        ax.set(
            xlabel="components",
            ylabel="cumulative explained variance",
            title="PCA of the pooled dual-CNN features (training set)",
        )
        ax.grid(alpha=0.3)
        self.save(
            fig,
            "figure_06_pca_explained_variance",
            "artifacts/reductions/pca.npz",
            "pca",
        )

    def curves(self):
        history = pd.read_csv(self.cfg.path("artifacts", "metrics", f"{PRIMARY}_history.csv"))
        for name, column, label in (
            ("figure_07_training_validation_loss", "loss", "loss"),
            ("figure_08_training_validation_accuracy", "accuracy", "accuracy"),
        ):
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(
                history["epoch"],
                history[f"train_{column}"],
                label="training (augmented)",
            )
            ax.plot(history["epoch"], history[f"validation_{column}"], label="validation")
            ax.axvline(self.summary["best_epoch"], color="grey", ls=":", label="selected epoch")
            ax.set(xlabel="epoch", ylabel=label, title=f"Dual CNN {label}")
            ax.legend()
            self.save(fig, name, f"artifacts/metrics/{PRIMARY}_history.csv")

    def predictions(self):
        source = f"artifacts/predictions/{PRIMARY}_test.csv"
        frame = pd.read_csv(self.cfg.path(source))
        y = frame["true_index"].to_numpy()
        matrix = np.array(self.summary["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        image = ax.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                value,
                ha="center",
                va="center",
                color="white" if value > matrix.max() / 2 else "black",
            )
        ax.set_xticks(range(5), SHORT, rotation=30, ha="right")
        ax.set_yticks(range(5), SHORT)
        ax.set(xlabel="predicted", ylabel="true", title="Dual CNN, group-split test set")
        fig.colorbar(image, ax=ax)
        self.save(fig, "figure_09_confusion_matrix", source)
        columns = probability_columns(self.cfg.class_names)
        for name, kind in (
            ("figure_10_roc_curves", "roc"),
            ("figure_11_precision_recall_curves", "pr"),
        ):
            fig, ax = plt.subplots(figsize=(6, 5))
            for index, column in enumerate(columns):
                truth = (y == index).astype(int)
                if kind == "roc":
                    a, b, _ = roc_curve(truth, frame[column])
                else:
                    b, a, _ = precision_recall_curve(truth, frame[column])
                ax.plot(a, b, label=SHORT[index])
            labels = (
                ("false positive rate", "true positive rate")
                if kind == "roc"
                else ("recall", "precision")
            )
            ax.set(xlabel=labels[0], ylabel=labels[1], title=f"One-vs-rest {kind.upper()}")
            ax.legend()
            self.save(fig, name, source)

    def bars(self, name: str, table: str, title: str, branch: str = "none"):
        data = pd.read_csv(self.cfg.path("tables", table))
        fig, ax = plt.subplots(figsize=(8, 0.45 * len(data) + 1.2))
        ax.barh(data["run"], data["test_macro_f1"], color="#4a6fa5")
        low = max(0.0, data["test_macro_f1"].min() - 0.05)
        ax.set_xlim(low, 1.01)
        for i, value in enumerate(data["test_macro_f1"]):
            ax.text(value, i, f" {value:.4f}", va="center", fontsize=8)
        ax.invert_yaxis()
        ax.set(xlabel=f"test macro-F1 (axis starts at {low:.2f})", title=title)
        self.save(fig, name, f"tables/{table}", branch, model="several")

    def gradcam(self):
        device = "cpu"
        checkpoint = self.cfg.path("artifacts", "checkpoints", f"best_{PRIMARY}.pt")
        model, _ = load_checkpoint(self.cfg, checkpoint, device)
        test = self.manifest["split"].to_numpy() == "test"
        fig, axes = plt.subplots(5, 3, figsize=(7.5, 12))
        for index, row in enumerate(axes):
            i = np.flatnonzero(test & (self.manifest["class_index"].to_numpy() == index))[0]
            heat, predicted = grad_cam(
                model, to_float(torch.from_numpy(np.array(self.pixels[[i]])))
            )
            row[0].imshow(self.pixels[i])
            row[0].set_ylabel(SHORT[index])
            row[0].set_title(f"predicted: {SHORT[predicted]}", fontsize=8)
            for ax, (branch, cam) in zip(row[1:], heat.items(), strict=True):
                ax.imshow(self.pixels[i])
                ax.imshow(cam, cmap="jet", alpha=0.45)
                ax.set_title(f"Grad-CAM {branch} branch", fontsize=8)
            for ax in row:
                ax.set_xticks([])
                ax.set_yticks([])
        fig.tight_layout()
        self.save(fig, "figure_13_gradcam_examples", "artifacts/manifests/manifest.csv")


def make_figures(cfg: Config) -> None:
    f = Figures(cfg)
    f.workflow()
    f.distribution()
    f.samples()
    f.augmentation()
    f.architecture()
    f.pca()
    f.curves()
    f.predictions()
    f.bars(
        "figure_12_model_comparison",
        "table_11_model_comparison.csv",
        "Model comparison (group split)",
    )
    f.gradcam()
    f.bars(
        "figure_14_reduction_ablation",
        "table_13_ablation_results.csv",
        "Ablations and reduction branches",
        "pca, autoencoder",
    )
