"""Tables 01-13, built from saved artifacts."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from .config import Config
from .models import BASELINES, DualCNN
from .prepare import load_manifest
from .train import PRIMARY, run_table

# Values printed in the article (Table 2 and the text of its confusion matrix).
PAPER_REPORT = {
    "colon_adenocarcinoma": (1.00, 1.00, 1.00, 500),
    "colon_benign_tissue": (1.00, 1.00, 1.00, 500),
    "lung_adenocarcinoma": (0.98, 0.98, 0.98, 500),
    "lung_benign_tissue": (1.00, 1.00, 1.00, 500),
    "lung_squamous_cell_carcinoma": (0.98, 0.97, 0.98, 500),
}
PAPER_CONFUSION = [
    [499, 1, 0, 0, 0],
    [1, 499, 0, 0, 0],
    [0, 0, 491, 0, 9],
    [0, 0, 0, 500, 0],
    [0, 0, 14, 0, 486],
]


def paper_matrix_metrics(class_names: list[str]) -> dict:
    """Precision, recall and F1 implied by the article's own confusion counts."""
    matrix = np.array(PAPER_CONFUSION, dtype=float)
    true_positive = np.diag(matrix)
    precision = true_positive / matrix.sum(0)
    recall = true_positive / matrix.sum(1)
    f1 = 2 * precision * recall / (precision + recall)
    return {
        "accuracy": true_positive.sum() / matrix.sum(),
        **{n: (precision[i], recall[i], f1[i]) for i, n in enumerate(class_names)},
    }


def read_summaries(cfg: Config) -> dict[str, dict]:
    out = {}
    for name in run_table(cfg):
        path = cfg.path("artifacts", "metrics", f"{name}_summary.json")
        if path.is_file():
            out[name] = json.loads(path.read_text(encoding="utf-8"))
    if PRIMARY not in out:
        raise FileNotFoundError("train the dual_cnn model before building the report")
    return out


def comparison_row(name: str, s: dict) -> dict:
    return {
        "run": name,
        "split_protocol": s.get("split_protocol", "group"),
        "test_images": s["test_images"],
        "errors": s["errors"],
        "test_accuracy": s["accuracy"],
        "test_balanced_accuracy": s["balanced_accuracy"],
        "test_macro_f1": s["macro_f1"],
        "macro_roc_auc": s["macro_roc_auc"],
        "log_loss": s["log_loss"],
        "expected_calibration_error": s["expected_calibration_error"],
        "parameters": s.get("parameters"),
        "trainable_parameters": s.get("trainable_parameters"),
        "epochs_run": s.get("epochs_run"),
        "training_minutes": round(s["training_seconds"] / 60, 1)
        if "training_seconds" in s
        else None,
    }


def make_tables(cfg: Config) -> None:
    manifest, _, audit = load_manifest(cfg)
    summaries = read_summaries(cfg)
    reductions = json.loads(
        cfg.path("artifacts", "reductions", "reductions.json").read_text(encoding="utf-8")
    )
    primary = summaries[PRIMARY]
    out = cfg.path("tables")
    out.mkdir(exist_ok=True)

    def write(name: str, frame: pd.DataFrame) -> None:
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")

    dataset = cfg.project["dataset"]
    write(
        "table_01_dataset_provenance",
        pd.DataFrame(
            {
                "field": [
                    "name",
                    "source_url",
                    "origin_url",
                    "citation",
                    "license",
                    "version",
                    "sha256",
                    "images",
                ],
                "value": [
                    dataset[k]
                    for k in (
                        "name",
                        "source_url",
                        "origin_url",
                        "citation",
                        "license",
                        "version",
                    )
                ]
                + [audit["dataset_sha256"], len(manifest)],
            }
        ),
    )
    write(
        "table_02_class_distribution",
        (
            manifest.groupby("class_name")
            .agg(images=("path", "size"), source_groups=("group_id", "nunique"))
            .reset_index()
        ),
    )
    flat = {
        f"{section}.{k}": v
        for section in (
            "duplicates",
            "groups",
            "leakage_group_split",
            "leakage_random_split",
        )
        for k, v in audit[section].items()
        if not isinstance(v, dict)
    }
    flat["unreadable_images"] = audit["unreadable_images"]
    flat["image_sizes"] = "; ".join(
        sorted({f"{w}x{h}x{c}" for w, h, c in manifest[["width", "height", "channels"]].values})
    )
    write(
        "table_03_duplicate_and_quality_audit",
        pd.DataFrame({"check": list(flat), "value": list(flat.values())}),
    )
    split_rows = []
    for column, protocol in (("split", "group"), ("split_random", "random")):
        for (name, part), block in manifest.groupby(["class_name", column]):
            split_rows.append(
                {
                    "protocol": protocol,
                    "class_name": name,
                    "partition": part,
                    "images": len(block),
                    "groups": block["group_id"].nunique(),
                }
            )
    write("table_04_split_manifest_summary", pd.DataFrame(split_rows))

    model = DualCNN(**cfg.hybrid["model"])
    config = {
        **cfg.hybrid["model"],
        **cfg.project["training"],
        **cfg.project["augmentation"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "framework": f"torch {torch.__version__}",
    }
    write(
        "table_05_model_configuration",
        pd.DataFrame({"setting": list(config), "value": [str(v) for v in config.values()]}),
    )
    write(
        "table_06_reduction_method_configuration",
        pd.DataFrame(
            [
                {
                    "branch": name,
                    "input_dimension": r["input_dimension"],
                    "output_dimension": r["output_dimension"],
                    "explained_variance": r.get("explained_variance"),
                    "test_reconstruction_mse": r.get("test_reconstruction_mse"),
                    "fitted_on": "training images only",
                }
                for name, r in reductions.items()
            ]
        ),
    )
    history = []
    for name in summaries:
        frame = pd.read_csv(cfg.path("artifacts", "metrics", f"{name}_history.csv"))
        history.append(frame.assign(run=name))
    write("table_07_training_metrics", pd.concat(history, ignore_index=True))

    report = [{"class_name": n, **v} for n, v in primary["per_class"].items()]
    for average in ("macro", "weighted", "micro"):
        report.append(
            {
                "class_name": f"{average} average",
                "precision": primary[f"{average}_precision"],
                "recall": primary[f"{average}_recall"],
                "f1": primary[f"{average}_f1"],
                "support": primary["test_images"],
            }
        )
    write("table_08_classification_report", pd.DataFrame(report))
    matrix = pd.DataFrame(primary["confusion_matrix"], columns=cfg.class_names)
    matrix.insert(0, "true_class", cfg.class_names)
    write("table_09_confusion_matrix", matrix)
    write(
        "table_10_roc_pr_metrics",
        pd.DataFrame(
            [
                {
                    "class_name": n,
                    "roc_auc": v["roc_auc"],
                    "average_precision": v["average_precision"],
                }
                for n, v in primary["per_class"].items()
            ]
        ),
    )

    compared = [PRIMARY, *[b for b in BASELINES if b in summaries]]
    write(
        "table_11_model_comparison",
        pd.DataFrame([comparison_row(n, summaries[n]) for n in compared]),
    )

    implied = paper_matrix_metrics(cfg.class_names)
    rows = []

    def add(model_name, metric, paper, recomputed, protocol, note):
        rows.append(
            {
                "model": model_name,
                "metric": metric,
                "paper_value": paper,
                "recomputed_value": recomputed,
                "split": protocol,
                "seed": cfg.seed,
                "notes": note,
            }
        )

    for run_id, protocol in ((PRIMARY, "group"), ("dual_cnn__random_split", "random")):
        if run_id not in summaries:
            continue
        s = summaries[run_id]
        add(
            "dual_cnn",
            "accuracy",
            0.99,
            s["accuracy"],
            protocol,
            f"test set {s['test_images']} images; paper used 2500",
        )
        for name, values in PAPER_REPORT.items():
            for i, metric in enumerate(("precision", "recall", "f1")):
                add(
                    "dual_cnn",
                    f"{name} {metric}",
                    values[i],
                    s["per_class"][name][metric],
                    protocol,
                    "",
                )
    add(
        "paper confusion matrix",
        "accuracy",
        0.99,
        implied["accuracy"],
        "paper",
        "recomputed from the counts in the article",
    )
    for name, values in PAPER_REPORT.items():
        for i, metric in enumerate(("precision", "recall", "f1")):
            differs = round(implied[name][i], 2) != values[i]
            add(
                "paper confusion matrix",
                f"{name} {metric}",
                values[i],
                implied[name][i],
                "paper",
                "printed value does not follow from the printed counts" if differs else "",
            )
    write("table_12_paper_vs_recomputed", pd.DataFrame(rows))

    ablation = [comparison_row(n, summaries[n]) for n in summaries if n.startswith("dual_cnn")]
    ablation += [comparison_row(n, r) for n, r in reductions.items()]
    write("table_13_ablation_results", pd.DataFrame(ablation))
