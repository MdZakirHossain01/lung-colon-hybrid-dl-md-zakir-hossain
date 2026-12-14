"""Metrics computed from saved predictions only."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import metrics as sk


def probability_columns(class_names: list[str]) -> list[str]:
    return [f"p_{name}" for name in class_names]


def expected_calibration_error(y: np.ndarray, probabilities: np.ndarray, bins: int = 15) -> float:
    confidence = probabilities.max(1)
    correct = probabilities.argmax(1) == y
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(total)


def compute_metrics(predictions: pd.DataFrame, class_names: list[str]) -> dict:
    y = predictions["true_index"].to_numpy()
    probabilities = predictions[probability_columns(class_names)].to_numpy(float)
    probabilities = probabilities / probabilities.sum(1, keepdims=True)
    predicted = predictions["predicted_index"].to_numpy()
    labels = list(range(len(class_names)))
    precision, recall, f1, support = sk.precision_recall_fscore_support(
        y, predicted, labels=labels, zero_division=0
    )
    one_hot = np.eye(len(labels))[y]
    out = {
        "accuracy": float(sk.accuracy_score(y, predicted)),
        "balanced_accuracy": float(sk.balanced_accuracy_score(y, predicted)),
        "log_loss": float(sk.log_loss(y, probabilities, labels=labels)),
        "expected_calibration_error": expected_calibration_error(y, probabilities),
        "errors": int((y != predicted).sum()),
        "test_images": int(len(y)),
        "confusion_matrix": sk.confusion_matrix(y, predicted, labels=labels).tolist(),
    }
    for average in ("macro", "weighted", "micro"):
        p, r, f, _ = sk.precision_recall_fscore_support(
            y, predicted, labels=labels, average=average, zero_division=0
        )
        out.update(
            {
                f"{average}_precision": float(p),
                f"{average}_recall": float(r),
                f"{average}_f1": float(f),
            }
        )
    per_class = {}
    for i, name in enumerate(class_names):
        both = bool(one_hot[:, i].any() and not one_hot[:, i].all())
        per_class[name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
            "roc_auc": float(sk.roc_auc_score(one_hot[:, i], probabilities[:, i]))
            if both
            else None,
            "average_precision": float(
                sk.average_precision_score(one_hot[:, i], probabilities[:, i])
            )
            if both
            else None,
        }
    out["per_class"] = per_class
    aucs = [v["roc_auc"] for v in per_class.values() if v["roc_auc"] is not None]
    out["macro_roc_auc"] = float(np.mean(aucs)) if aucs else None
    return out
