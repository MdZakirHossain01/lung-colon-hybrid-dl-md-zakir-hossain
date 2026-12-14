import numpy as np
import pandas as pd
import pytest

from lung_colon_hybrid.evaluate import compute_metrics, probability_columns
from lung_colon_hybrid.reporting import paper_matrix_metrics

NAMES = ["a", "b", "c", "d", "e"]


def test_multiclass_metrics_from_predictions():
    truth = [0, 0, 1, 2, 3, 4]
    predicted = [0, 1, 1, 2, 3, 4]
    probabilities = np.full((6, 5), 0.05)
    probabilities[np.arange(6), predicted] = 0.8
    frame = pd.DataFrame(probabilities, columns=probability_columns(NAMES))
    frame["true_index"], frame["predicted_index"] = truth, predicted
    out = compute_metrics(frame, NAMES)
    assert out["accuracy"] == pytest.approx(5 / 6)
    assert out["errors"] == 1
    assert out["per_class"]["a"]["recall"] == 0.5
    assert out["per_class"]["b"]["precision"] == 0.5
    assert out["micro_f1"] == pytest.approx(5 / 6)


def test_article_confusion_counts():
    implied = paper_matrix_metrics(NAMES)
    assert implied["accuracy"] == pytest.approx(0.99)
    # Printed precision for lung adenocarcinoma is 0.98; the counts give 491/505.
    assert implied["c"][0] == pytest.approx(491 / 505)
    assert round(implied["c"][0], 2) == 0.97
