"""Offline end-to-end run on the synthetic images."""

import numpy as np
import pandas as pd
import torch

from lung_colon_hybrid import prepare as prepare_module
from lung_colon_hybrid.plots import make_figures
from lung_colon_hybrid.reductions import run_reductions
from lung_colon_hybrid.reporting import make_tables
from lung_colon_hybrid.train import evaluate_checkpoint, train_run


def test_end_to_end(project, monkeypatch):
    def fake_features(pixels, device, batch=96):
        small = pixels[:, ::8, ::8].reshape(len(pixels), -1).astype(np.float32)
        return np.stack([small] * 4)

    monkeypatch.setattr(prepare_module, "retrieval_features", fake_features)
    torch.set_num_threads(2)
    audit = prepare_module.prepare(project, device="cpu", log=lambda *_: None)
    assert audit["leakage_group_split"]["group_id_in_several_partitions"] == 0

    summary = train_run(project, "dual_cnn", device="cpu", log=lambda *_: None)
    checkpoint = project.path("artifacts", "checkpoints", "best_dual_cnn.pt")
    again = evaluate_checkpoint(project, checkpoint, device="cpu")
    assert again["confusion_matrix"] == summary["confusion_matrix"]
    predictions = pd.read_csv(project.path("artifacts", "predictions", "dual_cnn_test.csv"))
    assert {"sample_id", "split", "seed", "model", "checkpoint"} <= set(predictions.columns)

    run_reductions(project, device="cpu", log=lambda *_: None)
    make_tables(project)
    make_figures(project)
    assert len(list(project.path("tables").glob("table_*.csv"))) == 13
    pngs = sorted(p.stem for p in project.path("figures").glob("*.png"))
    assert len(pngs) == 14
    assert all(project.path("figures", f"{n}.json").is_file() for n in pngs)
