"""Training loop shared by the proposed model, its ablations and the baselines."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn

from .config import Config
from .data import file_sha256
from .evaluate import compute_metrics, probability_columns
from .models import BASELINES, DualCNN, build_baseline
from .prepare import load_manifest
from .transforms import augment, normalize, to_float

PRIMARY = "dual_cnn"


@dataclass(frozen=True)
class Run:
    model: str
    split_column: str = "split"
    branches: str = "both"
    normalization: str = "minmax"
    pretrained: bool = False
    epochs: int = 25
    learning_rate: float = 1e-4


def run_table(cfg: Config) -> dict[str, Run]:
    training = cfg.project["training"]
    base = Run(
        "dual_cnn",
        normalization=training["normalization"],
        epochs=training["epochs"],
        learning_rate=training["learning_rate"],
    )
    runs = {
        PRIMARY: base,
        "dual_cnn__random_split": Run(**{**vars(base), "split_column": "split_random"}),
        "dual_cnn__branch_3x3": Run(**{**vars(base), "branches": "a"}),
        "dual_cnn__branch_5x5": Run(**{**vars(base), "branches": "b"}),
        "dual_cnn__zscore": Run(**{**vars(base), "normalization": "zscore"}),
    }
    for name in BASELINES:
        spec = cfg.baselines[name]
        runs[name] = Run(
            name,
            pretrained=spec["pretrained"],
            epochs=spec["epochs"],
            learning_rate=spec["learning_rate"],
            normalization="imagenet" if spec["pretrained"] else training["normalization"],
        )
    return runs


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(cfg: Config, run: Run, pretrained: bool | None = None) -> nn.Module:
    if run.model == "dual_cnn":
        return DualCNN(**cfg.hybrid["model"], branches=run.branches)
    return build_baseline(
        run.model,
        len(cfg.class_names),
        run.pretrained if pretrained is None else pretrained,
    )


def fetch(pixels: np.ndarray, rows: np.ndarray, device: str) -> torch.Tensor:
    return to_float(torch.from_numpy(np.array(pixels[rows])).to(device, non_blocking=True))


def channel_stats(pixels: np.ndarray, rows: np.ndarray, chunk: int = 512) -> tuple:
    """Per-channel mean and standard deviation of the training images only."""
    total, square, count = np.zeros(3), np.zeros(3), 0
    for start in range(0, len(rows), chunk):
        block = np.asarray(pixels[rows[start : start + chunk]], dtype=np.float64) / 255.0
        total += block.sum((0, 1, 2))
        square += (block**2).sum((0, 1, 2))
        count += block.shape[0] * block.shape[1] * block.shape[2]
    mean = total / count
    return tuple(mean.tolist()), tuple(np.sqrt(square / count - mean**2).tolist())


@torch.no_grad()
def predict(model, pixels, rows, device, mode, stats, amp, batch=64):
    """Return (probabilities, mean cross-entropy-ready logits) for the given rows."""
    model.eval()
    logits = []
    for start in range(0, len(rows), batch):
        x = normalize(fetch(pixels, rows[start : start + batch], device), mode, stats)
        with torch.autocast(device, enabled=amp):
            logits.append(model(x).float().cpu())
    logits = torch.cat(logits)
    return logits.softmax(1).numpy(), logits


def prediction_frame(cfg, manifest, rows, probabilities, run_id, part, checkpoint):
    frame = manifest.iloc[rows][["sample_id", "path", "group_id"]].reset_index(drop=True)
    frame["split"] = part
    frame["seed"] = cfg.seed
    frame["model"] = run_id
    frame["checkpoint"] = checkpoint
    frame["true_index"] = manifest["class_index"].to_numpy()[rows]
    frame["predicted_index"] = probabilities.argmax(1)
    frame[probability_columns(cfg.class_names)] = probabilities
    return frame


def train_run(cfg: Config, run_id: str, device: str | None = None, log=print) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    run = run_table(cfg)[run_id]
    training = cfg.project["training"]
    amp = bool(training["amp"]) and device == "cuda"
    seed_everything(cfg.seed)
    manifest, pixels, audit = load_manifest(cfg)
    parts = manifest[run.split_column].to_numpy()
    rows = {p: np.flatnonzero(parts == p) for p in ("train", "validation", "test")}
    labels = manifest["class_index"].to_numpy().copy()
    targets = torch.from_numpy(labels).long()
    stats = channel_stats(pixels, rows["train"]) if run.normalization == "zscore" else None

    model = build_model(cfg, run).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(
        trainable, lr=run.learning_rate, weight_decay=training["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=training["lr_factor"],
        patience=training["lr_patience"],
    )
    weight = None
    if training["class_weights"]:
        counts = np.bincount(labels[rows["train"]], minlength=len(cfg.class_names))
        weight = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    scaler = torch.amp.GradScaler(device, enabled=amp)
    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    order_rng = np.random.default_rng(cfg.seed)

    checkpoint = cfg.path("artifacts", "checkpoints", f"best_{run_id}.pt")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    history, best, stale = [], -1.0, 0
    batch = training["batch_size"]
    for epoch in range(1, run.epochs + 1):
        started = time.time()
        model.train()
        order = order_rng.permutation(rows["train"])
        total_loss, correct = 0.0, 0
        for start in range(0, len(order), batch):
            index = order[start : start + batch]
            x = augment(fetch(pixels, index, device), cfg.project["augmentation"], generator)
            x = normalize(x, run.normalization, stats)
            y = targets[index].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, enabled=amp):
                logits = model(x)
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(index)
            correct += int((logits.argmax(1) == y).sum())
        probabilities, logits = predict(
            model, pixels, rows["validation"], device, run.normalization, stats, amp
        )
        truth = targets[rows["validation"]]
        score = f1_score(truth.numpy(), probabilities.argmax(1), average="macro")
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / len(order),
                "train_accuracy": correct / len(order),
                "validation_loss": float(nn.functional.cross_entropy(logits, truth)),
                "validation_accuracy": float((probabilities.argmax(1) == truth.numpy()).mean()),
                "validation_macro_f1": float(score),
                "learning_rate": optimizer.param_groups[0]["lr"],
                "seconds": round(time.time() - started, 1),
            }
        )
        h = history[-1]
        log(
            f"{run_id} epoch {epoch}/{run.epochs} loss {h['train_loss']:.4f} "
            f"val_acc {h['validation_accuracy']:.4f} val_f1 {score:.4f} {h['seconds']}s"
        )
        scheduler.step(score)
        if score > best:
            best, stale = score, 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "run_id": run_id,
                    "run": vars(run),
                    "seed": cfg.seed,
                    "class_names": cfg.class_names,
                    "split_column": run.split_column,
                    "normalization_stats": stats,
                    "epoch": epoch,
                    "validation_macro_f1": float(score),
                    "dataset_sha256": audit["dataset_sha256"],
                    "config": {"training": training, "model": cfg.hybrid["model"]},
                },
                checkpoint,
            )
        else:
            stale += 1
            if stale >= training["early_stopping_patience"]:
                break

    metrics_dir = cfg.path("artifacts", "metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(metrics_dir / f"{run_id}_history.csv", index=False)
    summary = evaluate_checkpoint(cfg, checkpoint, device)
    summary.update(
        {
            "epochs_run": len(history),
            "best_validation_macro_f1": best,
            "training_seconds": round(sum(h["seconds"] for h in history), 1),
            "parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in trainable),
        }
    )
    (metrics_dir / f"{run_id}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    log(f"{run_id} test accuracy {summary['accuracy']:.4f} macro_f1 {summary['macro_f1']:.4f}")
    return summary


def load_checkpoint(cfg: Config, path, device: str = "cpu"):
    """Rebuild the model stored in a checkpoint. Only load checkpoints you created."""
    state = torch.load(path, map_location=device, weights_only=True)
    if state["class_names"] != cfg.class_names:
        raise ValueError("checkpoint class order differs from the configuration")
    model = build_model(cfg, Run(**state["run"]), pretrained=False)
    model.load_state_dict(state["state_dict"])
    return model.to(device).eval(), state


def evaluate_checkpoint(cfg: Config, path, device: str | None = None) -> dict:
    """Predict the held-out partitions, save the predictions and compute test metrics."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, state = load_checkpoint(cfg, path, device)
    manifest, pixels, audit = load_manifest(cfg)
    run_id, run = state["run_id"], Run(**state["run"])
    digest = file_sha256(path)
    out_dir = cfg.path("artifacts", "predictions")
    out_dir.mkdir(parents=True, exist_ok=True)
    for part in ("validation", "test"):
        rows = np.flatnonzero(manifest[run.split_column].to_numpy() == part)
        probabilities, _ = predict(
            model,
            pixels,
            rows,
            device,
            run.normalization,
            state["normalization_stats"],
            amp=False,
        )
        frame = prediction_frame(cfg, manifest, rows, probabilities, run_id, part, digest)
        frame.to_csv(out_dir / f"{run_id}_{part}.csv", index=False, float_format="%.7g")
    summary = compute_metrics(frame, cfg.class_names)
    summary.update(
        {
            "run_id": run_id,
            "split_protocol": "group" if run.split_column == "split" else "random",
            "checkpoint_sha256": digest,
            "best_epoch": state["epoch"],
            "dataset_sha256": audit["dataset_sha256"],
        }
    )
    return summary
