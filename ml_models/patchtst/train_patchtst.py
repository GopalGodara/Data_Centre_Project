
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from environment.cluster_zones import cluster_zones
from ml_models.patchtst.patchtst_model import PatchTST


CSV_PATH = ROOT / "Data" / "carbon_train_measured_2025.csv"
ARTIFACT_ROOT = ROOT / "Artifacts" / "patchtst_measured_2025"

CONTEXT_LENGTH = 168
FORECAST_HORIZON = 24

MODEL_CONFIG = {
    "context_length": CONTEXT_LENGTH,
    "patch_length": 24,
    "patch_stride": 12,
    "forecast_horizon": FORECAST_HORIZON,
    "d_model": 64,
    "n_heads": 4,
    "num_layers": 3,
    "dropout": 0.1,
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_cluster_series(csv_path):
    """Derive GREEN/BROWN memberships using the canonical clustering code."""
    green_zones, brown_zones, contrast = cluster_zones(csv_path=csv_path)

    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True, errors="coerce"
    )
    df["carbon_intensity"] = pd.to_numeric(
        df["carbon_intensity"], errors="coerce"
    )

    df = df.dropna(subset=["timestamp", "zone", "carbon_intensity"])

    if (df["carbon_intensity"] < 0).any():
        raise ValueError("Carbon intensity contains negative values")

    df = df.sort_values("timestamp")

    result = {}

    for name, zones in (
        ("green", green_zones),
        ("brown", brown_zones),
    ):
        subset = df[df["zone"].isin(zones)]

        # Average only when every member zone has a measured observation.
        zone_matrix = (
            subset.pivot(
                index="timestamp",
                columns="zone",
                values="carbon_intensity",
            )
            .reindex(columns=zones)
            .sort_index()
        )

        series = zone_matrix.mean(axis=1).where(
            zone_matrix.notna().all(axis=1)
        )

        if series.empty:
            raise ValueError(f"No observations for {name} cluster")

        expected = pd.date_range(
            start=series.index.min(),
            end=series.index.max(),
            freq="h",
            tz="UTC",
        )

        series = series.reindex(expected)

        if len(series) < CONTEXT_LENGTH + FORECAST_HORIZON + 100:
            raise ValueError(f"Insufficient history for {name} cluster")

        result[name] = {
            "values": series.to_numpy(dtype=np.float32),
            "timestamps": series.index,
            "zones": list(zones),
        }

    return result, float(contrast)


def make_windows(values, target_start, target_end):
    """
    Each target window must lie entirely inside its assigned split.
    Earlier observations may be used as historical context.
    """
    x, y = [], []

    first_start = max(CONTEXT_LENGTH, target_start)

    for target in range(
        first_start,
        target_end - FORECAST_HORIZON + 1,
    ):
        context = values[target - CONTEXT_LENGTH:target]
        forecast = values[target:target + FORECAST_HORIZON]

        if not (
            np.isfinite(context).all()
            and np.isfinite(forecast).all()
        ):
            continue

        x.append(context)
        y.append(forecast)

    if not x:
        raise ValueError("No windows available for a data split")

    return (
        torch.tensor(np.asarray(x), dtype=torch.float32),
        torch.tensor(np.asarray(y), dtype=torch.float32),
    )


def evaluate(model, loader, device):
    model.eval()
    predictions, actuals = [], []

    with torch.no_grad():
        for x, y in loader:
            output = model(x.to(device))
            predictions.append(output.cpu().numpy())
            actuals.append(y.numpy())

    pred = np.concatenate(predictions)
    truth = np.concatenate(actuals)

    mae = float(np.mean(np.abs(pred - truth)))
    rmse = float(np.sqrt(np.mean((pred - truth) ** 2)))

    return mae, rmse, pred, truth


def train_cluster(name, cluster, epochs, batch_size, patience, seed):
    values = cluster["values"]
    timestamps = cluster["timestamps"]

    total = len(values)
    train_end = int(total * 0.70)
    val_end = int(total * 0.85)

    train_x, train_y = make_windows(values, CONTEXT_LENGTH, train_end)
    val_x, val_y = make_windows(values, train_end, val_end)
    test_x, test_y = make_windows(values, val_end, total)

    train_loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        TensorDataset(val_x, val_y),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        TensorDataset(test_x, test_y),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device("cpu")
    model = PatchTST(**MODEL_CONFIG).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,
    )
    criterion = nn.SmoothL1Loss()

    output_dir = ARTIFACT_ROOT / f"patchtst_{name}"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_model.pt"

    best_val_mae = float("inf")
    best_state = None
    epochs_without_improvement = 0

    print(f"\n{'=' * 60}")
    print(f"Training {name.upper()} PatchTST")
    print(f"Zones: {cluster['zones']}")
    print(
        f"Windows: train={len(train_x)}, "
        f"validation={len(val_x)}, test={len(test_x)}"
    )
    print(f"Training on: {device}")
    print(f"{'=' * 60}")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        samples = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            loss = criterion(prediction, y)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )

            optimizer.step()

            running_loss += loss.item() * len(x)
            samples += len(x)

        train_loss = running_loss / samples
        val_mae, _, _, _ = evaluate(model, val_loader, device)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.3f} | "
            f"val_MAE={val_mae:.3f} gCO2/kWh"
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": best_state,
                    "model_config": MODEL_CONFIG,
                    "cluster": name,
                    "zones": cluster["zones"],
                    "context_length": CONTEXT_LENGTH,
                    "forecast_horizon": FORECAST_HORIZON,
                    "training_end": str(timestamps[train_end - 1]),
                    "validation_end": str(timestamps[val_end - 1]),
                    "dataset_end": str(timestamps[-1]),
                    "best_validation_mae": best_val_mae,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch}")
            break

    if best_state is None:
        raise RuntimeError(f"{name} training did not produce a checkpoint")

    model.load_state_dict(best_state)

    test_mae, test_rmse, predictions, actuals = evaluate(
        model, test_loader, device
    )

    # Persistence baseline: predict every future hour using the last
    # observed value from the 168-hour input context.
    baseline = test_x.numpy()[:, -1:]
    baseline = np.repeat(baseline, FORECAST_HORIZON, axis=1)

    baseline_mae = float(np.mean(np.abs(baseline - actuals)))
    baseline_rmse = float(
        np.sqrt(np.mean((baseline - actuals) ** 2))
    )

    metrics = {
        "cluster": name,
        "zones": cluster["zones"],
        "train_windows": len(train_x),
        "validation_windows": len(val_x),
        "test_windows": len(test_x),
        "best_validation_mae_gco2_kwh": best_val_mae,
        "test_mae_gco2_kwh": test_mae,
        "test_rmse_gco2_kwh": test_rmse,
        "persistence_test_mae_gco2_kwh": baseline_mae,
        "persistence_test_rmse_gco2_kwh": baseline_rmse,
        "beats_persistence_mae": test_mae < baseline_mae,
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "test_period_start": str(timestamps[val_end]),
        "test_period_end": str(timestamps[-1]),
    }

    # Update the checkpoint with final test metrics.
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    checkpoint["test_metrics"] = metrics
    torch.save(checkpoint, checkpoint_path)

    with open(output_dir / "metrics.json", "w") as file:
        json.dump(metrics, file, indent=2)

    print(f"\n{name.upper()} TEST RESULTS")
    print(f"PatchTST MAE:     {test_mae:.3f} gCO2/kWh")
    print(f"Persistence MAE:  {baseline_mae:.3f} gCO2/kWh")
    print(f"PatchTST RMSE:    {test_rmse:.3f} gCO2/kWh")
    print(f"Persistence RMSE: {baseline_rmse:.3f} gCO2/kWh")
    print(f"Beats baseline:   {test_mae < baseline_mae}")
    print(f"Checkpoint:       {checkpoint_path}")

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("epochs, batch-size and patience must be positive")

    set_seed(args.seed)

    print(f"Dataset: {CSV_PATH}")
    clusters, contrast = load_cluster_series(CSV_PATH)

    print(f"\nGREEN/BROWN carbon contrast: {contrast:.2f} gCO2/kWh")

    results = {}

    for name in ("green", "brown"):
        results[name] = train_cluster(
            name,
            clusters[name],
            args.epochs,
            args.batch_size,
            args.patience,
            args.seed,
        )

    summary_path = ARTIFACT_ROOT / "patchtst_training_summary.json"
    with open(summary_path, "w") as file:
        json.dump(
            {
                "dataset": str(CSV_PATH.relative_to(ROOT)),
                "dataset_end": str(
                    clusters["green"]["timestamps"][-1]
                ),
                "context_hours": CONTEXT_LENGTH,
                "forecast_horizon_hours": FORECAST_HORIZON,
                "cluster_contrast_gco2_kwh": contrast,
                "results": results,
            },
            file,
            indent=2,
        )

    print(f"\nTraining summary: {summary_path}")


if __name__ == "__main__":
    main()
