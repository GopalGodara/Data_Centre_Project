
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml_models.patchtst.patchtst_model import PatchTST
from integration.carbon_redis_publisher import CarbonRedisPublisher


CSV_PATH = ROOT / "data" / "carbon_measured_observations.csv"

# Preserve the original operational checkpoint location as the default.
DEFAULT_ARTIFACT_ROOT = ROOT / "artifacts"

CONTEXT_LENGTH = 168
FORECAST_HORIZON = 24

DEVICE = torch.device("cpu")


def load_model(cluster_name, artifact_root):
    checkpoint_path = (
        artifact_root / f"patchtst_{cluster_name}" / "best_model.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Missing {cluster_name} checkpoint: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True,
    )

    model = PatchTST(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model, checkpoint



def load_latest_cluster_window(zones, max_age_hours):
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Carbon dataset not found: {CSV_PATH}"
        )

    df = pd.read_csv(CSV_PATH)

    required = {
        "timestamp",
        "zone",
        "carbon_intensity",
        "is_estimated",
    }
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Measured-only dataset missing columns: "
            f"{sorted(missing)}"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True, errors="coerce"
    )
    df["carbon_intensity"] = pd.to_numeric(
        df["carbon_intensity"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "timestamp",
            "zone",
            "carbon_intensity",
            "is_estimated",
        ]
    )

    if (df["carbon_intensity"] < 0).any():
        raise ValueError("Negative carbon intensity found")

    subset = df[df["zone"].isin(zones)].copy()

    if subset.empty:
        raise ValueError(
            f"No observations found for zones {zones}"
        )

    if subset.duplicated(["timestamp", "zone"]).any():
        raise ValueError(
            f"Duplicate timestamp-zone observations found "
            f"for {zones}"
        )

    # Require explicit and recognisable provenance.
    estimated_flags = (
        subset["is_estimated"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    valid_flags = {"true", "false"}
    invalid_flags = set(estimated_flags.unique()) - valid_flags

    if invalid_flags:
        raise ValueError(
            "Unrecognised is_estimated values: "
            f"{sorted(invalid_flags)}"
        )

    subset["is_estimated"] = estimated_flags.eq("true")

    # Keep estimated observations for diagnostics, but never
    # allow them into the measured-trained PatchTST input.
    measured_subset = subset[
        ~subset["is_estimated"]
    ].copy()

    if measured_subset.empty:
        raise ValueError(
            f"No measured observations found for zones {zones}"
        )

    # Match complete-zone aggregation used during training.
    zone_matrix = (
        measured_subset.pivot(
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

    # Select the latest timestamp with complete measured
    # observations across every zone.
    complete_series = series.dropna()

    if complete_series.empty:
        raise ValueError(
            f"No complete measured observations found "
            f"for zones {zones}"
        )

    latest_timestamp = complete_series.index.max()

    now = pd.Timestamp.now(tz="UTC")
    age_hours = (
        now - latest_timestamp
    ).total_seconds() / 3600

    if age_hours < -0.01:
        raise ValueError(
            f"Latest measured observation is unexpectedly "
            f"in the future: {latest_timestamp}"
        )

    if age_hours > max_age_hours:
        raise ValueError(
            f"Latest measured {zones} observation is stale: "
            f"{latest_timestamp}, age={age_hours:.1f} hours "
            f"(maximum {max_age_hours})"
        )

    expected = pd.date_range(
        end=latest_timestamp,
        periods=CONTEXT_LENGTH,
        freq="h",
        tz="UTC",
    )

    window = series.reindex(expected)

    if window.isna().any():
        raise ValueError(
            f"Missing measured hourly observations in the "
            f"latest {CONTEXT_LENGTH}-hour window for {zones}"
        )

    values = window.to_numpy(dtype=np.float32)

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite measured carbon observations found"
        )

    # Diagnostic only: count estimated records in the same
    # time window. They are never used in model input.
    estimated_count = int(
        (
            subset["is_estimated"]
            & subset["timestamp"].isin(expected)
        ).sum()
    )

    return (
        values,
        float(values[-1]),
        latest_timestamp,
        estimated_count,
    )



def forecast(model, values):
    x = torch.tensor(
        values.reshape(1, CONTEXT_LENGTH),
        dtype=torch.float32,
        device=DEVICE,
    )

    with torch.no_grad():
        result = model(x).squeeze(0).cpu().numpy()

    if result.shape != (FORECAST_HORIZON,):
        raise ValueError(
            f"Unexpected forecast shape: {result.shape}"
        )

    if not np.isfinite(result).all():
        raise ValueError(
            "Model generated non-finite forecasts"
        )

    return np.maximum(result, 0.0).astype(float).tolist()


def run_once(
    publisher,
    models,
    checkpoints,
    max_age_hours,
    dry_run=False,
):
    current = {}
    forecasts = {}
    estimated_counts = {}

    latest_timestamps = []

    for name in ("green", "brown"):
        zones = checkpoints[name]["zones"]

        (
            values,
            current_value,
            timestamp,
            estimated_count,
        ) = load_latest_cluster_window(
            zones, max_age_hours
        )

        current[name] = current_value
        estimated_counts[name] = estimated_count
        latest_timestamps.append(timestamp)

        forecasts[name] = forecast(
            models[name], values
        )

    if latest_timestamps[0] != latest_timestamps[1]:
        raise ValueError(
            "GREEN and BROWN latest timestamps differ: "
            f"{latest_timestamps}"
        )

    # Dry-run mode deliberately does not publish to Redis.
    if not dry_run:
        published_at = datetime.now(timezone.utc)

        publisher.publish_snapshot(
            current_green=current["green"],
            current_brown=current["brown"],
            forecast_green=forecasts["green"],
            forecast_brown=forecasts["brown"],
            observation_timestamp=latest_timestamps[0],
            published_at=published_at,
            forecast_source="PATCHTST",
            allow_persistence_forecast=False,
        )

    result = {
        "mode": "DRY_RUN" if dry_run else "REDIS_PUBLICATION",
        "published_at": (
            None if dry_run
            else published_at.isoformat()
        ),
        "observation_timestamp": latest_timestamps[0].isoformat(),
        "current_green_gco2_kwh": current["green"],
        "current_brown_gco2_kwh": current["brown"],
        "forecast_green_gco2_kwh": forecasts["green"],
        "forecast_brown_gco2_kwh": forecasts["brown"],
        "estimated_observations_in_168h": {
            "green": estimated_counts["green"],
            "brown": estimated_counts["brown"],
        },
    }

    print(json.dumps(result, indent=2))

    if dry_run:
        print("DRY RUN: forecasts generated; Redis was not modified.")
    else:
        print("Published 24-hour GREEN/BROWN forecasts to Redis.")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--interval-minutes",
        type=float,
        default=15,
    )

    parser.add_argument(
        "--max-data-age-hours",
        type=float,
        default=2,
    )

    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=DEFAULT_ARTIFACT_ROOT,
        help="Directory containing patchtst_green and patchtst_brown",
    )

    parser.add_argument(
        "--once",
        action="store_true",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run inference without publishing to Redis",
    )

    args = parser.parse_args()

    if (
        args.interval_minutes <= 0
        or args.max_data_age_hours <= 0
    ):
        parser.error(
            "Interval and maximum data age must be positive"
        )

    artifact_root = args.artifact_root.expanduser()

    if not artifact_root.is_absolute():
        artifact_root = ROOT / artifact_root

    if not artifact_root.exists():
        parser.error(
            f"Artifact directory does not exist: {artifact_root}"
        )

    publisher = None

    if not args.dry_run:
        if not os.environ.get("REDIS_URL", "").strip():
            parser.error(
                "Set REDIS_URL before starting the forecaster"
            )

        publisher = CarbonRedisPublisher.from_env()

    models = {}
    checkpoints = {}

    for name in ("green", "brown"):
        models[name], checkpoints[name] = load_model(
            name, artifact_root
        )

        if (
            checkpoints[name]["zones"]
            != checkpoints[name]["test_metrics"]["zones"]
        ):
            raise ValueError(
                f"{name} checkpoint zone metadata is inconsistent"
            )

    print("GREEN/BROWN PatchTST checkpoints loaded.")
    print(f"Artifact root: {artifact_root}")
    print(f"Dry-run mode: {args.dry_run}")

    while True:
        try:
            run_once(
                publisher,
                models,
                checkpoints,
                args.max_data_age_hours,
                dry_run=args.dry_run,
            )

        except KeyboardInterrupt:
            print("\nPatchTST forecaster stopped.")
            break

        except Exception as exc:
            print(f"Forecast not published: {exc}")

        if args.once:
            break

        time.sleep(args.interval_minutes * 60)


if __name__ == "__main__":
    main()
