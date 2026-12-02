"""Align measured 2025 carbon observations across the five logical sites."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "Data" / "carbon_train_measured_2025.csv"
OUTPUT = Path(__file__).resolve().parent

SITE_ORDER = ["IN-NE", "IN-NO", "IN-SO", "IN-EA", "IN-WE"]
GREEN_SITES = ["IN-NE", "IN-NO", "IN-SO"]
BROWN_SITES = ["IN-EA", "IN-WE"]


def main():
    npz_path = OUTPUT / "measured_carbon_aligned_2025.npz"
    manifest_path = OUTPUT / "measured_carbon_aligned_2025_manifest.json"

    if npz_path.exists() or manifest_path.exists():
        raise SystemExit("Output exists; refusing to overwrite it.")

    df = pd.read_csv(SOURCE)

    required = {"timestamp", "zone", "carbon_intensity"}
    if set(df.columns) != required:
        raise ValueError(f"Unexpected source columns: {df.columns.tolist()}")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True, errors="coerce"
    )
    df["carbon_intensity"] = pd.to_numeric(
        df["carbon_intensity"], errors="coerce"
    )

    if df["timestamp"].isna().any():
        raise ValueError("Invalid timestamps found.")
    if df["carbon_intensity"].isna().any():
        raise ValueError("Missing or invalid carbon values found in source rows.")
    if not np.isfinite(df["carbon_intensity"]).all():
        raise ValueError("Non-finite carbon values found.")
    if (df["carbon_intensity"] < 0).any():
        raise ValueError("Negative carbon intensity found.")
    if not set(df["zone"].unique()).issubset(set(SITE_ORDER)):
        raise ValueError("Unexpected zone identifier found.")
    if set(df["zone"].unique()) != set(SITE_ORDER):
        raise ValueError("One or more expected zones are absent.")
    if df["timestamp"].duplicated().any() and df.duplicated(
        ["timestamp", "zone"]
    ).any():
        raise ValueError("Duplicate timestamp-zone observations found.")

    if not (
        (df["timestamp"].dt.minute == 0)
        & (df["timestamp"].dt.second == 0)
        & (df["timestamp"].dt.microsecond == 0)
    ).all():
        raise ValueError("Source contains timestamps not aligned to whole hours.")

    pivot = df.pivot(
        index="timestamp",
        columns="zone",
        values="carbon_intensity",
    ).sort_index()

    full_index = pd.date_range(
        start=pivot.index.min(),
        end=pivot.index.max(),
        freq="h",
        tz="UTC",
    )
    aligned = pivot.reindex(index=full_index, columns=SITE_ORDER)

    site_values = aligned.to_numpy(dtype=np.float64)
    green_frame = aligned[GREEN_SITES]
    brown_frame = aligned[BROWN_SITES]

    green_complete = green_frame.notna().all(axis=1)
    brown_complete = brown_frame.notna().all(axis=1)

    green_values = green_frame.mean(axis=1).where(green_complete).to_numpy()
    brown_values = brown_frame.mean(axis=1).where(brown_complete).to_numpy()

    timestamps = full_index.astype(str).to_numpy()
    valid_site_rows = np.isfinite(site_values).all(axis=1)
    complete_group_rows = np.isfinite(green_values) & np.isfinite(brown_values)

    np.savez_compressed(
        npz_path,
        timestamps=timestamps,
        site_order=np.array(SITE_ORDER),
        site_values=site_values,
        green_values=green_values,
        brown_values=brown_values,
        valid_site_rows=valid_site_rows,
        complete_group_rows=complete_group_rows,
    )

    missing_by_site = {
        site: int(aligned[site].isna().sum())
        for site in SITE_ORDER
    }

    manifest = {
        "schema_version": "measured_carbon_aligned_v1",
        "source_file": str(SOURCE),
        "output_file": npz_path.name,
        "provenance": "MEASURED",
        "unit": "gCO2/kWh",
        "frequency": "1 hour",
        "timezone": "UTC",
        "site_order": SITE_ORDER,
        "green_group": GREEN_SITES,
        "brown_group": BROWN_SITES,
        "group_aggregation": "arithmetic mean; all member sites required",
        "total_hourly_rows": len(full_index),
        "complete_five_site_hours": int(valid_site_rows.sum()),
        "complete_green_brown_hours": int(complete_group_rows.sum()),
        "missing_hours_by_site": missing_by_site,
        "missing_values_preserved_as": "NaN",
        "interpolation": False,
        "future_leakage_policy": (
            "Actual future observations are for reward/evaluation only; "
            "never use them as policy forecast inputs."
        ),
    }

    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Measured carbon alignment: PASS")
    print("Hourly rows:", len(full_index))
    print("Complete five-site hours:", int(valid_site_rows.sum()))
    print("Complete GREEN+BROWN hours:", int(complete_group_rows.sum()))
    print("Missing hours by site:", missing_by_site)
    print("NPZ:", npz_path)
    print("Manifest:", manifest_path)
    print("Provenance: MEASURED")


if __name__ == "__main__":
    main()
