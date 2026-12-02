import argparse
import os
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_FILE = ROOT / "data" / "carbon_live_observations.csv"
MEASURED_OUTPUT_FILE = ROOT / "data" / "carbon_measured_observations.csv"

API_URL = (
    "https://api.electricitymaps.com/v5/"
    "carbon-intensity/actuals/range"
)

ZONES = ["IN-EA", "IN-NE", "IN-NO", "IN-SO", "IN-WE"]

COLUMNS = [
    "timestamp",
    "zone",
    "carbon_intensity",
    "updated_at",
    "source",
    "is_estimated",
    "estimation_method",
    "is_resampled",
    "fetched_at",
]


def fetch_zone(
    session,
    zone,
    start,
    end,
    disable_estimations=False,
):
    params = {
        "zone": zone,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "temporalGranularity": "hourly",
        "resamplingMethod": "NONE",
        "emissionFactorType": "direct",
        "flowTraced": "true",
        "disableEstimations": (
            "true" if disable_estimations else "false"
        ),
    }

    response = session.get(
        API_URL,
        params=params,
        timeout=30,
    )
    response.raise_for_status()

    records = response.json().get("data") or []
    fetched_at = datetime.now(timezone.utc).isoformat()

    rows = []

    for record in records:
        value = record.get("value")
        is_estimated = record.get("isEstimated")

        if value is None:
            continue

        value = float(value)

        if not pd.notna(value) or value < 0:
            continue

        # Measured stream requires explicit provider confirmation.
        if disable_estimations and is_estimated is not False:
            continue

        rows.append({
            "timestamp": pd.to_datetime(
                record["datetime"], utc=True
            ).isoformat(),
            "zone": zone,
            "carbon_intensity": value,
            "updated_at": record.get("updatedAt"),
            "source": record.get("source"),
            "is_estimated": is_estimated,
            "estimation_method": record.get("estimationMethod"),
            "is_resampled": record.get("isResampled"),
            "fetched_at": fetched_at,
        })

    measured_count = sum(
        row["is_estimated"] is False for row in rows
    )
    estimated_count = sum(
        row["is_estimated"] is True for row in rows
    )

    stream_name = (
        "measured-only" if disable_estimations
        else "monitoring"
    )

    print(
        f"{zone} [{stream_name}]: "
        f"received={len(records)}, "
        f"saved={len(rows)}, "
        f"measured={measured_count}, "
        f"estimated={estimated_count}"
    )

    return rows


def merge_and_write(output_file, rows, measured_only=False):
    if not rows:
        return 0

    new_data = pd.DataFrame(rows, columns=COLUMNS)

    output_file.parent.mkdir(parents=True, exist_ok=True)

    if output_file.exists():
        old_data = pd.read_csv(output_file)

        for column in COLUMNS:
            if column not in old_data.columns:
                old_data[column] = None

        old_data = old_data[COLUMNS]

        combined = pd.concat(
            [old_data, new_data],
            ignore_index=True,
        )
    else:
        combined = new_data

    combined["timestamp"] = pd.to_datetime(
        combined["timestamp"], utc=True, errors="coerce"
    )
    combined["updated_at"] = pd.to_datetime(
        combined["updated_at"], utc=True, errors="coerce"
    )
    combined["carbon_intensity"] = pd.to_numeric(
        combined["carbon_intensity"], errors="coerce"
    )

    combined = combined.dropna(
        subset=["timestamp", "zone", "carbon_intensity"]
    )

    if measured_only:
        # Accept only explicit boolean False or string "false".
        # Unknown, missing and estimated provenance is rejected.
        flags = (
            combined["is_estimated"]
            .astype(str)
            .str.strip()
            .str.lower()
        )
        combined = combined[flags == "false"].copy()

    # Keep the most recently updated version of each zone/hour.
    combined = combined.sort_values(
        ["timestamp", "zone", "updated_at", "fetched_at"],
        na_position="first",
    )

    combined = combined.drop_duplicates(
        subset=["timestamp", "zone"],
        keep="last",
    )

    combined = combined.sort_values(
        ["timestamp", "zone"]
    )

    # Atomic replacement prevents partially written CSV files.
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".csv",
            prefix="carbon_",
            dir=output_file.parent,
            delete=False,
            newline="",
        ) as temporary:
            temp_path = Path(temporary.name)
            combined.to_csv(temporary, index=False)

        os.replace(temp_path, output_file)

    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()

    return len(combined)


def collect(hours):
    token = os.environ.get("EMAPS_TOKEN", "").strip()

    if not token:
        raise RuntimeError(
            "EMAPS_TOKEN is not set in this terminal."
        )

    end = datetime.now(timezone.utc).replace(
        minute=0, second=0, microsecond=0
    )
    start = end - timedelta(hours=hours - 1)

    print(
        f"\nCollection window: "
        f"{start.isoformat()} to {end.isoformat()}"
    )

    session = requests.Session()
    session.headers.update({"auth-token": token})

    # Stream 1: retain measured and estimated observations.
    print("\n=== Monitoring stream ===")

    monitoring_rows = []

    for zone in ZONES:
        monitoring_rows.extend(
            fetch_zone(
                session,
                zone,
                start,
                end,
                disable_estimations=False,
            )
        )

    if not monitoring_rows:
        raise RuntimeError(
            "Monitoring API returned no usable observations."
        )

    monitoring_count = merge_and_write(
        OUTPUT_FILE,
        monitoring_rows,
        measured_only=False,
    )

    print("\nMonitoring stream updated.")
    print("Output:", OUTPUT_FILE)
    print("Total stored observations:", monitoring_count)

    # Stream 2: retrieve measured observations only.
    print("\n=== Measured-only stream ===")

    measured_rows = []

    for zone in ZONES:
        measured_rows.extend(
            fetch_zone(
                session,
                zone,
                start,
                end,
                disable_estimations=True,
            )
        )

    if measured_rows:
        measured_count = merge_and_write(
            MEASURED_OUTPUT_FILE,
            measured_rows,
            measured_only=True,
        )

        print("\nMeasured-only stream updated.")
        print("Output:", MEASURED_OUTPUT_FILE)
        print("Total stored observations:", measured_count)

    else:
        print(
            "\nNo measured observations returned in this "
            "collection window."
        )
        print(
            "Existing measured-only CSV has been preserved."
        )

    print("\nCollection completed.")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Collect Electricity Maps carbon-intensity actuals "
            "into separate monitoring and measured-only datasets."
        )
    )

    parser.add_argument(
        "--bootstrap-hours",
        type=int,
        default=168,
        help=(
            "Historical window to fetch on each collection "
            "(default: 168; maximum: 240)."
        ),
    )

    parser.add_argument(
        "--interval-minutes",
        type=float,
        default=15,
    )

    parser.add_argument(
        "--once",
        action="store_true",
        help="Collect once and exit.",
    )

    args = parser.parse_args()

    if args.bootstrap_hours < 1 or args.bootstrap_hours > 240:
        parser.error(
            "--bootstrap-hours must be between 1 and 240."
        )

    if args.interval_minutes <= 0:
        parser.error("--interval-minutes must be positive.")

    while True:
        try:
            collect(args.bootstrap_hours)

        except KeyboardInterrupt:
            print("\nCollector stopped.")
            break

        except Exception as exc:
            print(f"\nCollection failed: {exc}")

        if args.once:
            break

        print(
            f"\nNext collection in {args.interval_minutes} minutes."
        )

        try:
            time.sleep(args.interval_minutes * 60)

        except KeyboardInterrupt:
            print("\nCollector stopped.")
            break


if __name__ == "__main__":
    main()
