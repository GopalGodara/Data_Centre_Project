"""Download measured-only historical Electricity Maps carbon intensity."""

import argparse
import os
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "Data" / "carbon_historical_measured_raw.csv"
API_URL = "https://api.electricitymaps.com/v5/carbon-intensity/actuals/range"

ZONES = ["IN-EA", "IN-NE", "IN-NO", "IN-SO", "IN-WE"]

COLUMNS = [
    "timestamp", "zone", "carbon_intensity", "updated_at", "source",
    "is_estimated", "estimation_method", "is_resampled", "fetched_at",
]


def utc_datetime(value):
    dt = pd.Timestamp(value)
    if dt.tzinfo is None:
        dt = dt.tz_localize("UTC")
    else:
        dt = dt.tz_convert("UTC")
    return dt.to_pydatetime()


def make_session(token):
    session = requests.Session()
    session.headers.update({"auth-token": token})
    retry = Retry(
        total=5,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    return session


def fetch_window(session, zone, start, end):
    params = {
        "zone": zone,
        "start": start.isoformat().replace("+00:00", "Z"),
        "end": end.isoformat().replace("+00:00", "Z"),
        "temporalGranularity": "hourly",
        "resamplingMethod": "NONE",
        "emissionFactorType": "direct",
        "flowTraced": "true",
        "disableEstimations": "true",
    }

    response = session.get(API_URL, params=params, timeout=45)
    response.raise_for_status()
    payload = response.json()

    rows = []
    fetched_at = datetime.now(timezone.utc).isoformat()

    for item in payload.get("data", []):
        # Strictly measured-only: do not accept missing/true estimation flags.
        if item.get("isEstimated") is not False:
            continue

        timestamp = item.get("datetime") or item.get("timestamp")
        intensity = item.get("value", item.get("carbonIntensity"))

        if timestamp is None or intensity is None:
            continue

        try:
            intensity = float(intensity)
            timestamp = utc_datetime(timestamp)
        except (TypeError, ValueError):
            continue

        if intensity < 0:
            continue

        updated_at = item.get("updatedAt")
        rows.append({
            "timestamp": timestamp.isoformat(),
            "zone": zone,
            "carbon_intensity": intensity,
            "updated_at": updated_at,
            "source": item.get("source"),
            "is_estimated": False,
            "estimation_method": item.get("estimationMethod"),
            "is_resampled": item.get("isResampled"),
            "fetched_at": fetched_at,
        })

    return rows


def save_rows(rows):
    if not rows:
        print("No new measured records returned.")
        return

    new = pd.DataFrame(rows, columns=COLUMNS)

    if OUTPUT.exists():
        old = pd.read_csv(OUTPUT)
        combined = pd.concat([old, new], ignore_index=True)
    else:
        combined = new

    combined["timestamp"] = pd.to_datetime(
        combined["timestamp"], utc=True, errors="coerce"
    )
    combined["updated_at"] = pd.to_datetime(
        combined["updated_at"], utc=True, errors="coerce"
    )
    combined["fetched_at"] = pd.to_datetime(
        combined["fetched_at"], utc=True, errors="coerce"
    )

    combined = combined.dropna(subset=["timestamp", "carbon_intensity"])
    combined = combined.sort_values(
        ["timestamp", "zone", "updated_at", "fetched_at"],
        na_position="first",
    )
    combined = combined.drop_duplicates(
        subset=["timestamp", "zone"], keep="last"
    )
    combined = combined.sort_values(["zone", "timestamp"])

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", dir=OUTPUT.parent,
        delete=False, newline=""
    ) as tmp:
        temp_path = Path(tmp.name)
        combined.to_csv(tmp, index=False)

    os.replace(temp_path, OUTPUT)

    print(f"Saved {len(new)} newly retrieved measured records.")
    print(f"Total unique records: {len(combined)}")
    print(f"Output: {OUTPUT}")


def backfill(start, end):
    token = os.environ.get("EMAPS_TOKEN")
    if not token:
        raise SystemExit("EMAPS_TOKEN is not set.")

    start = utc_datetime(start)
    end = utc_datetime(end)

    if end <= start:
        raise SystemExit("End must be later than start.")

    session = make_session(token)
    all_rows = []

    for zone in ZONES:
        cursor = start
        zone_count = 0

        while cursor < end:
            window_end = min(cursor + timedelta(days=10), end)
            print(
                f"{zone}: {cursor.isoformat()} -> "
                f"{window_end.isoformat()}",
                flush=True,
            )

            rows = fetch_window(session, zone, cursor, window_end)
            all_rows.extend(rows)
            zone_count += len(rows)

            print(f"  measured records: {len(rows)}", flush=True)
            cursor = window_end
            time.sleep(0.25)

        print(f"{zone}: {zone_count} measured records total")

    save_rows(all_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True, help="UTC start date, e.g. 2025-01-01")
    parser.add_argument("--end", required=True, help="UTC exclusive end date, e.g. 2026-01-01")
    args = parser.parse_args()
    backfill(args.start, args.end)


if __name__ == "__main__":
    main()
