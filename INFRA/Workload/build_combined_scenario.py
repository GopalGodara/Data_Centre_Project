"""Build a 24-hour hybrid replay input bundle.

Carbon: measured 2025.
Network: synthetic 2026 snapshots, aligned by relative step.
Workloads: synthetic arrivals.
No future carbon values are exposed as forecasts.
"""

import json
import os
from pathlib import Path

import numpy as np
import psycopg


BASE = Path(__file__).resolve().parent
CARBON_FILE = BASE / "measured_carbon_aligned_2025.npz"
WORKLOAD_FILE = BASE / "synthetic_workloads_v1.jsonl"
OUTPUT_FILE = BASE / "combined_scenario_v1.npz"
MANIFEST_FILE = BASE / "combined_scenario_v1_manifest.json"

SITES = ["IN-NE", "IN-NO", "IN-SO", "IN-EA", "IN-WE"]
STEPS = 288
INTERVAL_SECONDS = 300
HOURS = 24


def connect():
    password = os.environ.get("CARBON_TOPOLOGY_PASSWORD")
    if not password:
        raise RuntimeError("CARBON_TOPOLOGY_PASSWORD is not set")
    return psycopg.connect(
        host=os.environ.get("CARBON_TOPOLOGY_HOST", "127.0.0.1"),
        port=int(os.environ.get("CARBON_TOPOLOGY_PORT", "5432")),
        dbname=os.environ.get("CARBON_TOPOLOGY_DB", "carbon_topology"),
        user=os.environ.get("CARBON_TOPOLOGY_USER", "carbon_research"),
        password=password,
        connect_timeout=5,
    )


def main():
    if OUTPUT_FILE.exists() or MANIFEST_FILE.exists():
        raise SystemExit("Combined scenario output exists; refusing to overwrite.")

    carbon = np.load(CARBON_FILE, allow_pickle=True)
    carbon_timestamps = carbon["timestamps"].astype(str)
    carbon_values = carbon["site_values"].astype(np.float64)
    green = carbon["green_values"].astype(np.float64)
    brown = carbon["brown_values"].astype(np.float64)
    complete = carbon["complete_group_rows"].astype(bool)

    valid_runs = []
    run_start = None
    for i, valid in enumerate(complete):
        if valid and run_start is None:
            run_start = i
        elif not valid and run_start is not None:
            valid_runs.append((run_start, i - 1))
            run_start = None
    if run_start is not None:
        valid_runs.append((run_start, len(complete) - 1))

    eligible = [(a, b) for a, b in valid_runs if b - a + 1 >= HOURS]
    if not eligible:
        raise RuntimeError("No complete 24-hour measured-carbon window exists.")

    start, end = max(eligible, key=lambda pair: pair[1] - pair[0] + 1)
    carbon_window = carbon_values[start:start + HOURS]
    green_window = green[start:start + HOURS]
    brown_window = brown[start:start + HOURS]

    if carbon_window.shape != (HOURS, len(SITES)):
        raise RuntimeError("Unexpected site-carbon window shape.")
    if not np.isfinite(carbon_window).all():
        raise RuntimeError("Selected carbon window contains missing site values.")
    if not np.isfinite(green_window).all() or not np.isfinite(brown_window).all():
        raise RuntimeError("Selected carbon group window is incomplete.")

    with connect() as conn:
        rows = conn.execute("""
            SELECT
                l.source_site,
                l.destination_site,
                s.observed_at,
                s.latency_ms,
                s.bandwidth_mbps,
                s.utilization_fraction,
                s.packet_loss_fraction,
                s.provenance
            FROM topology.network_links AS l
            JOIN topology.link_state_snapshots AS s
              ON s.link_id = l.link_id
            WHERE l.enabled = TRUE
              AND s.provenance = 'SIMULATED'
            ORDER BY l.source_site, l.destination_site, s.observed_at
        """).fetchall()

    expected_rows = 20 * STEPS
    if len(rows) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} network rows; found {len(rows)}"
        )

    network = np.full((STEPS, len(SITES), len(SITES), 4), np.nan)
    network_provenance = set()
    network_times = {}

    site_index = {site: i for i, site in enumerate(SITES)}
    counts = {}

    for source, destination, observed_at, latency, bandwidth, util, loss, provenance in rows:
        pair = (source, destination)
        step = counts.get(pair, 0)
        if step >= STEPS:
            raise RuntimeError(f"Too many snapshots for link {pair}")
        if source not in site_index or destination not in site_index:
            raise RuntimeError(f"Unknown network site in link {pair}")

        i, j = site_index[source], site_index[destination]
        network[step, i, j] = [latency, bandwidth, util, loss]
        network_times.setdefault(step, observed_at.isoformat())
        network_provenance.add(provenance)
        counts[pair] = step + 1

    if len(counts) != 20 or any(v != STEPS for v in counts.values()):
        raise RuntimeError("Network path snapshot counts are inconsistent.")
    off_diagonal = ~np.eye(len(SITES), dtype=bool)

    if not np.isfinite(network[:, off_diagonal, :]).all():
        raise RuntimeError("Network matrix contains missing directed link snapshots.")
    if network_provenance != {"SIMULATED"}:
        raise RuntimeError(f"Unexpected network provenance: {network_provenance}")

    workloads = [
        json.loads(line)
        for line in WORKLOAD_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(workloads) != 1000:
        raise RuntimeError(f"Expected 1000 workloads; found {len(workloads)}")

    arrival_steps = np.array([
        min(STEPS - 1, int(r["arrival_offset_seconds"] // INTERVAL_SECONDS))
        for r in workloads
    ], dtype=np.int32)

    if np.any(arrival_steps < 0) or np.any(arrival_steps >= STEPS):
        raise RuntimeError("Workload arrival step is outside the replay horizon.")

    workload_records = []
    for record, step in zip(workloads, arrival_steps):
        workload_records.append({
            "workload_id": record["workload_id"],
            "arrival_step": int(step),
            "arrival_offset_seconds": record["arrival_offset_seconds"],
            "provenance": record["provenance"],
            "annotations": record["annotations"],
            "containers": record["containers"],
        })

    workload_records.sort(key=lambda r: (r["arrival_step"], r["workload_id"]))

    np.savez_compressed(
        OUTPUT_FILE,
        sites=np.array(SITES),
        carbon_timestamps=carbon_timestamps[start:start + HOURS],
        carbon_site_values=carbon_window,
        carbon_green=green_window,
        carbon_brown=brown_window,
        network_values=network,
        network_snapshot_timestamps=np.array(
            [network_times[i] for i in range(STEPS)]
        ),
        network_interval_seconds=np.array(INTERVAL_SECONDS),
        workload_arrival_steps=arrival_steps,
    )

    arrivals_per_step = np.bincount(arrival_steps, minlength=STEPS)
    manifest = {
        "schema_version": "combined_scenario_v1",
        "scenario_file": OUTPUT_FILE.name,
        "horizon_hours": HOURS,
        "steps": STEPS,
        "step_interval_seconds": INTERVAL_SECONDS,
        "site_order": SITES,
        "carbon": {
            "provenance": "MEASURED",
            "unit": "gCO2/kWh",
            "frequency": "hourly",
            "selected_start": carbon_timestamps[start],
            "selected_end": carbon_timestamps[start + HOURS - 1],
            "group_aggregation": "arithmetic mean of all member sites",
            "forecast_input": "persistence baseline only; no future observation leakage",
        },
        "network": {
            "provenance": "SIMULATED",
            "source_database_window_start": network_times[0],
            "source_database_window_end": network_times[STEPS - 1],
            "directed_links": 20,
            "snapshots_per_link": STEPS,
            "features": [
                "latency_ms", "nominal_bandwidth_mbps",
                "utilization_fraction", "packet_loss_fraction"
            ],
            "alignment": "relative five-minute step; source timestamps retained separately",
        },
        "workloads": {
            "provenance": "SIMULATED",
            "records": len(workload_records),
            "arrival_assignment": "floor(arrival_offset_seconds / 300)",
            "arrivals_per_step_min": int(arrivals_per_step.min()),
            "arrivals_per_step_max": int(arrivals_per_step.max()),
            "arrival_records": workload_records,
        },
        "limitations": [
            "This is a hybrid replay, not a single contemporaneous historical trace.",
            "Five logical sites do not represent five measured physical data centres.",
            "Network values and workload arrivals are synthetic.",
            "The bundle contains inputs only, not RL transitions or policy outcomes.",
            "Carbon future observations must not be exposed as policy forecasts.",
        ],
    }

    MANIFEST_FILE.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Combined scenario build: PASS")
    print("Replay steps:", STEPS)
    print("Measured carbon window:", carbon_timestamps[start],
          "to", carbon_timestamps[start + HOURS - 1])
    print("Network matrix shape:", network.shape)
    print("Network provenance:", sorted(network_provenance))
    print("Workload records:", len(workload_records))
    print("Arrivals per step min/max:",
          int(arrivals_per_step.min()), int(arrivals_per_step.max()))
    print("Scenario:", OUTPUT_FILE)
    print("Manifest:", MANIFEST_FILE)


if __name__ == "__main__":
    main()
