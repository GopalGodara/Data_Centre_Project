"""Reproducible synthetic network simulator for five logical research sites.

All generated network values are SIMULATED, not measured.
Python 3.9+, NumPy and Psycopg 3.
"""

import os
from datetime import datetime, timedelta, timezone

import numpy as np
import psycopg
from psycopg.types.json import Jsonb


SEED = 42
HORIZON_HOURS = 24
INTERVAL_MINUTES = 5
SIMULATOR_VERSION = "1.0"

SITE_ORDER = ["IN-NE", "IN-NO", "IN-SO", "IN-EA", "IN-WE"]

ASSUMPTIONS = {
    "model": "synthetic_distance_congestion_model",
    "version": SIMULATOR_VERSION,
    "base_latency_model": "8ms + 7ms per abstract site-index separation + seeded jitter",
    "nominal_bandwidth_model": "1000Mbps - 110Mbps per abstract site-index separation + seeded variation",
    "congestion_model": "daily sinusoidal load plus seeded Gaussian variation",
    "latency_congestion_multiplier": "35ms * utilization_fraction^2",
    "effective_bandwidth_model": "bandwidth * (1-utilization) * (1-packet_loss)",
    "packet_loss_model": "low baseline with congestion-dependent increase",
    "interval_minutes": INTERVAL_MINUTES,
    "horizon_hours": HORIZON_HOURS,
    "seed": SEED,
    "warning": "All parameters are synthetic assumptions, not measured network characteristics."
}


def connect():
    password = os.environ.get("CARBON_TOPOLOGY_PASSWORD")
    if not password:
        raise RuntimeError("CARBON_TOPOLOGY_PASSWORD environment variable is missing")

    return psycopg.connect(
        host=os.environ.get("CARBON_TOPOLOGY_HOST", "127.0.0.1"),
        port=int(os.environ.get("CARBON_TOPOLOGY_PORT", "5432")),
        dbname=os.environ.get("CARBON_TOPOLOGY_DB", "carbon_topology"),
        user=os.environ.get("CARBON_TOPOLOGY_USER", "carbon_research"),
        password=password,
        connect_timeout=5,
    )


def generate_link_snapshots(link_id, source, destination, start_time, steps):
    """Generate deterministic snapshots for one directed virtual path."""

    rng = np.random.default_rng(SEED + int(link_id))

    source_index = SITE_ORDER.index(source)
    destination_index = SITE_ORDER.index(destination)
    separation = abs(source_index - destination_index)

    base_latency = 8.0 + 7.0 * separation + rng.uniform(0.0, 3.0)
    base_bandwidth = max(
        100.0,
        1000.0 - 110.0 * separation + rng.uniform(-40.0, 40.0)
    )

    records = []

    for step in range(steps):
        observed_at = start_time + timedelta(minutes=INTERVAL_MINUTES * step)
        hour = observed_at.hour + observed_at.minute / 60.0

        daily_load = 0.5 + 0.5 * np.sin(
            2.0 * np.pi * (hour - 9.0) / 24.0
        )

        utilization = float(np.clip(
            0.20 + 0.18 * daily_load + rng.normal(0.0, 0.06),
            0.05,
            0.90,
        ))

        packet_loss = float(np.clip(
            0.0002
            + max(0.0, utilization - 0.65) * 0.008
            + rng.normal(0.0, 0.0001),
            0.0,
            0.01,
        ))

        latency = float(max(
            1.0,
            base_latency
            + 35.0 * utilization ** 2
            + rng.normal(0.0, 1.2),
        ))

        bandwidth = float(max(
            10.0,
            base_bandwidth * (1.0 + rng.normal(0.0, 0.03)),
        ))

        records.append((
            int(link_id),
            observed_at,
            latency,
            bandwidth,
            utilization,
            packet_loss,
            "SIMULATED",
            SEED,
            Jsonb(ASSUMPTIONS),
        ))

    return records


def main():
    steps = HORIZON_HOURS * 60 // INTERVAL_MINUTES

    now = datetime.now(timezone.utc)
    aligned_now = now.replace(
        minute=(now.minute // INTERVAL_MINUTES) * INTERVAL_MINUTES,
        second=0,
        microsecond=0,
    )
    start_time = aligned_now - timedelta(minutes=INTERVAL_MINUTES * steps)

    with connect() as conn:
        links = conn.execute("""
            SELECT
                l.link_id,
                l.source_site,
                l.destination_site
            FROM topology.network_links l
            JOIN topology.sites s1 ON s1.site_id = l.source_site
            JOIN topology.sites s2 ON s2.site_id = l.destination_site
            WHERE l.enabled = TRUE
            ORDER BY l.link_id
        """).fetchall()

        if len(links) != 20:
            raise RuntimeError(
                f"Expected 20 directed paths; found {len(links)}"
            )

        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS uq_link_snapshot_link_time
            ON topology.link_state_snapshots (link_id, observed_at)
        """)

        total = 0

        for link_id, source, destination in links:
            records = generate_link_snapshots(
                link_id, source, destination, start_time, steps
            )

            with conn.cursor() as cur:
                cur.executemany("""
                INSERT INTO topology.link_state_snapshots (
                    link_id,
                    observed_at,
                    latency_ms,
                    bandwidth_mbps,
                    utilization_fraction,
                    packet_loss_fraction,
                    provenance,
                    random_seed,
                    assumptions
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (link_id, observed_at)
                DO UPDATE SET
                    latency_ms = EXCLUDED.latency_ms,
                    bandwidth_mbps = EXCLUDED.bandwidth_mbps,
                    utilization_fraction = EXCLUDED.utilization_fraction,
                    packet_loss_fraction = EXCLUDED.packet_loss_fraction,
                    provenance = EXCLUDED.provenance,
                    random_seed = EXCLUDED.random_seed,
                    assumptions = EXCLUDED.assumptions
                """, records)

            total += len(records)

        conn.commit()

        print("Network simulation completed.")
        print("Simulator version:", SIMULATOR_VERSION)
        print("Random seed:", SEED)
        print("Directed paths:", len(links))
        print("Snapshots per path:", steps)
        print("Total records:", total)
        print("Start UTC:", start_time.isoformat())
        print("End UTC:", (start_time + timedelta(
            minutes=INTERVAL_MINUTES * (steps - 1)
        )).isoformat())
        print("Provenance: SIMULATED")


if __name__ == "__main__":
    main()
