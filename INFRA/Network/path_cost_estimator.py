"""Workload-specific direct-link transfer estimator.

Network inputs are synthetic unless provenance explicitly says otherwise.
Python 3.9+, Psycopg 3.
"""

import argparse
import json
import math
import os
from datetime import datetime, timezone

import psycopg


MAX_SNAPSHOT_AGE_SECONDS = 600
POSTGRES_STATEMENT_TIMEOUT_MS = 5000


class NetworkEstimateError(RuntimeError):
    pass


def connect():
    password = os.environ.get("CARBON_TOPOLOGY_PASSWORD")
    if not password:
        raise NetworkEstimateError(
            "CARBON_TOPOLOGY_PASSWORD environment variable is missing"
        )

    return psycopg.connect(
        host=os.environ.get("CARBON_TOPOLOGY_HOST", "127.0.0.1"),
        port=int(os.environ.get("CARBON_TOPOLOGY_PORT", "5432")),
        dbname=os.environ.get("CARBON_TOPOLOGY_DB", "carbon_topology"),
        user=os.environ.get("CARBON_TOPOLOGY_USER", "carbon_research"),
        password=password,
        connect_timeout=5,
        options=(
            f"-c statement_timeout={POSTGRES_STATEMENT_TIMEOUT_MS}"
        ),
    )


def estimate_transfer(source_site, destination_site, data_size_bytes):
    if not isinstance(data_size_bytes, int) or isinstance(data_size_bytes, bool):
        raise ValueError("data_size_bytes must be a positive integer")
    if data_size_bytes <= 0:
        raise ValueError("data_size_bytes must be greater than zero")
    valid_sites = {"IN-NE", "IN-NO", "IN-SO", "IN-EA", "IN-WE"}
    if source_site not in valid_sites or destination_site not in valid_sites:
        raise ValueError("Unknown site ID")

    if source_site == destination_site:
        return {
            "source_site": source_site,
            "destination_site": destination_site,
            "data_size_bytes": data_size_bytes,
            "estimated_transfer_seconds": 0.0,
            "network_transfer_cost": 0.0,
            "provenance": "NOT_APPLICABLE",
            "estimate_type": "LOCAL_TRANSFER",
        }

    with connect() as conn:
        row = conn.execute("""
            SELECT
                l.link_id,
                l.source_site,
                l.destination_site,
                s.observed_at,
                s.latency_ms,
                s.bandwidth_mbps,
                s.utilization_fraction,
                s.packet_loss_fraction,
                s.provenance
            FROM topology.network_links AS l
            JOIN LATERAL (
                SELECT
                    observed_at,
                    latency_ms,
                    bandwidth_mbps,
                    utilization_fraction,
                    packet_loss_fraction,
                    provenance
                FROM topology.link_state_snapshots
                WHERE link_id = l.link_id
                ORDER BY observed_at DESC
                LIMIT 1
            ) AS s ON TRUE
            WHERE l.enabled = TRUE
              AND l.source_site = %s
              AND l.destination_site = %s
        """, (source_site, destination_site)).fetchone()

    if row is None:
        raise NetworkEstimateError(
            f"No enabled link or snapshot for {source_site} -> {destination_site}"
        )

    (
        link_id, source, destination, observed_at, latency_ms,
        bandwidth_mbps, utilization, packet_loss, provenance
    ) = row

    age_seconds = (
        datetime.now(timezone.utc) - observed_at
    ).total_seconds()

    if age_seconds < 0 or age_seconds > MAX_SNAPSHOT_AGE_SECONDS:
        raise NetworkEstimateError(
            f"Snapshot is stale or future-dated: age={age_seconds:.1f}s"
        )

    values = (latency_ms, bandwidth_mbps, utilization, packet_loss)
    if not all(math.isfinite(float(value)) for value in values):
        raise NetworkEstimateError("Snapshot contains non-finite values")

    if latency_ms < 0 or bandwidth_mbps <= 0:
        raise NetworkEstimateError("Invalid latency or nominal bandwidth")
    if not 0 <= utilization < 1 or not 0 <= packet_loss < 1:
        raise NetworkEstimateError("Invalid utilization or packet-loss fraction")

    effective_bandwidth = (
        float(bandwidth_mbps)
        * (1.0 - float(utilization))
        * (1.0 - float(packet_loss))
    )

    if not math.isfinite(effective_bandwidth) or effective_bandwidth <= 0:
        raise NetworkEstimateError("Effective bandwidth is not positive")

    serialization_seconds = (
        8.0 * data_size_bytes / (effective_bandwidth * 1_000_000.0)
    )
    latency_seconds = float(latency_ms) / 1000.0
    transfer_seconds = latency_seconds + serialization_seconds

    return {
        "link_id": link_id,
        "source_site": source,
        "destination_site": destination,
        "data_size_bytes": data_size_bytes,
        "latency_ms": float(latency_ms),
        "nominal_bandwidth_mbps": float(bandwidth_mbps),
        "effective_bandwidth_mbps": effective_bandwidth,
        "utilization_fraction": float(utilization),
        "packet_loss_fraction": float(packet_loss),
        "latency_component_seconds": latency_seconds,
        "serialization_component_seconds": serialization_seconds,
        "estimated_transfer_seconds": transfer_seconds,
        "snapshot_age_seconds": age_seconds,
        "snapshot_observed_at": observed_at.isoformat(),
        "provenance": provenance,
        "estimate_type": "DIRECT_LINK_ESTIMATE",
    }


def main():
    parser = argparse.ArgumentParser(
        description="Estimate direct inter-site payload transfer time."
    )
    parser.add_argument("--source", required=True, help="Source site ID")
    parser.add_argument("--destination", required=True, help="Destination site ID")
    parser.add_argument(
        "--data-size-bytes", required=True, type=int,
        help="Payload size in bytes"
    )
    args = parser.parse_args()

    try:
        result = estimate_transfer(
            args.source, args.destination, args.data_size_bytes
        )
    except (ValueError, NetworkEstimateError) as exc:
        parser.error(str(exc))

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
