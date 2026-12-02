"""Generate a deterministic synthetic workload trace for contract v1."""

import json
import random
from pathlib import Path

from workload_contract import validate_workload_contract


SEED = 43
COUNT = 1000
HORIZON_SECONDS = 24 * 60 * 60
SITES = ["IN-NE", "IN-NO", "IN-SO", "IN-EA", "IN-WE"]

CPU_REQUESTS = ["100m", "250m", "500m", "750m", "1", "1500m", "2"]
MEMORY_REQUESTS = [
    "128Mi", "256Mi", "512Mi", "768Mi", "1Gi", "2Gi", "4Gi"
]
PAYLOAD_SIZES = [
    1024, 10240, 102400, 1048576, 10485760,
    52428800, 100000000, 250000000, 500000000, 1000000000,
]


def generate_one(rng, index):
    workload_class = "latency" if rng.random() < 0.5 else "batch"
    source_site = rng.choice(SITES)
    data_site = rng.choice(SITES)

    if workload_class == "latency":
        payload = rng.choice(PAYLOAD_SIZES[:7])
        latency_budget = rng.choice([50, 100, 150, 250, 500])
        deadline = rng.randint(5, 120)
        cpu = rng.choice(CPU_REQUESTS[:5])
        memory = rng.choice(MEMORY_REQUESTS[:5])
    else:
        payload = rng.choice(PAYLOAD_SIZES[3:])
        latency_budget = rng.choice([500, 1000, 2000, 5000])
        deadline = rng.randint(60, 1800)
        cpu = rng.choice(CPU_REQUESTS[2:])
        memory = rng.choice(MEMORY_REQUESTS[2:])

    max_wait_limit = min(deadline, 60 if workload_class == "latency" else 900)
    max_wait = rng.randint(0, max_wait_limit)
    network_demand = rng.choice([10, 25, 50, 100, 250, 500])

    annotations = {
        "carbon-aware.io/contract-version": "1",
        "carbon-aware.io/class": workload_class,
        "carbon-aware.io/source-site": source_site,
        "carbon-aware.io/data-site": data_site,
        "carbon-aware.io/data-size-bytes": str(payload),
        "carbon-aware.io/network-demand-mbps": str(network_demand),
        "carbon-aware.io/latency-budget-ms": str(latency_budget),
        "carbon-aware.io/deadline-seconds": str(deadline),
        "carbon-aware.io/max-wait-seconds": str(max_wait),
    }

    containers = [{
        "name": "workload",
        "resources": {
            "requests": {
                "cpu": cpu,
                "memory": memory,
            }
        }
    }]

    normalized = validate_workload_contract(annotations, containers)

    return {
        "workload_id": f"synthetic-{index:05d}",
        "arrival_offset_seconds": rng.randint(0, HORIZON_SECONDS - 1),
        "provenance": "SIMULATED",
        "annotations": annotations,
        "containers": containers,
        "validated_contract": normalized,
    }


def main():
    output_dir = Path(__file__).resolve().parent
    trace_path = output_dir / "synthetic_workloads_v2.jsonl"
    manifest_path = output_dir / "synthetic_workloads_v2_manifest.json"

    if trace_path.exists() or manifest_path.exists():
        raise SystemExit(
            "Output already exists; refusing to overwrite existing workload data."
        )

    rng = random.Random(SEED)
    records = [generate_one(rng, i) for i in range(1, COUNT + 1)]
    records.sort(key=lambda item: item["arrival_offset_seconds"])

    with trace_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    class_counts = {
        name: sum(
            r["annotations"]["carbon-aware.io/class"] == name
            for r in records
        )
        for name in ("latency", "batch")
    }
    site_counts = {
        site: sum(
            r["annotations"]["carbon-aware.io/source-site"] == site
            for r in records
        )
        for site in SITES
    }

    manifest = {
        "dataset": trace_path.name,
        "schema_version": "workload_trace_v2",
        "contract_version": "1",
        "record_count": len(records),
        "random_seed": SEED,
        "horizon_seconds": HORIZON_SECONDS,
        "provenance": "SIMULATED",
        "class_counts": class_counts,
        "source_site_counts": site_counts,
        "arrival_order": "sorted by arrival_offset_seconds",
        "assumptions": [
            "Workload arrivals, metadata, resource requests and payload sizes are synthetic.",
            "CPU and memory values are Kubernetes request quantity strings.",
            "Each generated workload has one regular application container.",
            "No real workload traces or measured network demands are represented.",
            "This file contains workload inputs, not RL state-action-reward transitions.",
        ],
    }

    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Synthetic workload generation: PASS")
    print("Records:", len(records))
    print("Class counts:", class_counts)
    print("Source-site counts:", site_counts)
    print("Trace:", trace_path)
    print("Manifest:", manifest_path)
    print("Provenance: SIMULATED")


if __name__ == "__main__":
    main()
