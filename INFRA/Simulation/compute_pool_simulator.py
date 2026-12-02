"""Reproducible synthetic compute pools for five logical carbon sites.

All workers, resource commitments, telemetry and health scores generated
here are SIMULATED. This is not a representation of measured data-centre
infrastructure.
"""

import json
from pathlib import Path

import numpy as np

from INFRA.Monitoring.worker_profiles import assign_worker_profiles


SITES = {
    "IN-NE": "GREEN",
    "IN-NO": "GREEN",
    "IN-SO": "GREEN",
    "IN-EA": "BROWN",
    "IN-WE": "BROWN",
}

SEED = 42
WORKERS_PER_SITE = 4

# Explicit simulation assumption, not a calibrated production threshold.
SIMULATED_HEALTH_THRESHOLD = 0.70


def _quantity_cpu(cores):
    return f"{int(round(cores * 1000))}m"


def generate_worker(rng, site, index):
    cpu_capacity = int(rng.choice([4, 8, 16]))
    memory_gib = int(rng.choice([8, 16, 32]))

    cpu_commitment = float(rng.uniform(0.15, 0.65) * cpu_capacity)
    memory_commitment = float(rng.uniform(0.15, 0.65) * memory_gib)

    available_cpu = cpu_capacity - cpu_commitment
    available_memory_gib = memory_gib - memory_commitment

    cpu_baseline = float(rng.uniform(0.10, 0.80))
    ram_baseline = float(rng.uniform(0.15, 0.82))

    cpu_window = np.clip(
        cpu_baseline + rng.normal(0, 0.035, 12), 0.01, 0.99
    )
    ram_window = np.clip(
        ram_baseline + rng.normal(0, 0.025, 12), 0.01, 0.99
    )

    health = float(rng.uniform(0.55, 0.99))

    return {
        "name": f"sim-{site.lower()}-worker-{index + 1}",
        "site_id": site,
        "carbon_group": SITES[site],
        "provenance": "SIMULATED",
        "allocatable": {
            "cpu": str(cpu_capacity),
            "memory": f"{memory_gib}Gi",
        },
        "available_cpu": _quantity_cpu(available_cpu),
        "available_memory": str(
            int(available_memory_gib * (1024 ** 3))
        ),
        "resource_commitments": {
            "cpu_cores": round(cpu_commitment, 4),
            "memory_gib": round(memory_commitment, 4),
        },
        "window": {
            "cpu": [round(float(v), 6) for v in cpu_window],
            "ram": [round(float(v), 6) for v in ram_window],
        },
        "health": round(health, 6),
    }


def simulate_compute_pools(seed=SEED):
    rng = np.random.default_rng(seed)
    pools = {}

    for site in SITES:
        workers = [
            generate_worker(rng, site, i)
            for i in range(WORKERS_PER_SITE)
        ]

        # Hard health admission precedes worker clustering.
        eligible = [
            worker for worker in workers
            if worker["health"] >= SIMULATED_HEALTH_THRESHOLD
        ]

        profiled = assign_worker_profiles(
            eligible,
            include_available=True,
        )

        profile_by_name = {
            worker["name"]: worker["profile_id"]
            for worker in profiled
        }

        for worker in workers:
            worker["health_admitted"] = (
                worker["health"] >= SIMULATED_HEALTH_THRESHOLD
            )
            worker["profile_id"] = profile_by_name.get(worker["name"])
            worker["site_profile_id"] = (
                f"{site}:{worker['profile_id']}"
                if worker["profile_id"] else None
            )

        pools[site] = {
            "carbon_group": SITES[site],
            "provenance": "SIMULATED",
            "workers": workers,
            "eligible_worker_count": len(eligible),
            "profile_count": len(set(profile_by_name.values())),
        }

    return {
        "schema_version": "1",
        "seed": seed,
        "workers_per_site": WORKERS_PER_SITE,
        "health_threshold": SIMULATED_HEALTH_THRESHOLD,
        "health_threshold_status": "SIMULATION_ASSUMPTION",
        "provenance": "SIMULATED",
        "sites": pools,
    }


def main():
    result = simulate_compute_pools()

    output = Path(__file__).resolve().parent / "compute_pools_v1.json"
    output.write_text(json.dumps(result, indent=2) + "\n")

    total = sum(
        len(pool["workers"])
        for pool in result["sites"].values()
    )
    admitted = sum(
        pool["eligible_worker_count"]
        for pool in result["sites"].values()
    )

    print(f"Created: {output}")
    print(f"Sites: {len(result['sites'])}")
    print(f"Workers: {total}")
    print(f"Health-admitted workers: {admitted}")
    print(f"Health threshold: {SIMULATED_HEALTH_THRESHOLD}")
    for site, pool in result["sites"].items():
        print(
            f"{site} ({pool['carbon_group']}): "
            f"{pool['eligible_worker_count']}/{len(pool['workers'])} "
            f"admitted, {pool['profile_count']} profiles"
        )


if __name__ == "__main__":
    main()
