"""Deterministic, request-aware placement on synthetic worker pools.

All worker capacity and telemetry supplied by compute_pool_simulator
are SIMULATED. This module does not bind real Kubernetes pods.
"""

from kubernetes.utils.quantity import parse_quantity


class PlacementError(ValueError):
    pass


def _quantity(value, field):
    try:
        result = float(parse_quantity(str(value)))
    except (TypeError, ValueError, ArithmeticError) as exc:
        raise PlacementError(f"Invalid Kubernetes quantity: {field}") from exc

    if result < 0 or result != result or result == float("inf"):
        raise PlacementError(f"Invalid non-negative quantity: {field}")

    return result


def aggregate_requests(validated_contract):
    """Aggregate regular-container CPU cores and memory bytes."""
    requests = validated_contract.get("resource_requests")

    if not isinstance(requests, list) or not requests:
        raise PlacementError("Workload has no validated resource requests")

    cpu_cores = 0.0
    memory_bytes = 0.0

    for item in requests:
        if not isinstance(item, dict):
            raise PlacementError("Malformed container resource request")

        cpu = item.get("cpu")
        memory = item.get("memory")
        if cpu is None or memory is None:
            raise PlacementError("CPU and memory requests are both required")

        cpu_cores += _quantity(cpu, "container CPU")
        memory_bytes += _quantity(memory, "container memory")

    if cpu_cores <= 0 or memory_bytes <= 0:
        raise PlacementError("Aggregated CPU and memory must be positive")

    return cpu_cores, memory_bytes


def select_worker(pool_document, site_id, validated_contract):
    """Select the deterministic best-fit healthy worker at one site.

    Returns (worker, diagnostics). Returns (None, diagnostics) if no
    worker is eligible. Does not perform cross-site fallback.
    """
    if site_id not in pool_document.get("sites", {}):
        raise PlacementError(f"Unknown logical site: {site_id}")

    required_cpu, required_memory = aggregate_requests(validated_contract)
    pool = pool_document["sites"][site_id]

    feasible = []
    rejected = []

    for worker in pool["workers"]:
        if not worker.get("health_admitted", False):
            rejected.append((worker["name"], "health gate"))
            continue

        if not worker.get("profile_id"):
            rejected.append((worker["name"], "missing worker profile"))
            continue

        available_cpu = _quantity(
            worker.get("available_cpu"), "available CPU"
        )
        available_memory = _quantity(
            worker.get("available_memory"), "available memory"
        )

        allocatable_cpu = _quantity(
            worker["allocatable"]["cpu"], "allocatable CPU"
        )
        allocatable_memory = _quantity(
            worker["allocatable"]["memory"], "allocatable memory"
        )

        if available_cpu > allocatable_cpu or available_memory > allocatable_memory:
            raise PlacementError(
                f"{worker['name']}: available resources exceed allocatable"
            )

        if available_cpu < required_cpu or available_memory < required_memory:
            rejected.append((worker["name"], "insufficient requested resources"))
            continue

        remaining_cpu = (available_cpu - required_cpu) / allocatable_cpu
        remaining_memory = (
            (available_memory - required_memory) / allocatable_memory
        )

        # Best fit: minimise the sum of normalised remaining capacities.
        score = remaining_cpu + remaining_memory
        feasible.append((score, worker["name"], worker))

    diagnostics = {
        "site_id": site_id,
        "required_cpu_cores": required_cpu,
        "required_memory_bytes": required_memory,
        "feasible_count": len(feasible),
        "rejected": rejected,
    }

    if not feasible:
        return None, diagnostics

    feasible.sort(key=lambda item: (item[0], item[1]))
    selected = feasible[0][2]

    diagnostics["selected_score"] = feasible[0][0]
    diagnostics["selected_worker"] = selected["name"]

    return selected, diagnostics
