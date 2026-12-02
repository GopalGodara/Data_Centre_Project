"""Versioned workload metadata contract for carbon/network-aware scheduling.

CPU and memory requests remain authoritative in the native Kubernetes Pod spec.
No missing network or scheduling metadata is replaced with an optimistic default.
"""

import math


CONTRACT_VERSION = "1"

SITES = {"IN-NE", "IN-NO", "IN-SO", "IN-EA", "IN-WE"}
WORKLOAD_CLASSES = {"latency", "batch"}

ANNOTATIONS = {
    "version": "carbon-aware.io/contract-version",
    "workload_class": "carbon-aware.io/class",
    "source_site": "carbon-aware.io/source-site",
    "data_site": "carbon-aware.io/data-site",
    "data_size": "carbon-aware.io/data-size-bytes",
    "network_demand": "carbon-aware.io/network-demand-mbps",
    "latency_budget": "carbon-aware.io/latency-budget-ms",
    "deadline": "carbon-aware.io/deadline-seconds",
    "max_wait": "carbon-aware.io/max-wait-seconds",
}


class WorkloadContractError(ValueError):
    pass


def _positive_number(value, field):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise WorkloadContractError(f"{field} must be numeric")

    if not math.isfinite(number) or number <= 0:
        raise WorkloadContractError(f"{field} must be finite and greater than zero")

    return number


def _positive_integer(value, field):
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise WorkloadContractError(f"{field} must be a positive integer")

    if str(number) != str(value).strip() or number <= 0:
        raise WorkloadContractError(f"{field} must be a positive integer")

    return number


def validate_workload_contract(annotations, containers):
    """Validate Pod annotations and regular application-container requests.

    Args:
        annotations: Kubernetes Pod metadata.annotations as a dictionary.
        containers: Kubernetes Pod spec.containers as a list of dictionaries.

    Returns:
        Normalized workload metadata. Resource quantities remain Kubernetes
        quantity strings and must be parsed by the scheduler's quantity parser.
    """

    if not isinstance(annotations, dict):
        raise WorkloadContractError("Pod annotations are missing or invalid")

    if annotations.get(ANNOTATIONS["version"]) != CONTRACT_VERSION:
        raise WorkloadContractError(
            f"contract-version must be {CONTRACT_VERSION}"
        )

    workload_class = annotations.get(
        ANNOTATIONS["workload_class"], "latency"
    ).strip().lower()

    if workload_class not in WORKLOAD_CLASSES:
        raise WorkloadContractError(
            f"class must be one of {sorted(WORKLOAD_CLASSES)}"
        )

    source_site = annotations.get(ANNOTATIONS["source_site"])
    data_site = annotations.get(ANNOTATIONS["data_site"])

    if source_site not in SITES:
        raise WorkloadContractError("source-site is missing or unknown")

    if data_site not in SITES:
        raise WorkloadContractError("data-site is missing or unknown")

    data_size_bytes = _positive_integer(
        annotations.get(ANNOTATIONS["data_size"]),
        "data-size-bytes",
    )

    network_demand_mbps = _positive_number(
        annotations.get(ANNOTATIONS["network_demand"]),
        "network-demand-mbps",
    )

    latency_budget_ms = _positive_number(
        annotations.get(ANNOTATIONS["latency_budget"]),
        "latency-budget-ms",
    )

    deadline_seconds = _positive_number(
        annotations.get(ANNOTATIONS["deadline"]),
        "deadline-seconds",
    )

    try:
        max_wait_seconds = float(annotations[ANNOTATIONS["max_wait"]])
    except (KeyError, TypeError, ValueError):
        raise WorkloadContractError("max-wait-seconds is required")

    if not math.isfinite(max_wait_seconds) or max_wait_seconds < 0:
        raise WorkloadContractError(
            "max-wait-seconds must be finite and non-negative"
        )

    if max_wait_seconds > deadline_seconds:
        raise WorkloadContractError(
            "max-wait-seconds cannot exceed deadline-seconds"
        )

    if not isinstance(containers, list) or not containers:
        raise WorkloadContractError("Pod must contain application containers")

    resource_requests = []

    for index, container in enumerate(containers):
        name = container.get("name", f"container-{index}")
        requests = (container.get("resources") or {}).get("requests") or {}

        cpu = requests.get("cpu")
        memory = requests.get("memory")

        if not cpu or not memory:
            raise WorkloadContractError(
                f"{name} must declare both CPU and memory requests"
            )

        resource_requests.append({
            "container": name,
            "cpu": str(cpu),
            "memory": str(memory),
        })

    return {
        "contract_version": CONTRACT_VERSION,
        "workload_class": workload_class,
        "source_site": source_site,
        "data_site": data_site,
        "data_size_bytes": data_size_bytes,
        "network_demand_mbps": network_demand_mbps,
        "latency_budget_ms": latency_budget_ms,
        "deadline_seconds": deadline_seconds,
        "max_wait_seconds": max_wait_seconds,
        "resource_requests": resource_requests,
    }
