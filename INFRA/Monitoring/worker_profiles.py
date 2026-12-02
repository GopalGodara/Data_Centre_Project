"""Healthy Kubernetes worker profiling.

Default mode preserves the existing live scheduler's four features:
- Allocatable CPU cores
- Allocatable memory in GiB
- Mean CPU utilisation
- Mean RAM utilisation

Optional simulator mode adds:
- Available CPU cores
- Available memory in GiB

Health filtering must happen before this function.
This is worker-capacity clustering, not regional carbon clustering.
"""

import numpy as np
from kubernetes.utils.quantity import parse_quantity
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler


def _quantity(value, node_name, resource):
    """Parse a Kubernetes resource quantity and reject invalid values."""
    try:
        result = float(parse_quantity(str(value)))
    except (TypeError, ValueError, ArithmeticError) as exc:
        raise ValueError(
            f"{node_name}: invalid {resource} quantity"
        ) from exc

    if not np.isfinite(result):
        raise ValueError(f"{node_name}: non-finite {resource} quantity")

    return result


def assign_worker_profiles(candidates, include_available=False):
    """Return candidates annotated with deterministic profile IDs.

    include_available=False:
        Existing four-feature live scheduler behaviour.

    include_available=True:
        Six-feature simulator mode. Each candidate must additionally
        provide available_cpu and available_memory as Kubernetes
        quantity strings, e.g. "1500m" and "4Gi".

    Fewer than four workers remain in one profile to avoid unstable
    small-sample clustering.
    """
    if not candidates:
        return []

    features = []

    for node in candidates:
        name = node.get("name", "Unknown node")
        allocatable = node.get("allocatable") or {}

        if "cpu" not in allocatable or "memory" not in allocatable:
            raise ValueError(
                f"{name}: missing allocatable CPU or memory"
            )

        cpu_cores = _quantity(allocatable["cpu"], name, "allocatable CPU")
        memory_bytes = _quantity(
            allocatable["memory"], name, "allocatable memory"
        )

        if cpu_cores <= 0 or memory_bytes <= 0:
            raise ValueError(f"{name}: allocatable resources must be positive")

        cpu_window = np.asarray(node["window"]["cpu"], dtype=float)
        ram_window = np.asarray(node["window"]["ram"], dtype=float)

        if (
            cpu_window.size != 12
            or ram_window.size != 12
            or not np.isfinite(cpu_window).all()
            or not np.isfinite(ram_window).all()
            or (cpu_window < 0).any()
            or (ram_window < 0).any()
        ):
            raise ValueError(
                f"{name}: invalid telemetry window for profiling"
            )

        row = [
            cpu_cores,
            memory_bytes / (1024 ** 3),
            float(cpu_window.mean()),
            float(ram_window.mean()),
        ]

        if include_available:
            if "available_cpu" not in node or "available_memory" not in node:
                raise ValueError(
                    f"{name}: six-feature mode requires available_cpu "
                    "and available_memory"
                )

            available_cpu = _quantity(
                node["available_cpu"], name, "available CPU"
            )
            available_memory = _quantity(
                node["available_memory"], name, "available memory"
            )

            available_memory_gib = available_memory / (1024 ** 3)

            if (
                available_cpu < 0
                or available_memory < 0
                or available_cpu > cpu_cores
                or available_memory > memory_bytes
            ):
                raise ValueError(
                    f"{name}: available resources are outside allocatable limits"
                )

            row.extend([available_cpu, available_memory_gib])

        features.append(row)

    X = np.asarray(features, dtype=float)

    if not np.isfinite(X).all():
        raise ValueError("Non-finite worker profiling features")

    if len(candidates) < 4:
        labels = np.zeros(len(candidates), dtype=int)
    else:
        X_scaled = StandardScaler().fit_transform(X)
        n_clusters = min(3, len(candidates) // 2)

        labels = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage="ward",
        ).fit_predict(X_scaled)

    profiled = [dict(node) for node in candidates]

    for node, label in zip(profiled, labels):
        node["profile_id"] = f"worker-profile-{int(label)}"

    return profiled
