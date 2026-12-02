"""Best-effort Kubernetes CPU and memory request admission."""

from collections import defaultdict
from decimal import Decimal

from kubernetes.utils.quantity import parse_quantity


class ResourceAccountingError(ValueError):
    """Raised when resource capacity cannot be accounted for safely."""


ZERO = Decimal("0")
RESOURCES = ("cpu", "memory")


def _quantity(value, description):
    try:
        result = parse_quantity(str(value))
        result = Decimal(result)
    except Exception as exc:
        raise ResourceAccountingError(
            f"Invalid {description}: {value!r}"
        ) from exc

    if not result.is_finite() or result < ZERO:
        raise ResourceAccountingError(
            f"Invalid non-finite or negative {description}: {value!r}"
        )

    return result


def _container_request(container, resource):
    resources = getattr(container, "resources", None)
    requests = getattr(resources, "requests", None) or {}

    # Kubernetes treats an omitted request as zero. Any defaults
    # applied by admission controllers should already be in the Pod spec.
    value = requests.get(resource)

    if value is None:
        return ZERO

    return _quantity(
        value,
        f"{resource} request",
    )


def pod_resource_requests(pod):
    """
    Calculate effective CPU and memory requests.

    Handles:
      - regular application containers
      - sequential init containers
      - restartable init-container sidecars
      - Pod overhead

    Ephemeral storage and extended resources are outside this helper's
    current scope.
    """

    spec = getattr(pod, "spec", None)

    if spec is None:
        raise ResourceAccountingError(
            "Pod has no spec; resource requests are unknown."
        )

    totals = {
        resource: ZERO
        for resource in RESOURCES
    }

    for container in (getattr(spec, "containers", None) or []):
        for resource in RESOURCES:
            totals[resource] += _container_request(
                container,
                resource,
            )

    restartable_init = {
        resource: ZERO
        for resource in RESOURCES
    }
    peak_init = {
        resource: ZERO
        for resource in RESOURCES
    }

    for container in (getattr(spec, "init_containers", None) or []):
        is_restartable = (
            getattr(container, "restart_policy", None) == "Always"
        )

        for resource in RESOURCES:
            request = _container_request(container, resource)

            if is_restartable:
                restartable_init[resource] += request
                stage_request = restartable_init[resource]
            else:
                stage_request = (
                    restartable_init[resource] + request
                )

            peak_init[resource] = max(
                peak_init[resource],
                stage_request,
            )

    overhead = getattr(spec, "overhead", None) or {}

    effective = {}

    for resource in RESOURCES:
        application_and_sidecars = (
            totals[resource] + restartable_init[resource]
        )

        effective[resource] = (
            max(
                application_and_sidecars,
                peak_init[resource],
            )
        )

        overhead_value = overhead.get(resource)

        if overhead_value is not None:
            effective[resource] += _quantity(
                overhead_value,
                f"Pod overhead {resource}",
            )

    return effective


def _reserved_resources(pod, all_pods):
    """Calculate existing CPU and memory reservations per node."""

    reserved = defaultdict(
        lambda: {
            resource: ZERO
            for resource in RESOURCES
        }
    )

    incoming_uid = getattr(
        getattr(pod, "metadata", None),
        "uid",
        None,
    )
    incoming_name = getattr(
        getattr(pod, "metadata", None),
        "name",
        None,
    )
    incoming_namespace = getattr(
        getattr(pod, "metadata", None),
        "namespace",
        None,
    )

    for existing in all_pods:
        status = getattr(existing, "status", None)
        phase = getattr(status, "phase", None)

        if phase in ("Succeeded", "Failed"):
            continue

        metadata = getattr(existing, "metadata", None)

        if (
            incoming_uid
            and getattr(metadata, "uid", None) == incoming_uid
        ):
            continue

        if (
            not incoming_uid
            and getattr(metadata, "name", None) == incoming_name
            and getattr(metadata, "namespace", None)
            == incoming_namespace
        ):
            continue

        spec = getattr(existing, "spec", None)
        node_name = getattr(spec, "node_name", None)

        if not node_name:
            continue

        requests = pod_resource_requests(existing)

        for resource in RESOURCES:
            reserved[node_name][resource] += requests[resource]

    return reserved


def resource_capacity_snapshot(pod, candidates, all_pods):
    """
    Return every candidate with available capacity, headroom and fit status.

    Headroom is measured after existing Pod reservations but before
    accounting for the incoming Pod's requests.
    """

    incoming = pod_resource_requests(pod)
    reserved = _reserved_resources(pod, all_pods)

    snapshots = []

    for candidate in candidates:
        node_name = candidate["name"]
        allocatable = candidate.get("allocatable") or {}

        available = {}
        headroom = {}

        for resource in RESOURCES:
            if resource not in allocatable:
                raise ResourceAccountingError(
                    f"{node_name}: allocatable {resource} is missing."
                )

            capacity = _quantity(
                allocatable[resource],
                f"{node_name} allocatable {resource}",
            )

            if capacity <= ZERO:
                raise ResourceAccountingError(
                    f"{node_name}: allocatable {resource} "
                    "must be positive."
                )

            remaining = capacity - reserved[node_name][resource]
            available[resource] = remaining

            ratio = remaining / capacity
            headroom[resource] = min(
                max(float(ratio), 0.0),
                1.0,
            )

        item = dict(candidate)
        item["available_cpu"] = str(available["cpu"])
        item["available_memory"] = str(available["memory"])
        item["cpu_headroom"] = headroom["cpu"]
        item["memory_headroom"] = headroom["memory"]
        item["resource_fit"] = all(
            incoming[resource] <= available[resource]
            for resource in RESOURCES
        )

        snapshots.append(item)

    return snapshots


def resource_fit_candidates(pod, candidates, all_pods):
    """
    Return candidates whose allocatable CPU and memory can accommodate
    the incoming Pod after existing Pod reservations.
    """

    snapshots = resource_capacity_snapshot(
        pod,
        candidates,
        all_pods,
    )

    admitted = []

    for candidate, original in zip(snapshots, candidates):
        if candidate["resource_fit"]:
            # Preserve the original public return shape for existing callers.
            admitted.append(original)
        else:
            print(
                f"{candidate['name']}: resource request does not fit "
                f"(requested CPU and memory exceed available capacity; "
                f"available CPU={candidate['available_cpu']}, "
                f"memory={candidate['available_memory']}). Excluded."
            )

    return admitted
