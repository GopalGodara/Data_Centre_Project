"""Deterministic 11-state / 4-action placement MDP state builder, v1."""

from math import isfinite
import numpy as np
from kubernetes.utils.quantity import parse_quantity

SITE_ORDER = ("IN-NE", "IN-NO", "IN-SO", "IN-EA", "IN-WE")
GREEN = {"IN-NE", "IN-NO", "IN-SO"}
BROWN = {"IN-EA", "IN-WE"}

PLACE_GREEN, PLACE_BROWN, DEFER, NETWORK_FIRST = range(4)
ACTION_NAMES = ("PLACE_GREEN", "PLACE_BROWN", "DEFER", "NETWORK_FIRST")


def _finite(value):
    try:
        result = float(value)
        return result if isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _clip(value):
    return float(np.clip(value, 0.0, 1.0))


def _requests(contract):
    """Return summed regular-container CPU cores and memory bytes."""
    raw = contract.get("resource_requests")
    if isinstance(raw, dict):
        entries = [raw] if "cpu" in raw or "memory" in raw else list(raw.values())
    elif isinstance(raw, list):
        entries = raw
    else:
        raise ValueError("Invalid or missing resource_requests")

    if not entries:
        raise ValueError("No regular-container resource requests")

    cpu = memory = 0.0
    for item in entries:
        if not isinstance(item, dict) or "cpu" not in item or "memory" not in item:
            raise ValueError("Every container requires CPU and memory requests")
        cpu_value = float(parse_quantity(str(item["cpu"])))
        mem_value = float(parse_quantity(str(item["memory"])))
        if not isfinite(cpu_value) or not isfinite(mem_value) or cpu_value <= 0 or mem_value <= 0:
            raise ValueError("Invalid CPU or memory request")
        cpu += cpu_value
        memory += mem_value

    return cpu, memory


def _capacity(worker):
    """Parse allocatable and available CPU/memory; reject inconsistent data."""
    alloc = worker["allocatable"]
    acpu = float(parse_quantity(str(alloc["cpu"])))
    amem = float(parse_quantity(str(alloc["memory"])))
    vcpu = float(parse_quantity(str(worker["available_cpu"])))
    vmem = float(parse_quantity(str(worker["available_memory"])))

    values = (acpu, amem, vcpu, vmem)
    if not all(isfinite(x) for x in values):
        raise ValueError("Non-finite worker capacity")
    if acpu <= 0 or amem <= 0 or vcpu < 0 or vmem < 0:
        raise ValueError("Invalid worker capacity")
    if vcpu > acpu or vmem > amem:
        raise ValueError("Invalid worker capacity")
    return acpu, amem, vcpu, vmem


def _telemetry_valid(worker):
    window = worker.get("window")
    if not isinstance(window, dict):
        return False
    for key in ("cpu", "ram"):
        values = window.get(key)
        if not isinstance(values, list) or len(values) != 12:
            return False
        parsed = [_finite(v) for v in values]
        if any(v is None or not 0.0 <= v <= 1.0 for v in parsed):
            return False
    return True


def _worker_candidates(site, workers, required_cpu, required_memory):
    """Build telemetry-valid candidates and health-admitted feasible workers."""
    valid = []
    admitted = []

    for worker in workers:
        if worker.get("site_id") != site:
            continue
        if not _telemetry_valid(worker):
            continue

        health = _finite(worker.get("health"))
        try:
            acpu, amem, vcpu, vmem = _capacity(worker)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue

        if health is not None and 0.0 <= health <= 1.0:
            valid.append((worker, health))

        if (
            worker.get("health_admitted") is True
            and health is not None
            and 0.0 <= health <= 1.0
            and worker.get("profile_id")
            and vcpu >= required_cpu
            and vmem >= required_memory
        ):
            cpu_residual = (vcpu - required_cpu) / acpu
            mem_residual = (vmem - required_memory) / amem
            score = cpu_residual + mem_residual
            admitted.append({
                "worker": worker,
                "score": score,
                "health": health,
                "available_cpu_cores": vcpu,
                "available_memory_bytes": vmem,
            })

    admitted.sort(key=lambda x: (x["score"], x["worker"]["name"]))
    return valid, admitted


def build_state(
    workload,
    replay_step,
    scenario,
    compute_pool,
    queue_length,
    remaining_deadline_seconds,
    *,
    remaining_wait_seconds,
    defer_interval_seconds,
    carbon_age_seconds,
    worker_telemetry_age_seconds,
    forecast_age_seconds,
    forecast_green_gco2_per_kwh,
    forecast_brown_gco2_per_kwh,
    forecast_source,
    carbon_max_age_seconds,
    worker_telemetry_max_age_seconds,
    forecast_max_age_seconds,
    network_snapshot_age_seconds=0.0,
    network_max_age_seconds=600.0,
    allow_persistence_forecast=False,
):
    """
    Build state and action mask.

    `scenario` is the loaded NPZ mapping (or dict of its arrays).
    Freshness ages are supplied by the caller because historical replay
    timestamps are not interchangeable across the carbon/network sources.
    Forecast source must be explicitly labelled, e.g. PATCHTST or PERSISTENCE.
    """
    if not isinstance(replay_step, int) or replay_step < 0:
        raise ValueError("replay_step must be a nonnegative integer")

    contract = workload.get("validated_contract")
    if not isinstance(contract, dict):
        raise ValueError("Missing validated workload contract")

    required_cpu, required_memory = _requests(contract)
    sites = list(scenario["sites"].tolist())
    if sites != list(SITE_ORDER):
        raise ValueError("Scenario site order does not match MDP v1")

    pool_sites = compute_pool.get("sites", {})
    if set(pool_sites) != set(SITE_ORDER):
        raise ValueError("Compute-pool site IDs do not match MDP v1")

    step_count = len(scenario["network_values"])
    if replay_step >= step_count:
        raise ValueError("replay_step is outside the network replay")

    carbon_index = min(replay_step // 12, len(scenario["carbon_site_values"]) - 1)
    site_carbon = np.asarray(scenario["carbon_site_values"][carbon_index], dtype=float)
    if site_carbon.shape != (5,):
        raise ValueError("Unexpected per-site carbon shape")

    carbon_age = _finite(carbon_age_seconds)
    worker_age = _finite(worker_telemetry_age_seconds)
    network_age = _finite(network_snapshot_age_seconds)
    carbon_limit = _finite(carbon_max_age_seconds)
    worker_limit = _finite(worker_telemetry_max_age_seconds)
    network_limit = _finite(network_max_age_seconds)

    if carbon_limit is None or carbon_limit <= 0:
        raise ValueError("carbon_max_age_seconds must be positive")
    if worker_limit is None or worker_limit <= 0:
        raise ValueError("worker_telemetry_max_age_seconds must be positive")
    if network_limit is None or network_limit <= 0:
        raise ValueError("network_max_age_seconds must be positive")
    forecast_age = _finite(forecast_age_seconds)
    forecast_limit = _finite(forecast_max_age_seconds)
    if forecast_limit is None or forecast_limit <= 0:
        raise ValueError("forecast_max_age_seconds must be positive")

    carbon_fresh = (
        carbon_age is not None and 0 <= carbon_age <= carbon_limit
        and np.isfinite(site_carbon).all() and (site_carbon >= 0).all()
    )
    worker_fresh = (
        worker_age is not None and 0 <= worker_age <= worker_limit
    )
    network_fresh = (
        network_age is not None and 0 <= network_age <= network_limit
    )

    fg = _finite(forecast_green_gco2_per_kwh)
    fb = _finite(forecast_brown_gco2_per_kwh)
    forecast_valid = (
        fg is not None and fb is not None and fg >= 0 and fb >= 0
        and forecast_age is not None and 0 <= forecast_age <= forecast_limit
        and forecast_source in ("PATCHTST", "PERSISTENCE")
        and (forecast_source != "PERSISTENCE" or allow_persistence_forecast)
    )

    queue = _finite(queue_length)
    queue_valid = queue is not None and queue >= 0
    deadline = _finite(remaining_deadline_seconds)
    wait_left = _finite(remaining_wait_seconds)
    defer_interval = _finite(defer_interval_seconds)
    defer_inputs_valid = (
        queue_valid and deadline is not None and deadline > 0
        and wait_left is not None and wait_left > 0
        and defer_interval is not None and defer_interval > 0
        and defer_interval <= wait_left + 1e-9
        and defer_interval <= deadline + 1e-9
    )

    latency_budget = _finite(contract.get("latency_budget_ms"))
    demand = _finite(contract.get("network_demand_mbps"))
    payload = _finite(contract.get("data_size_bytes"))
    data_site = contract.get("data_site")
    original_deadline = _finite(contract.get("deadline_seconds"))

    contract_valid = (
        data_site in SITE_ORDER
        and latency_budget is not None and latency_budget > 0
        and demand is not None and demand > 0
        and payload is not None and payload > 0
        and original_deadline is not None and original_deadline > 0
        and deadline is not None and 0 < deadline <= original_deadline
    )

    network = np.asarray(scenario["network_values"], dtype=float)
    source_index = SITE_ORDER.index(data_site) if data_site in SITE_ORDER else -1
    latency_budget_seconds = latency_budget / 1000.0 if latency_budget else None

    destination_records = []
    site_transfer = {}
    network_valid_for_site = {}

    all_workers = [
        worker
        for site in SITE_ORDER
        for worker in pool_sites[site].get("workers", [])
    ]

    for site_index, site in enumerate(SITE_ORDER):
        valid_workers, feasible_workers = _worker_candidates(
            site, all_workers, required_cpu, required_memory
        )

        if site == data_site:
            transfer = 0.0
            link_ok = True
            demand_ok = True
        elif (
            contract_valid and network_fresh and source_index >= 0
        ):
            latency_ms, nominal_mbps, util, loss = network[
                replay_step, source_index, site_index, :
            ]
            vals = (latency_ms, nominal_mbps, util, loss)
            link_ok = all(isfinite(float(v)) for v in vals)
            demand_ok = False
            transfer = None

            if (
                link_ok and latency_ms >= 0 and nominal_mbps > 0
                and 0 <= util < 1 and 0 <= loss < 1
            ):
                effective = nominal_mbps * (1 - util) * (1 - loss)
                demand_ok = effective > 0 and demand <= effective
                if demand_ok:
                    estimate = (
                        latency_ms / 1000.0
                        + 8.0 * payload / (effective * 1_000_000.0)
                    )
                    if isfinite(float(estimate)) and estimate >= 0:
                        transfer = float(estimate)
        else:
            link_ok, demand_ok, transfer = False, False, None

        if site == data_site:
            link_ok = network_fresh or True  # Local placement needs no inter-site link.
            demand_ok = True

        network_valid_for_site[site] = bool(link_ok and demand_ok)
        site_transfer[site] = transfer

        site_meta = pool_sites[site]
        group = site_meta.get("carbon_group")
        if group not in ("GREEN", "BROWN"):
            group = "GREEN" if site in GREEN else "BROWN"

        carbon_value = site_carbon[site_index]
        carbon_site_valid = (
            carbon_fresh and isfinite(float(carbon_value))
            and carbon_value >= 0
        )

        fully_valid = (
            contract_valid and carbon_site_valid and forecast_valid
            and worker_fresh and bool(feasible_workers)
            and network_valid_for_site[site]
            and transfer is not None
            and transfer <= latency_budget_seconds
        )

        if fully_valid:
            destination_records.append({
                "site_id": site,
                "carbon_group": group,
                "carbon_gco2_per_kwh": float(carbon_value),
                "transfer_seconds": float(transfer),
                "transfer_cost": _clip(transfer / latency_budget_seconds),
                "worker": feasible_workers[0]["worker"]["name"],
                "worker_profile": feasible_workers[0]["worker"]["profile_id"],
                "worker_fit_score": float(feasible_workers[0]["score"]),
                "provenance": site_meta.get("provenance", "UNKNOWN"),
            })

    green_records = [x for x in destination_records if x["carbon_group"] == "GREEN"]
    brown_records = [x for x in destination_records if x["carbon_group"] == "BROWN"]

    # The headroom and health summary use telemetry-valid workers before
    # applying the health-admission threshold, as specified by the MDP.
    valid_worker_rows = []
    for worker in all_workers:
        if not _telemetry_valid(worker):
            continue
        try:
            acpu, amem, vcpu, vmem = _capacity(worker)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        valid_worker_rows.append((worker, acpu, amem, vcpu, vmem))

    health_values = [
        float(worker["health"])
        for worker, *_ in valid_worker_rows
        if _finite(worker.get("health")) is not None
        and 0 <= float(worker["health"]) <= 1
    ]

    admitted_worker_rows = [
        row for row in valid_worker_rows
        if row[0].get("health_admitted") is True
        and _finite(row[0].get("health")) is not None
        and 0 <= float(row[0]["health"]) <= 1
    ]
    cpu_headroom = max(
        (vcpu / acpu for _, acpu, _, vcpu, _ in admitted_worker_rows),
        default=0.0
    )
    memory_headroom = max(
        (vmem / amem for _, _, amem, _, vmem in admitted_worker_rows),
        default=0.0
    )
    health_score = float(np.mean(health_values)) if health_values else 0.0

    current_green = float(np.mean(site_carbon[[0, 1, 2]])) if carbon_fresh else 1000.0
    current_brown = float(np.mean(site_carbon[[3, 4]])) if carbon_fresh else 1000.0

    best_green_net = min((x["transfer_cost"] for x in green_records), default=1.0)
    best_brown_net = min((x["transfer_cost"] for x in brown_records), default=1.0)

    state = np.asarray([
        _clip(current_green / 1000.0),
        _clip(current_brown / 1000.0),
        _clip(fg / 1000.0) if forecast_valid else 1.0,
        _clip(fb / 1000.0) if forecast_valid else 1.0,
        _clip(best_green_net),
        _clip(best_brown_net),
        _clip(queue / 100.0) if queue_valid else 1.0,
        _clip(cpu_headroom),
        _clip(memory_headroom),
        _clip(health_score),
        _clip(deadline / original_deadline) if contract_valid else 0.0,
    ], dtype=np.float32)

    # Fail closed for every placement action if any required global observation
    # is invalid. Destination-specific link/worker failures are already excluded.
    defer_valid = defer_inputs_valid and contract_valid

    global_placement_valid = (
        contract_valid and carbon_fresh and forecast_valid
        and worker_fresh and queue_valid
    )

    green_records.sort(key=lambda x: (
        x["carbon_gco2_per_kwh"], x["transfer_seconds"], x["site_id"]
    ))
    brown_records.sort(key=lambda x: (
        x["carbon_gco2_per_kwh"], x["transfer_seconds"], x["site_id"]
    ))
    destination_records.sort(key=lambda x: (
        x["transfer_seconds"], x["carbon_gco2_per_kwh"], x["site_id"]
    ))

    mask = np.asarray([
        int(global_placement_valid and bool(green_records)),
        int(global_placement_valid and bool(brown_records)),
        int(defer_valid),
        int(global_placement_valid and bool(destination_records)),
    ], dtype=np.int8)

    diagnostics = {
        "forecast_source": forecast_source if forecast_valid else "INVALID",
        "carbon_fresh": bool(carbon_fresh),
        "worker_telemetry_fresh": bool(worker_fresh),
        "network_snapshot_fresh": bool(network_fresh),
        "queue_valid": bool(queue_valid),
        "contract_valid": bool(contract_valid),
        "telemetry_valid_worker_count": len(valid_worker_rows),
        "health_observation_count": len(health_values),
        "feasible_green_sites": [x["site_id"] for x in green_records],
        "feasible_brown_sites": [x["site_id"] for x in brown_records],
        "feasible_destinations": destination_records,
        "terminal_no_action": bool(not mask.any()),
        "state_finite": bool(np.isfinite(state).all()),
    }

    if state.shape != (11,) or not np.isfinite(state).all():
        raise AssertionError("State must be finite float32 with shape (11,)")

    return {
        "state": state,
        "action_mask": mask,
        "action_names": ACTION_NAMES,
        "diagnostics": diagnostics,
    }


def select_destination(action, result):
    """Apply the MDP's deterministic site tie-breaks to a built state."""
    if action not in (PLACE_GREEN, PLACE_BROWN, NETWORK_FIRST):
        raise ValueError("A placement action is required")
    if result["action_mask"][action] != 1:
        raise ValueError("Requested action is masked")

    records = result["diagnostics"]["feasible_destinations"]
    if action == PLACE_GREEN:
        candidates = [x for x in records if x["carbon_group"] == "GREEN"]
        key = lambda x: (x["carbon_gco2_per_kwh"], x["transfer_seconds"], x["site_id"])
    elif action == PLACE_BROWN:
        candidates = [x for x in records if x["carbon_group"] == "BROWN"]
        key = lambda x: (x["carbon_gco2_per_kwh"], x["transfer_seconds"], x["site_id"])
    else:
        candidates = records
        key = lambda x: (x["transfer_seconds"], x["carbon_gco2_per_kwh"], x["site_id"])

    if not candidates:
        raise ValueError("No feasible destination for requested action")
    return min(candidates, key=key)
