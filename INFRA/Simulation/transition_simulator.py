"""Transition and reward simulator for the carbon-health-network MDP v1."""

from math import isfinite

from state_builder import (
    PLACE_GREEN, PLACE_BROWN, DEFER, NETWORK_FIRST,
    ACTION_NAMES, select_destination,
)

DEFAULT_WEIGHTS = {
    "carbon": 1.0,
    "network": 1.0,
    "service_failure": 1.0,
    "deferral": 1.0,
}

ACTION_TO_SELECTION = {
    PLACE_GREEN: PLACE_GREEN,
    PLACE_BROWN: PLACE_BROWN,
    NETWORK_FIRST: NETWORK_FIRST,
}


def _number(value, name, minimum=0.0):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("{} must be numeric".format(name))
    if not isfinite(result) or result < minimum:
        raise ValueError("{} must be finite and >= {}".format(name, minimum))
    return result


def initialize_episode(workload):
    """Initialize per-workload accounting; does not mutate the input."""
    contract = workload.get("validated_contract")
    if not isinstance(contract, dict):
        raise ValueError("Missing validated workload contract")

    deadline = _number(contract.get("deadline_seconds"), "deadline", 0.000001)
    max_wait = _number(contract.get("max_wait_seconds"), "max_wait", 0.0)
    arrival = _number(
        workload.get("arrival_offset_seconds"), "arrival_offset", 0.0
    )

    if max_wait > deadline:
        raise ValueError("Maximum wait cannot exceed deadline")

    return {
        "workload_id": workload.get("workload_id"),
        "arrival_offset_seconds": arrival,
        "original_deadline_seconds": deadline,
        "remaining_deadline_seconds": deadline,
        "maximum_wait_seconds": max_wait,
        "remaining_wait_seconds": max_wait,
        "elapsed_wait_seconds": 0.0,
        "terminal": False,
        "terminal_reason": None,
        "failure_charged": False,
        "placement": None,
        "total_reward": 0.0,
        "transition_count": 0,
    }


def _weights(weights):
    values = dict(DEFAULT_WEIGHTS)
    if weights is not None:
        unknown = set(weights) - set(values)
        if unknown:
            raise ValueError("Unknown reward weights: {}".format(sorted(unknown)))
        values.update(weights)

    for key, value in values.items():
        values[key] = _number(value, "weight." + key, 0.0)
    return values


def _finish_failure(episode, weights, reason):
    """Charge service failure exactly once."""
    if episode["terminal"]:
        raise ValueError("Episode is already terminal")
    if episode["failure_charged"]:
        raise AssertionError("Duplicate service-failure charge")

    reward = -weights["service_failure"]
    episode["terminal"] = True
    episode["terminal_reason"] = reason
    episode["failure_charged"] = True
    episode["total_reward"] += reward
    episode["transition_count"] += 1

    return {
        "reward": reward,
        "components": {
            "carbon": 0.0,
            "network": 0.0,
            "service_failure": 1.0,
            "deferral": 0.0,
        },
        "terminated": True,
        "truncated": False,
        "reason": reason,
        "episode": dict(episode),
    }


def apply_action(
    action,
    state_result,
    workload,
    episode,
    *,
    retry_interval_seconds=30.0,
    weights=None,
):
    """
    Apply one masked action and return reward plus transition metadata.

    A placement action terminates successfully. DEFER advances exact elapsed
    seconds and may terminate in service failure when either budget expires.
    Passing action=None is allowed only when every action is masked; it
    represents terminal no-feasible-action failure.
    """
    if episode.get("terminal"):
        raise ValueError("Cannot transition a terminal episode")

    w = _weights(weights)
    mask = state_result.get("action_mask")
    if mask is None or len(mask) != 4:
        raise ValueError("State result must contain a four-entry action mask")

    if action is None:
        if any(int(x) for x in mask):
            raise ValueError("Cannot terminate: at least one action is available")
        return _finish_failure(episode, w, "no_feasible_action")

    if not isinstance(action, int) or action not in range(4):
        raise ValueError("Action must be an integer in [0, 3]")
    if int(mask[action]) != 1:
        raise ValueError(
            "Action {} ({}) is masked".format(action, ACTION_NAMES[action])
        )

    contract = workload["validated_contract"]

    if action in ACTION_TO_SELECTION:
        destination = select_destination(action, state_result)
        latency_budget_seconds = (
            _number(contract["latency_budget_ms"], "latency_budget_ms", 0.000001)
            / 1000.0
        )
        carbon_cost = min(
            1.0, max(0.0, destination["carbon_gco2_per_kwh"] / 1000.0)
        )
        network_cost = min(
            1.0, max(0.0, destination["transfer_seconds"] / latency_budget_seconds)
        )

        components = {
            "carbon": carbon_cost,
            "network": network_cost,
            "service_failure": 0.0,
            "deferral": 0.0,
        }
        reward = -(
            w["carbon"] * carbon_cost
            + w["network"] * network_cost
        )

        episode["terminal"] = True
        episode["terminal_reason"] = "successful_placement"
        episode["placement"] = {
            "action": ACTION_NAMES[action],
            "site_id": destination["site_id"],
            "carbon_group": destination["carbon_group"],
            "worker": destination["worker"],
            "worker_profile": destination["worker_profile"],
            "carbon_gco2_per_kwh": destination["carbon_gco2_per_kwh"],
            "transfer_seconds": destination["transfer_seconds"],
            "local": destination["transfer_seconds"] == 0.0,
            "site_provenance": destination["provenance"],
        }
        episode["total_reward"] += reward
        episode["transition_count"] += 1

        return {
            "reward": float(reward),
            "components": components,
            "terminated": True,
            "truncated": False,
            "reason": "successful_placement",
            "destination": dict(destination),
            "episode": dict(episode),
        }

    if action != DEFER:
        raise AssertionError("Unhandled action")

    retry = _number(retry_interval_seconds, "retry_interval_seconds", 0.000001)
    remaining_deadline = _number(
        episode["remaining_deadline_seconds"], "remaining_deadline", 0.0
    )
    remaining_wait = _number(
        episode["remaining_wait_seconds"], "remaining_wait", 0.0
    )
    max_wait = _number(
        episode["maximum_wait_seconds"], "maximum_wait", 0.0
    )

    if max_wait <= 0 or remaining_wait <= 0 or remaining_deadline <= 0:
        raise ValueError("Deferral budget is exhausted")

    elapsed = min(retry, remaining_wait, remaining_deadline)
    if elapsed <= 0:
        raise AssertionError("A valid DEFER action must advance time")

    episode["elapsed_wait_seconds"] += elapsed
    episode["remaining_wait_seconds"] = max(0.0, remaining_wait - elapsed)
    episode["remaining_deadline_seconds"] = max(
        0.0, remaining_deadline - elapsed
    )

    defer_cost = min(1.0, elapsed / max_wait)
    reward = -w["deferral"] * defer_cost

    episode["total_reward"] += reward
    episode["transition_count"] += 1

    deadline_expired = episode["remaining_deadline_seconds"] <= 1e-9
    wait_expired = episode["remaining_wait_seconds"] <= 1e-9

    if deadline_expired or wait_expired:
        if episode["failure_charged"]:
            raise AssertionError("Duplicate service-failure charge")
        failure_reward = -w["service_failure"]
        reward += failure_reward
        episode["total_reward"] += failure_reward
        episode["failure_charged"] = True
        episode["terminal"] = True
        episode["terminal_reason"] = (
            "deadline_expired" if deadline_expired else "maximum_wait_exhausted"
        )
        reason = episode["terminal_reason"]
        service_failure_cost = 1.0
    else:
        reason = "deferred"
        service_failure_cost = 0.0

    next_replay_offset = (
        episode["arrival_offset_seconds"] + episode["elapsed_wait_seconds"]
    )
    next_replay_step = int(next_replay_offset // 300.0)

    return {
        "reward": float(reward),
        "components": {
            "carbon": 0.0,
            "network": 0.0,
            "service_failure": service_failure_cost,
            "deferral": defer_cost,
        },
        "wait_increment_seconds": elapsed,
        "next_replay_offset_seconds": next_replay_offset,
        "next_replay_step": next_replay_step,
        "terminated": bool(episode["terminal"]),
        "truncated": False,
        "reason": reason,
        "episode": dict(episode),
    }
