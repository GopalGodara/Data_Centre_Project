
import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
SIM = ROOT / "INFRA" / "Simulation"
sys.path.insert(0, str(SIM))

from state_builder import (
    PLACE_GREEN,
    PLACE_BROWN,
    NETWORK_FIRST,
    build_state,
    select_destination,
    _telemetry_valid,
    _capacity,
    _worker_candidates,
)
from build_mdp_dataset_v2 import load_inputs, build_observation
from transition_simulator import initialize_episode, apply_action


@pytest.fixture(scope="module")
def inputs():
    workloads, scenario, pool, spec = load_inputs()
    return workloads, scenario, pool, spec


@pytest.fixture
def observation(inputs):
    workloads, scenario, pool, _ = inputs
    workload = workloads[0]
    episode = initialize_episode(workload)
    result = build_observation(workload, episode, 0, 1, scenario, pool)
    return workload, episode, result


def test_real_v2_state_contract(observation):
    _, _, result = observation
    state = result["state"]
    mask = result["action_mask"]

    assert state.shape == (11,)
    assert np.isfinite(state).all()
    assert len(mask) == 4
    assert all(int(x) in (0, 1) for x in mask)
    assert len(result["action_names"]) == 4


def test_destination_selection_respects_action_mask(observation):
    _, _, result = observation

    for action in (PLACE_GREEN, PLACE_BROWN, NETWORK_FIRST):
        if result["action_mask"][action]:
            destination = select_destination(action, result)
            assert destination in result["diagnostics"]["feasible_destinations"]

    masked = [
        action for action in (PLACE_GREEN, PLACE_BROWN, NETWORK_FIRST)
        if not result["action_mask"][action]
    ]
    if masked:
        with pytest.raises(ValueError):
            select_destination(masked[0], result)


def test_destination_tie_breaking(observation):
    _, _, result = observation
    records = result["diagnostics"]["feasible_destinations"]

    if result["action_mask"][NETWORK_FIRST]:
        expected = min(
            records,
            key=lambda x: (
                x["transfer_seconds"],
                x["carbon_gco2_per_kwh"],
                x["site_id"],
            ),
        )
        assert select_destination(NETWORK_FIRST, result) == expected


def test_telemetry_rejects_utilisation_above_one(inputs):
    _, _, pool, _ = inputs
    worker = copy.deepcopy(pool["sites"]["IN-NE"]["workers"][0])
    worker["window"]["cpu"][0] = 1.01
    assert _telemetry_valid(worker) is False


def test_zero_available_capacity_is_valid_but_not_placeable(inputs):
    _, _, pool, _ = inputs
    worker = copy.deepcopy(pool["sites"]["IN-NE"]["workers"][0])
    worker["available_cpu"] = "0"
    assert _capacity(worker)[2] == 0


def test_defer_is_masked_when_no_wait_budget(inputs):
    workloads, scenario, pool, _ = inputs
    workload = workloads[0]
    episode = initialize_episode(workload)

    result = build_state(
        workload, 0, scenario, pool, 1,
        episode["remaining_deadline_seconds"],
        remaining_wait_seconds=0,
        defer_interval_seconds=30,
        carbon_age_seconds=0,
        worker_telemetry_age_seconds=0,
        forecast_age_seconds=0,
        forecast_green_gco2_per_kwh=300,
        forecast_brown_gco2_per_kwh=550,
        forecast_source="PERSISTENCE",
        carbon_max_age_seconds=7200,
        worker_telemetry_max_age_seconds=300,
        forecast_max_age_seconds=3600,
        network_snapshot_age_seconds=0,
        network_max_age_seconds=600,
        allow_persistence_forecast=True,
    )
    assert result["action_mask"][2] == 0


def test_terminal_episode_rejects_another_transition(inputs, observation):
    workload, episode, result = observation
    legal = next(
        (i for i in (PLACE_GREEN, PLACE_BROWN, NETWORK_FIRST)
         if result["action_mask"][i]),
        None,
    )
    if legal is None:
        pytest.skip("No placement action is feasible in this fixture")

    outcome = apply_action(legal, result, workload, episode)
    assert outcome["terminated"] is True
    assert outcome["episode"]["terminal"] is True

    with pytest.raises(ValueError):
        apply_action(legal, result, workload, episode)


def _build_with_freshness(workload, episode, scenario, pool, **overrides):
    args = {
        "workload": workload,
        "replay_step": 0,
        "scenario": scenario,
        "compute_pool": pool,
        "queue_length": 1,
        "remaining_deadline_seconds": episode["remaining_deadline_seconds"],
        "remaining_wait_seconds": episode["remaining_wait_seconds"],
        "defer_interval_seconds": 30,
        "carbon_age_seconds": 0,
        "worker_telemetry_age_seconds": 0,
        "forecast_age_seconds": 0,
        "forecast_green_gco2_per_kwh": 300,
        "forecast_brown_gco2_per_kwh": 550,
        "forecast_source": "PERSISTENCE",
        "carbon_max_age_seconds": 7200,
        "worker_telemetry_max_age_seconds": 300,
        "forecast_max_age_seconds": 3600,
        "network_snapshot_age_seconds": 0,
        "network_max_age_seconds": 600,
        "allow_persistence_forecast": True,
    }
    args.update(overrides)
    return build_state(**args)


@pytest.mark.parametrize(
    "override, diagnostic",
    [
        ({"carbon_age_seconds": 7201}, "carbon_fresh"),
        ({"forecast_age_seconds": 3601}, "forecast_source"),
        ({"worker_telemetry_age_seconds": 301}, "worker_telemetry_fresh"),
    ],
)
def test_stale_inputs_block_all_placement(inputs, override, diagnostic):
    workloads, scenario, pool, _ = inputs
    workload = workloads[0]
    episode = initialize_episode(workload)

    result = _build_with_freshness(
        workload, episode, scenario, pool, **override
    )

    for action in (PLACE_GREEN, PLACE_BROWN, NETWORK_FIRST):
        assert result["action_mask"][action] == 0

    if diagnostic == "forecast_source":
        assert result["diagnostics"][diagnostic] == "INVALID"
    else:
        assert result["diagnostics"][diagnostic] is False


def test_stale_network_allows_only_local_placement(inputs):
    workloads, scenario, pool, _ = inputs
    workload = workloads[0]
    episode = initialize_episode(workload)

    result = _build_with_freshness(
        workload, episode, scenario, pool,
        network_snapshot_age_seconds=601,
    )

    source_site = workload["validated_contract"]["data_site"]
    destinations = result["diagnostics"]["feasible_destinations"]

    assert all(x["site_id"] == source_site for x in destinations)
    assert result["diagnostics"]["network_snapshot_fresh"] is False


def test_worker_resource_fit_rejects_insufficient_capacity(inputs):
    _, _, pool, _ = inputs
    worker = copy.deepcopy(pool["sites"]["IN-NE"]["workers"][0])

    worker["available_cpu"] = "0"
    valid, admitted = _worker_candidates(
        "IN-NE", [worker], required_cpu=0.1, required_memory=1
    )
    assert len(valid) == 1
    assert admitted == []

    worker["available_cpu"] = "4"
    worker["available_memory"] = "1"
    valid, admitted = _worker_candidates(
        "IN-NE", [worker], required_cpu=0.1, required_memory=2
    )
    assert len(valid) == 1
    assert admitted == []


def test_defer_is_bounded_by_remaining_wait(inputs):
    workloads, scenario, pool, _ = inputs
    workload = workloads[0]
    episode = initialize_episode(workload)
    episode["remaining_wait_seconds"] = 2.0

    result = _build_with_freshness(
        workload, episode, scenario, pool,
        defer_interval_seconds= 2.0,
    )
    assert result["action_mask"][2] == 1

    outcome = apply_action(
        2, result, workload, episode,
        retry_interval_seconds=30.0,
    )
    assert outcome["wait_increment_seconds"] == 2.0
    assert outcome["terminated"] is True
    assert outcome["reason"] == "maximum_wait_exhausted"
    assert outcome["episode"]["remaining_wait_seconds"] == 0.0


def test_defer_is_bounded_by_remaining_deadline(inputs):
    workloads, scenario, pool, _ = inputs
    workload = workloads[0]
    episode = initialize_episode(workload)
    episode["remaining_deadline_seconds"] = 2.0

    result = _build_with_freshness(
        workload, episode, scenario, pool,
        defer_interval_seconds= 2.0,
    )
    assert result["action_mask"][2] == 1

    outcome = apply_action(
        2, result, workload, episode,
        retry_interval_seconds=30.0,
    )
    assert outcome["wait_increment_seconds"] == 2.0
    assert outcome["terminated"] is True
    assert outcome["reason"] == "deadline_expired"
    assert outcome["episode"]["remaining_deadline_seconds"] == 0.0
