"""Build deterministic offline transitions for placement MDP v1."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from state_builder import (
    PLACE_GREEN, PLACE_BROWN, DEFER, NETWORK_FIRST,
    build_state, select_destination,
)
from transition_simulator import initialize_episode, apply_action


ROOT = Path(__file__).resolve().parents[1]
WORKLOAD_FILE = ROOT / "Workload" / "synthetic_workloads_v2.jsonl"
SCENARIO_FILE = ROOT / "Workload" / "combined_scenario_v1.npz"
POOL_FILE = ROOT / "Simulation" / "compute_pools_v1.json"
SPEC_FILE = ROOT / "Simulation" / "mdp_spec_v1.json"

OUTPUT = ROOT / "Workload" / "mdp_placement_transitions_v2.npz"
MANIFEST = ROOT / "Workload" / "mdp_placement_transitions_v2_manifest.json"

SEED = 43
EXPLORATION_RATE = 0.15
DEFER_EXPLORATION_RATE = 0.25
SNAPSHOT_SECONDS = 300.0
REPLAY_STEPS = 288


def load_inputs():
    with WORKLOAD_FILE.open() as f:
        workloads = [json.loads(line) for line in f if line.strip()]

    scenario_file = np.load(SCENARIO_FILE, allow_pickle=True)
    scenario = {key: scenario_file[key] for key in scenario_file.files}

    with POOL_FILE.open() as f:
        pool = json.load(f)

    with SPEC_FILE.open() as f:
        spec = json.load(f)

    if spec.get("state", {}).get("dimension") != 11:
        raise ValueError("MDP specification state dimension is not 11")
    if spec.get("actions", {}).get("dimension") != 4:
        raise ValueError("MDP specification action dimension is not 4")

    if len(scenario["network_values"]) != REPLAY_STEPS:
        raise ValueError("Unexpected network replay horizon")

    return workloads, scenario, pool, spec


def build_observation(workload, episode, step, queue_size, scenario, pool):
    carbon_index = min(step // 12, len(scenario["carbon_site_values"]) - 1)
    carbon = scenario["carbon_site_values"][carbon_index]

    # Persistence baseline: no future carbon values are read.
    forecast_green = float(np.mean(carbon[[0, 1, 2]]))
    forecast_brown = float(np.mean(carbon[[3, 4]]))

    # Carbon is hourly; age is the offset within its current hourly bin.
    carbon_age = float((step % 12) * 300)

    current_offset = (
        float(workload["arrival_offset_seconds"])
        + float(episode["elapsed_wait_seconds"])
    )
    next_boundary = (
        int(current_offset // SNAPSHOT_SECONDS) + 1
    ) * SNAPSHOT_SECONDS
    defer_interval = next_boundary - current_offset

    # Never defer beyond the final available network snapshot.
    if next_boundary >= REPLAY_STEPS * SNAPSHOT_SECONDS:
        defer_interval = 0.0

    result = build_state(
        workload=workload,
        replay_step=step,
        scenario=scenario,
        compute_pool=pool,
        queue_length=queue_size,
        remaining_deadline_seconds=episode["remaining_deadline_seconds"],
        remaining_wait_seconds=episode["remaining_wait_seconds"],
        defer_interval_seconds=defer_interval,
        carbon_age_seconds=carbon_age,
        worker_telemetry_age_seconds=0,
        forecast_age_seconds=carbon_age,
        forecast_green_gco2_per_kwh=forecast_green,
        forecast_brown_gco2_per_kwh=forecast_brown,
        forecast_source="PERSISTENCE",
        carbon_max_age_seconds=7200,
        worker_telemetry_max_age_seconds=300,
        forecast_max_age_seconds=3600,
        network_snapshot_age_seconds=0,
        network_max_age_seconds=600,
        allow_persistence_forecast=True,
    )
    result["defer_interval_seconds"] = defer_interval
    return result


def choose_action(state_result, workload, rng):
    mask = state_result["action_mask"]
    legal = [i for i, enabled in enumerate(mask) if int(enabled) == 1]

    if not legal:
        return None

    # Targeted DEFER exploration improves coverage only where waiting
    # reaches a real future snapshot and fits both remaining budgets.
    if DEFER in legal and rng.random() < DEFER_EXPLORATION_RATE:
        return DEFER

    # General epsilon exploration remains restricted to legal actions.
    if rng.random() < EXPLORATION_RATE:
        return int(rng.choice(legal))

    placements = [
        action for action in (PLACE_GREEN, PLACE_BROWN, NETWORK_FIRST)
        if action in legal
    ]

    if not placements:
        return DEFER if DEFER in legal else None

    budget_seconds = (
        float(workload["validated_contract"]["latency_budget_ms"]) / 1000.0
    )

    def immediate_cost(action):
        destination = select_destination(action, state_result)
        carbon = destination["carbon_gco2_per_kwh"] / 1000.0
        network = destination["transfer_seconds"] / budget_seconds
        return carbon + network, action

    return min(placements, key=immediate_cost)


def main():
    workloads, scenario, pool, spec = load_inputs()
    workloads.sort(key=lambda w: (
        float(w["arrival_offset_seconds"]), w["workload_id"]
    ))

    arrival_counts = Counter(
        min(int(float(w["arrival_offset_seconds"]) // 300), REPLAY_STEPS - 1)
        for w in workloads
    )

    rng = np.random.default_rng(SEED)

    states = []
    next_states = []
    actions = []
    rewards = []
    terminated_flags = []
    truncated_flags = []
    action_masks = []
    next_action_masks = []
    episode_ids = []
    episode_steps = []

    episode_summaries = []
    reason_counts = Counter()
    action_counts = Counter()
    component_totals = Counter()

    for episode_id, workload in enumerate(workloads):
        episode = initialize_episode(workload)
        arrival_step = min(
            int(float(workload["arrival_offset_seconds"]) // 300),
            REPLAY_STEPS - 1,
        )
        queue_size = arrival_counts[arrival_step]
        step = arrival_step
        local_step = 0

        while not episode["terminal"]:
            if step >= REPLAY_STEPS:
                # The replay has ended. Do not reuse its last network snapshot.
                episode["terminal_reason"] = "replay_horizon_exhausted"
                episode["terminal"] = True
                break

            observation = build_observation(
                workload, episode, step, queue_size, scenario, pool
            )
            action = choose_action(observation, workload, rng)
            result = apply_action(
                action,
                observation,
                workload,
                episode,
                retry_interval_seconds=observation["defer_interval_seconds"],
            )

            next_observation = None
            truncated = False

            if not result["terminated"]:
                next_step = result["next_replay_step"]

                if next_step >= REPLAY_STEPS:
                    # Preserve this as truncation, not a fabricated SLA failure.
                    truncated = True
                else:
                    next_observation = build_observation(
                        workload,
                        episode,
                        next_step,
                        queue_size,
                        scenario,
                        pool,
                    )

            states.append(observation["state"])
            actions.append(-1 if action is None else action)
            rewards.append(result["reward"])
            terminated_flags.append(bool(result["terminated"]))
            truncated_flags.append(truncated)
            action_masks.append(observation["action_mask"])
            next_states.append(
                np.zeros(11, dtype=np.float32)
                if next_observation is None
                else next_observation["state"]
            )
            next_action_masks.append(
                np.zeros(4, dtype=np.int8)
                if next_observation is None
                else next_observation["action_mask"]
            )
            episode_ids.append(episode_id)
            episode_steps.append(local_step)

            action_counts["NO_ACTION" if action is None else
                          observation["action_names"][action]] += 1
            for name, value in result["components"].items():
                component_totals[name] += float(value)

            local_step += 1

            if truncated:
                episode["terminal_reason"] = "replay_horizon_truncated"
                episode["terminal"] = True
                break

            if result["terminated"]:
                break

            step = result["next_replay_step"]

        reason = episode["terminal_reason"] or "unknown"
        reason_counts[reason] += 1
        episode_summaries.append({
            "workload_id": workload["workload_id"],
            "arrival_step": arrival_step,
            "transitions": local_step,
            "terminal_reason": reason,
            "placement": episode["placement"],
            "total_reward": float(episode["total_reward"]),
            "elapsed_wait_seconds": float(episode["elapsed_wait_seconds"]),
        })

    arrays = {
        "states": np.asarray(states, dtype=np.float32),
        "actions": np.asarray(actions, dtype=np.int64),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "next_states": np.asarray(next_states, dtype=np.float32),
        "terminated": np.asarray(terminated_flags, dtype=np.bool_),
        "truncated": np.asarray(truncated_flags, dtype=np.bool_),
        "action_masks": np.asarray(action_masks, dtype=np.int8),
        "next_action_masks": np.asarray(next_action_masks, dtype=np.int8),
        "episode_ids": np.asarray(episode_ids, dtype=np.int32),
        "episode_steps": np.asarray(episode_steps, dtype=np.int16),
    }

    if arrays["states"].shape != (len(actions), 11):
        raise AssertionError("Invalid state array shape")
    if arrays["next_states"].shape != (len(actions), 11):
        raise AssertionError("Invalid next-state array shape")
    if arrays["action_masks"].shape != (len(actions), 4):
        raise AssertionError("Invalid action-mask shape")
    if not np.isfinite(arrays["states"]).all():
        raise AssertionError("Non-finite states")
    if not np.isfinite(arrays["next_states"]).all():
        raise AssertionError("Non-finite next states")
    if not np.isfinite(arrays["rewards"]).all():
        raise AssertionError("Non-finite rewards")
    if np.any(arrays["actions"] < -1) or np.any(arrays["actions"] > 3):
        raise AssertionError("Invalid action index")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT, **arrays)

    manifest = {
        "schema_version": "1.0.0",
        "dataset": OUTPUT.name,
        "state_dim": 11,
        "action_dim": 4,
        "state_dtype": "float32",
        "action_dtype": "int64",
        "transition_count": len(actions),
        "workload_episode_count": len(workloads),
        "seed": SEED,
        "exploration_rate": EXPLORATION_RATE,
        "defer_exploration_rate_when_legal": DEFER_EXPLORATION_RATE,
        "defer_interval": (
            "Exact seconds to the next available five-minute network "
            "snapshot boundary; masked if outside remaining wait/deadline "
            "budgets or beyond the replay horizon."
        ),
        "forecast_source": "PERSISTENCE",
        "forecast_note": "Current-hour group mean; no future carbon leakage.",
        "behaviour_policy": (
            "Seeded targeted DEFER exploration with probability 0.25 when "
            "DEFER is legal; otherwise epsilon exploration over legal "
            "actions at 0.15; otherwise minimum immediate carbon plus "
            "normalized transfer cost among feasible placements."
        ),
        "queue_feature_note": (
            "Number of workloads arriving in the same five-minute bucket; "
            "arrival-burst proxy, not a measured pending-pod queue."
        ),
        "compute_pool_note": (
            "Static synthetic compute snapshot reused independently for "
            "each workload episode; no cross-episode resource reservations."
        ),
        "replay_horizon_steps": REPLAY_STEPS,
        "horizon_note": (
            "DEFER is masked when the next five-minute network snapshot "
            "would be outside the replay horizon. The final snapshot is "
            "never reused."
        ),
        "generalization_note": (
            "Workload seed differs from v1, but the carbon/network scenario "
            "and compute pool are reused. This is not an unseen-environment "
            "or independent-scenario evaluation."
        ),
        "provenance": {
            "workloads": "SYNTHETIC",
            "network": "SIMULATED",
            "compute_pool": "SIMULATED",
            "carbon": "MEASURED historical 2025 sample",
            "forecast": "PERSISTENCE baseline",
        },
        "action_counts": dict(action_counts),
        "terminal_reason_counts": dict(reason_counts),
        "reward_component_totals": dict(component_totals),
        "episode_summaries": episode_summaries,
    }

    with MANIFEST.open("w") as f:
        json.dump(manifest, f, indent=2)

    print("DATASET:", OUTPUT)
    print("MANIFEST:", MANIFEST)
    print("TRANSITIONS:", len(actions))
    print("EPISODES:", len(workloads))
    print("STATE SHAPE:", arrays["states"].shape)
    print("ACTION MASK SHAPE:", arrays["action_masks"].shape)
    print("ACTIONS:", dict(action_counts))
    print("TERMINAL REASONS:", dict(reason_counts))
    print("REWARD COMPONENT TOTALS:", dict(component_totals))
    print("PASS: 11-state / 4-action replay dataset built")


if __name__ == "__main__":
    main()
