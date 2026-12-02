"""Isolated mask-aware CQL baseline for the 11-state/4-action placement MDP."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_


STATE_DIM, ACTION_DIM = 11, 4
FEATURES = [
    "c_green", "c_brown", "fc_green", "fc_brown",
    "net_green", "net_brown", "queue_norm", "cpu_headroom",
    "memory_headroom", "health_score", "deadline_slack",
]
ACTIONS = {
    "0": "PLACE_GREEN", "1": "PLACE_BROWN",
    "2": "DEFER", "3": "NETWORK_FIRST",
}


class PlacementQNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(STATE_DIM, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, ACTION_DIM),
        )

    def forward(self, state):
        return self.network(state)


def compute_cql_loss(policy, target, *, states, actions, rewards,
                     next_states, dones, action_masks, next_action_masks,
                     gamma=0.99, alpha=1.0):
    """CQL loss; infeasible actions are excluded from both Q maxima and LSE."""
    q_all = policy(states)
    if q_all.shape != (len(actions), ACTION_DIM):
        raise ValueError("Policy must return (batch, 4) Q-values")

    action_masks = action_masks.bool()
    next_action_masks = next_action_masks.bool()
    dones = dones.bool()

    if action_masks.shape != q_all.shape or next_action_masks.shape != q_all.shape:
        raise ValueError("Action masks must have shape (batch, 4)")
    if not action_masks.any(dim=1).all():
        raise ValueError("Every current state must have at least one feasible action")
    if not action_masks.gather(1, actions.long().view(-1, 1)).all():
        raise ValueError("Dataset contains an action forbidden by its current mask")
    if ((~dones) & (~next_action_masks.any(dim=1))).any():
        raise ValueError("Nonterminal next state has no feasible action")

    q_logged = q_all.gather(1, actions.long().view(-1, 1)).squeeze(1)
    conservative_q = q_all.masked_fill(~action_masks, -torch.inf)
    conservative_gap = (
        torch.logsumexp(conservative_q, dim=1) - q_logged
    ).mean()

    with torch.no_grad():
        q_next = target(next_states)
        q_next = q_next.masked_fill(~next_action_masks, -torch.inf)
        max_next = q_next.max(dim=1).values
        max_next = torch.where(dones, torch.zeros_like(max_next), max_next)
        td_target = rewards + float(gamma) * max_next

    td_loss = F.smooth_l1_loss(q_logged, td_target)
    total = td_loss + float(alpha) * conservative_gap
    return {
        "loss": total,
        "td_loss": td_loss,
        "conservative_gap": conservative_gap,
        "q_logged_mean": q_logged.detach().mean(),
        "td_target_mean": td_target.detach().mean(),
    }


def self_test():
    torch.manual_seed(42)
    policy, target = PlacementQNetwork(), PlacementQNetwork()
    states = torch.zeros(2, STATE_DIM)
    actions = torch.tensor([0, 2])
    rewards = torch.tensor([-0.5, -2.0])
    next_states = torch.zeros(2, STATE_DIM)
    masks = torch.tensor([[1, 0, 1, 0], [0, 0, 1, 1]])
    next_masks = torch.tensor([[1, 0, 0, 1], [0, 0, 0, 0]])
    dones = torch.tensor([False, True])

    result = compute_cql_loss(
        policy, target, states=states, actions=actions, rewards=rewards,
        next_states=next_states, dones=dones, action_masks=masks,
        next_action_masks=next_masks,
    )
    assert torch.isfinite(result["loss"])
    assert torch.isfinite(result["conservative_gap"])

    # Terminal target must equal its reward: no bootstrap.
    with torch.no_grad():
        assert abs(float(result["td_target_mean"]) -
                   float((rewards[0] + 0.99 * target(next_states)[0][[0, 3]].max()
                          + rewards[1]) / 2)) < 1e-5

    bad_actions = actions.clone()
    bad_actions[0] = 1
    try:
        compute_cql_loss(
            policy, target, states=states, actions=bad_actions, rewards=rewards,
            next_states=next_states, dones=dones, action_masks=masks,
            next_action_masks=next_masks,
        )
        raise AssertionError("Invalid logged action was not rejected")
    except ValueError:
        pass

    try:
        compute_cql_loss(
            policy, target, states=states, actions=actions, rewards=rewards,
            next_states=next_states, dones=torch.tensor([False, False]),
            action_masks=masks, next_action_masks=next_masks,
        )
        raise AssertionError("Empty nonterminal next mask was not rejected")
    except ValueError:
        pass

    assert tuple(policy(torch.zeros(1, STATE_DIM)).shape) == (1, ACTION_DIM)
    print("PASS: 11/4 network, masked CQL, terminal handling and invalid-action checks")


def load_dataset(path):
    d = dict(np.load(path, allow_pickle=False))
    required = {
        "states", "actions", "rewards", "next_states", "terminated",
        "truncated", "action_masks", "next_action_masks",
        "episode_ids", "episode_steps",
    }
    if set(d) != required:
        raise ValueError(f"Unexpected dataset keys: {sorted(d)}")

    n = len(d["actions"])
    if d["states"].shape != (n, STATE_DIM) or d["next_states"].shape != (n, STATE_DIM):
        raise ValueError("Expected state and next_state dimensions of 11")
    if d["action_masks"].shape != (n, ACTION_DIM) or d["next_action_masks"].shape != (n, ACTION_DIM):
        raise ValueError("Expected action masks with four columns")
    for key in ("rewards", "terminated", "truncated", "episode_ids", "episode_steps"):
        if d[key].shape != (n,):
            raise ValueError(f"Invalid shape for {key}")
    if not np.isfinite(d["states"]).all() or not np.isfinite(d["next_states"]).all():
        raise ValueError("Non-finite state values")
    if not np.isfinite(d["rewards"]).all():
        raise ValueError("Non-finite rewards")
    if not np.isin(d["actions"], range(ACTION_DIM)).all():
        raise ValueError("Invalid action index")
    if not np.isin(d["action_masks"], [0, 1]).all() or not np.isin(d["next_action_masks"], [0, 1]).all():
        raise ValueError("Masks must be binary")
    if np.any(d["terminated"] & d["truncated"]):
        raise ValueError("A transition cannot be both terminated and truncated")
    if np.any(d["action_masks"].sum(axis=1) == 0):
        raise ValueError("Empty current action mask")
    if np.any(d["action_masks"][np.arange(n), d["actions"]] == 0):
        raise ValueError("Recorded action is masked out")
    done = d["terminated"] | d["truncated"]
    if np.any(d["next_action_masks"][done].sum(axis=1) != 0):
        raise ValueError("Terminal/truncated next masks must be empty")
    if np.any(d["next_action_masks"][~done].sum(axis=1) == 0):
        raise ValueError("Nonterminal next mask is empty")
    return d


def split_episodes(d, seed=20261130):
    episodes = np.unique(d["episode_ids"])
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(episodes)
    n_train = int(0.8 * len(episodes))
    n_val = int(0.1 * len(episodes))
    parts = {
        "train": shuffled[:n_train],
        "validation": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }
    rows = {k: np.flatnonzero(np.isin(d["episode_ids"], ids)) for k, ids in parts.items()}
    if set(parts["train"]) & set(parts["validation"]) or set(parts["train"]) & set(parts["test"]) or set(parts["validation"]) & set(parts["test"]):
        raise AssertionError("Episode leakage")
    if sum(len(v) for v in rows.values()) != len(d["actions"]):
        raise AssertionError("Split does not cover all transitions")
    if set(np.unique(d["actions"][rows["train"]])) != set(range(ACTION_DIM)):
        raise ValueError("Training split does not contain all four actions")
    return parts, rows


def tensors(d, rows):
    return {
        "states": torch.tensor(d["states"][rows], dtype=torch.float32),
        "actions": torch.tensor(d["actions"][rows], dtype=torch.long),
        "rewards": torch.tensor(d["rewards"][rows], dtype=torch.float32),
        "next_states": torch.tensor(d["next_states"][rows], dtype=torch.float32),
        "dones": torch.tensor(
            d["terminated"][rows] | d["truncated"][rows], dtype=torch.bool
        ),
        "action_masks": torch.tensor(d["action_masks"][rows], dtype=torch.bool),
        "next_action_masks": torch.tensor(d["next_action_masks"][rows], dtype=torch.bool),
    }


def evaluate(policy, target, data):
    policy.eval()
    target.eval()
    with torch.no_grad():
        metrics = compute_cql_loss(policy, target, **data)
    return {k: float(v.item()) for k, v in metrics.items()}


def train():
    root = Path(__file__).resolve().parents[1]
    data_path = root / "Workload" / "mdp_placement_transitions_v2.npz"
    output_parent = root / "Workload"
    d = load_dataset(data_path)
    parts, rows = split_episodes(d)
    train_data = tensors(d, rows["train"])
    val_data = tensors(d, rows["validation"])
    test_data = tensors(d, rows["test"])

    torch.manual_seed(20261130)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    policy = PlacementQNetwork()
    target = copy.deepcopy(policy).eval()
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    rng = torch.Generator().manual_seed(20261130)

    batch_size, max_epochs, patience = 64, 200, 15
    best_loss, best_epoch, stale = float("inf"), 0, 0
    best_policy, best_target, logs = None, None, []
    updates = int(np.ceil(len(train_data["actions"]) / batch_size))

    for epoch in range(1, max_epochs + 1):
        policy.train()
        epoch_losses = []
        for _ in range(updates):
            ix = torch.randint(len(train_data["actions"]), (batch_size,), generator=rng)
            batch = {k: v[ix] for k, v in train_data.items()}
            metrics = compute_cql_loss(policy, target, **batch)
            optimizer.zero_grad(set_to_none=True)
            metrics["loss"].backward()
            clip_grad_norm_(policy.parameters(), 10.0)
            optimizer.step()
            epoch_losses.append(float(metrics["loss"].detach()))
        if epoch % 100 == 0:
            target.load_state_dict(policy.state_dict())
        validation = evaluate(policy, target, val_data)
        improved = validation["loss"] < best_loss - 1e-8
        logs.append({
            "epoch": epoch, "train_loss": float(np.mean(epoch_losses)),
            "validation": validation, "selected": improved,
        })
        if improved:
            best_loss, best_epoch, stale = validation["loss"], epoch, 0
            best_policy = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
            best_target = {k: v.detach().cpu().clone() for k, v in target.state_dict().items()}
        else:
            stale += 1
        if stale >= patience:
            break

    if best_policy is None:
        raise RuntimeError("No validation checkpoint selected")
    policy.load_state_dict(best_policy)
    target.load_state_dict(best_target)
    validation_metrics = evaluate(policy, target, val_data)
    test_metrics = evaluate(policy, target, test_data)

    out = output_parent / "placement_cql_v2_run"
    suffix = 2
    while out.exists():
        out = output_parent / f"placement_cql_v1_run_{suffix}"
        suffix += 1
    out.mkdir(parents=True)

    torch.save({
        "format": "placement_cql_11x4_v2",
        "state_size": STATE_DIM, "action_size": ACTION_DIM,
        "state_feature_order": FEATURES, "action_mapping": ACTIONS,
        "seed": 20261130, "alpha": 1.0, "gamma": 0.99,
        "selected_epoch": best_epoch,
        "policy_state_dict": best_policy, "target_state_dict": best_target,
        "validation_metrics": validation_metrics,
    }, out / "best_checkpoint.pt")

    split_record = {
        "seed": 20261130,
        "episode_counts": {k: len(v) for k, v in parts.items()},
        "transition_counts": {k: len(v) for k, v in rows.items()},
        "episode_ids": {k: v.tolist() for k, v in parts.items()},
        "training_action_counts": {
            str(a): int(np.count_nonzero(d["actions"][rows["train"]] == a))
            for a in range(ACTION_DIM)
        },
        "action_counts_by_split": {
            split: {
                str(a): int(np.count_nonzero(d["actions"][rows[split]] == a))
                for a in range(ACTION_DIM)
            }
            for split in ("train", "validation", "test")
        },
    }
    (out / "split_manifest.json").write_text(json.dumps(split_record, indent=2) + "\n")
    (out / "training_log.json").write_text(json.dumps(logs, indent=2) + "\n")
    (out / "metrics.json").write_text(json.dumps({
        "selected_epoch": best_epoch,
        "validation_offline_metrics": validation_metrics,
        "heldout_test_offline_metrics": test_metrics,
        "interpretation": "Offline losses only; not evidence of live or physical multi-site performance.",
    }, indent=2) + "\n")
    print("OUTPUT:", out)
    print("EPISODES:", split_record["episode_counts"])
    print("TRANSITIONS:", split_record["transition_counts"])
    print("TRAIN ACTION COUNTS:", split_record["training_action_counts"])
    print("SELECTED EPOCH:", best_epoch)
    print("VALIDATION:", validation_metrics)
    print("HELD-OUT TEST:", test_metrics)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test() if args.self_test else train()
