"""Masked 11-state / 4-action Double DQN initialised from CQL v2."""

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


STATE_SIZE = 11
ACTION_SIZE = 4

STATE_FEATURE_ORDER = (
    "carbon_green_current",
    "carbon_brown_current",
    "carbon_green_forecast",
    "carbon_brown_forecast",
    "network_green_cost",
    "network_brown_cost",
    "queue_norm",
    "cpu_headroom",
    "memory_headroom",
    "health_score",
    "deadline_slack",
)

CHECKPOINT_FEATURE_ORDER = (
    "c_green",
    "c_brown",
    "fc_green",
    "fc_brown",
    "net_green",
    "net_brown",
    "queue_norm",
    "cpu_headroom",
    "memory_headroom",
    "health_score",
    "deadline_slack",
)

ACTION_MAPPING = {
    "0": "PLACE_GREEN",
    "1": "PLACE_BROWN",
    "2": "DEFER",
    "3": "NETWORK_FIRST",
}


class QNetwork(nn.Module):
    """CQL-compatible fully connected Q-network."""

    def __init__(self, state_size=STATE_SIZE, action_size=ACTION_SIZE):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_size),
        )

    def forward(self, state):
        return self.network(state)


class DQNAgent:
    """Masked Double DQN with experience replay and CQL v2 initialisation."""

    def __init__(
        self,
        state_size=STATE_SIZE,
        action_size=ACTION_SIZE,
        *,
        gamma=0.99,
        learning_rate=1e-4,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        batch_size=64,
        memory_size=20000,
        target_update_interval=250,
        device=None,
    ):
        if state_size != STATE_SIZE or action_size != ACTION_SIZE:
            raise ValueError("This agent requires the canonical 11-state/4-action MDP")

        self.state_size = state_size
        self.action_size = action_size
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.batch_size = int(batch_size)
        self.target_update_interval = int(target_update_interval)

        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if self.batch_size < 1 or self.target_update_interval < 1:
            raise ValueError("batch_size and target_update_interval must be positive")

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.policy_net = QNetwork(state_size, action_size).to(self.device)
        self.target_net = QNetwork(state_size, action_size).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(
            self.policy_net.parameters(),
            lr=float(learning_rate),
        )
        self.loss_fn = nn.SmoothL1Loss()
        self.memory = deque(maxlen=int(memory_size))
        self.training_steps = 0

    @staticmethod
    def _state_array(state):
        array = np.asarray(state, dtype=np.float32)
        if array.shape != (STATE_SIZE,):
            raise ValueError("State must have shape (11,), got {}".format(array.shape))
        if not np.isfinite(array).all():
            raise ValueError("State contains NaN or infinity")
        return array

    @staticmethod
    def _mask_array(mask, *, allow_empty=False):
        array = np.asarray(mask, dtype=np.int8)
        if array.shape != (ACTION_SIZE,):
            raise ValueError("Action mask must have shape (4,)")
        if not np.isin(array, (0, 1)).all():
            raise ValueError("Action mask must contain only 0/1")
        if not allow_empty and not array.any():
            raise ValueError("No legal action is available")
        return array

    def choose_action(self, state, action_mask, training=True):
        """Choose only a legal action using masked epsilon-greedy exploration."""
        state = self._state_array(state)
        mask = self._mask_array(action_mask)
        legal = np.flatnonzero(mask)

        if training and random.random() < self.epsilon:
            return int(random.choice(legal.tolist()))

        with torch.no_grad():
            tensor = torch.as_tensor(
                state, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            q_values = self.policy_net(tensor).squeeze(0)
            invalid = torch.as_tensor(mask == 0, device=self.device)
            q_values[invalid] = -torch.inf
            return int(torch.argmax(q_values).item())

    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        terminated,
        action_mask,
        next_action_mask,
        truncated=False,
    ):
        """Store a transition; truncation is distinct from true termination."""
        state = self._state_array(state)
        next_state = self._state_array(next_state)
        action_mask = self._mask_array(action_mask)
        next_action_mask = self._mask_array(
            next_action_mask, allow_empty=True
        )

        action = int(action)
        reward = float(reward)

        if action not in range(ACTION_SIZE):
            raise ValueError("Action index must be in [0, 3]")
        if action_mask[action] != 1:
            raise ValueError("Cannot store a transition with a masked action")
        if not np.isfinite(reward):
            raise ValueError("Reward must be finite")
        if terminated and next_action_mask.any():
            raise ValueError("A terminated transition must have an empty next mask")
        if not terminated and not truncated and not next_action_mask.any():
            raise ValueError("Non-terminal transition requires a legal next action")

        self.memory.append(
            (
                state.copy(),
                action,
                reward,
                next_state.copy(),
                bool(terminated),
                bool(truncated),
                action_mask.copy(),
                next_action_mask.copy(),
            )
        )

    def train_step(self):
        """Perform one masked Double-DQN update."""
        if len(self.memory) < self.batch_size:
            return None

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states = [], [], [], []
        terminated, truncated, masks, next_masks = [], [], [], []

        for item in batch:
            s, a, r, ns, term, trunc, mask, next_mask = item
            states.append(s)
            actions.append(a)
            rewards.append(r)
            next_states.append(ns)
            terminated.append(term)
            truncated.append(trunc)
            masks.append(mask)
            next_masks.append(next_mask)

        states = torch.as_tensor(np.asarray(states), device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(np.asarray(next_states), device=self.device)
        terminated = torch.as_tensor(
            terminated, dtype=torch.bool, device=self.device
        )
        truncated = torch.as_tensor(
            truncated, dtype=torch.bool, device=self.device
        )
        masks = torch.as_tensor(
            np.asarray(masks), dtype=torch.bool, device=self.device
        )
        next_masks = torch.as_tensor(
            np.asarray(next_masks), dtype=torch.bool, device=self.device
        )

        if not masks.gather(1, actions.unsqueeze(1)).all():
            raise ValueError("Replay contains an action invalid under its mask")

        predicted_q = self.policy_net(states).gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)

        # A time-limit truncation is not an MDP terminal failure. Bootstrap
        # from its valid next state when available. True terminal transitions
        # never bootstrap.
        bootstrap = ~(terminated)
        has_next_action = next_masks.any(dim=1)
        bootstrap = bootstrap & has_next_action

        next_q = torch.zeros_like(rewards)
        indices = torch.nonzero(bootstrap, as_tuple=False).squeeze(1)

        if indices.numel() > 0:
            with torch.no_grad():
                online_next = self.policy_net(next_states[indices])
                legal_next_masks = next_masks[indices]
                online_next = online_next.masked_fill(
                    ~legal_next_masks, -torch.inf
                )
                next_actions = online_next.argmax(dim=1, keepdim=True)

                target_next = self.target_net(next_states[indices])
                selected_target = target_next.gather(
                    1, next_actions
                ).squeeze(1)
                next_q[indices] = selected_target

        targets = rewards + self.gamma * next_q
        loss = self.loss_fn(predicted_q, targets)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.training_steps += 1
        if self.training_steps % self.target_update_interval == 0:
            self.update_target_network()

        if self.epsilon > self.epsilon_min:
            self.epsilon = max(
                self.epsilon_min,
                self.epsilon * self.epsilon_decay,
            )

        return float(loss.detach().cpu().item())

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

    def load_cql_checkpoint(self, checkpoint_path):
        """Strictly transfer the selected CQL v2 policy into both DQN networks."""
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )

        expected = {
            "format": "placement_cql_11x4_v2",
            "state_size": STATE_SIZE,
            "action_size": ACTION_SIZE,
        }
        for key, value in expected.items():
            if checkpoint.get(key) != value:
                raise ValueError(
                    "CQL checkpoint mismatch for {}: expected {!r}, got {!r}".format(
                        key, value, checkpoint.get(key)
                    )
                )

        if tuple(checkpoint.get("state_feature_order", ())) != CHECKPOINT_FEATURE_ORDER:
            raise ValueError("CQL checkpoint feature order mismatch")
        if checkpoint.get("action_mapping") != ACTION_MAPPING:
            raise ValueError("CQL checkpoint action mapping mismatch")

        policy_state = checkpoint.get("policy_state_dict")
        if not isinstance(policy_state, dict):
            raise ValueError("CQL checkpoint has no policy_state_dict")

        self.policy_net.load_state_dict(policy_state, strict=True)
        self.update_target_network()
        return {
            "source_format": checkpoint["format"],
            "state_size": STATE_SIZE,
            "action_size": ACTION_SIZE,
            "feature_order": list(STATE_FEATURE_ORDER),
            "action_mapping": dict(ACTION_MAPPING),
        }

    def save(self, path):
        """Save a standalone DQN checkpoint; never overwrite the CQL source."""
        checkpoint = {
            "format": "masked_double_dqn_11x4_v1",
            "state_size": self.state_size,
            "action_size": self.action_size,
            "state_feature_order": list(STATE_FEATURE_ORDER),
            "action_mapping": dict(ACTION_MAPPING),
            "policy_state_dict": self.policy_net.state_dict(),
            "target_state_dict": self.target_net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "training_steps": self.training_steps,
            "gamma": self.gamma,
        }
        torch.save(checkpoint, path)

    def load(self, path, load_optimizer=True):
        """Load a compatible DQN checkpoint."""
        checkpoint = torch.load(
            path, map_location=self.device, weights_only=True
        )
        if checkpoint.get("format") != "masked_double_dqn_11x4_v1":
            raise ValueError("Not a compatible masked Double-DQN checkpoint")
        if checkpoint.get("state_size") != STATE_SIZE:
            raise ValueError("DQN state dimension mismatch")
        if checkpoint.get("action_size") != ACTION_SIZE:
            raise ValueError("DQN action dimension mismatch")
        if tuple(checkpoint.get("state_feature_order", ())) != STATE_FEATURE_ORDER:
            raise ValueError("DQN feature order mismatch")
        if checkpoint.get("action_mapping") != ACTION_MAPPING:
            raise ValueError("DQN action mapping mismatch")

        self.policy_net.load_state_dict(
            checkpoint["policy_state_dict"], strict=True
        )
        self.target_net.load_state_dict(
            checkpoint["target_state_dict"], strict=True
        )
        self.target_net.eval()

        if load_optimizer and "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        self.epsilon = float(checkpoint["epsilon"])
        self.training_steps = int(checkpoint["training_steps"])
        return checkpoint
