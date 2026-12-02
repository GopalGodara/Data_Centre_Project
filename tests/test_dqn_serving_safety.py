import numpy as np
import pytest
import torch

from ml_models.DQN import dqn_agent


class FixedQNetwork(torch.nn.Module):
    """Return controlled Q-values for deterministic policy tests."""

    def forward(self, state):
        return torch.tensor(
            [[100.0, 3.0, 200.0, 4.0]],
            dtype=torch.float32,
            device=state.device,
        )


@pytest.fixture
def agent():
    policy = dqn_agent.DQNAgent(device="cpu")
    policy.policy_net = FixedQNetwork()
    policy.epsilon = 1.0
    return policy


def test_serving_inference_does_not_use_epsilon_exploration(
    agent, monkeypatch
):
    def exploration_must_not_run():
        pytest.fail("Serving inference attempted epsilon exploration")

    monkeypatch.setattr(
        dqn_agent.random,
        "random",
        exploration_must_not_run,
    )

    state = np.zeros(11, dtype=np.float32)
    mask = np.array([0, 1, 0, 0], dtype=np.int64)

    action = agent.choose_action(state, mask, training=False)

    assert action == 1


def test_serving_inference_selects_only_highest_q_legal_action(agent):
    state = np.zeros(11, dtype=np.float32)

    # Actions 0 and 2 have higher Q-values but are illegal.
    mask = np.array([0, 1, 0, 1], dtype=np.int64)

    action = agent.choose_action(state, mask, training=False)

    assert action == 3
    assert mask[action] == 1


def test_serving_inference_rejects_empty_action_mask(agent):
    state = np.zeros(11, dtype=np.float32)
    mask = np.zeros(4, dtype=np.int64)

    with pytest.raises(ValueError, match="No legal action"):
        agent.choose_action(state, mask, training=False)
