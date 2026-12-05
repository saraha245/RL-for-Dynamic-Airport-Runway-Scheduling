import numpy as np
import pytest
import torch

from agents.dqn import (
    DQNAgent,
    QNetwork,
    ReplayBuffer,
)

from config import (
    DQNConfig,
    EnvironmentConfig,
)

from environments.runway_env import RunwayEnv


@pytest.fixture
def agent():
    config = DQNConfig(
        batch_size=4,
        learning_starts=4,
        replay_capacity=100,
        train_frequency=1,
        target_update_frequency=10,
    )

    return DQNAgent(
        config=config,
        seed=42,
    )


def test_network_output_shape():
    network = QNetwork()

    observations = torch.zeros(8, 6)

    output = network(observations)

    assert output.shape == (8, 3)


def test_normalization(agent):
    obs = np.array(
        [0, 1, 5, 10, 50, 200],
        dtype=np.float32,
    )

    normalized = agent.normalize_observation(
        obs
    )

    assert normalized.shape == (6,)
    assert normalized[0] == pytest.approx(0.0)
    assert normalized[-1] == pytest.approx(1.0)

    assert np.all(normalized >= 0)
    assert np.all(normalized <= 1)


def test_replay_buffer_capacity():
    buffer = ReplayBuffer(
        capacity=3,
        seed=42,
    )

    obs = np.zeros(6)

    for _ in range(5):
        buffer.add(
            obs, 0, 1.0, obs, False
        )

    assert len(buffer) == 3


def test_replay_buffer_sample():
    buffer = ReplayBuffer(
        capacity=10,
        seed=42,
    )

    obs = np.zeros(6)

    for _ in range(5):
        buffer.add(
            obs, 0, 1.0, obs, False
        )

    states, actions, rewards, next_states, terminals = (
        buffer.sample(4)
    )

    assert states.shape == (4, 6)
    assert actions.shape == (4,)
    assert rewards.shape == (4,)
    assert next_states.shape == (4, 6)
    assert terminals.shape == (4,)


def test_target_network_initialization(agent):

    for online, target in zip(
        agent.online_network.parameters(),
        agent.target_network.parameters(),
    ):
        assert torch.equal(online, target)
        assert not target.requires_grad


def test_valid_action_range(agent):

    obs = np.zeros(6)

    for _ in range(100):

        action = agent.select_action(
            obs,
            training=True,
        )

        assert action in [0, 1, 2]


def test_greedy_action(agent):

    with torch.no_grad():

        for parameter in (
            agent.online_network.parameters()
        ):
            parameter.zero_()

        agent.online_network.network[-1].bias.copy_(
            torch.tensor([1.0, 3.0, 2.0])
        )

    action = agent.select_action(
        np.zeros(6),
        training=False,
    )

    assert action == 1


def test_bellman_targets(agent):

    with torch.no_grad():

        for parameter in (
            agent.target_network.parameters()
        ):
            parameter.zero_()

        agent.target_network.network[-1].bias.copy_(
            torch.tensor([1.0, 3.0, 2.0])
        )

    rewards = torch.tensor([2.0, 2.0])

    next_observations = torch.zeros(2, 6)

    terminals = torch.tensor([0.0, 1.0])

    targets = agent.compute_target_values(
        rewards,
        next_observations,
        terminals,
    )

    expected = torch.tensor([
        2.0 + agent.gamma * 3.0,
        2.0,
    ])

    assert torch.allclose(
        targets,
        expected,
    )

    assert not targets.requires_grad


def test_replay_warmup(agent):

    obs = np.zeros(6)

    result = agent.update(
        obs, 0, 1.0, obs, False
    )

    assert result is None
    assert len(agent.replay_buffer) == 1
    assert agent.optimization_steps == 0


def test_network_optimization(agent):

    obs = np.zeros(6)

    original_parameters = [
        parameter.detach().clone()
        for parameter in (
            agent.online_network.parameters()
        )
    ]

    for _ in range(4):

        loss = agent.update(
            obs, 0, 1.0, obs, False
        )

    assert loss is not None
    assert np.isfinite(loss)

    assert agent.optimization_steps == 1

    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            original_parameters,
            agent.online_network.parameters(),
        )
    )


def test_target_synchronization(agent):

    with torch.no_grad():

        for parameter in (
            agent.online_network.parameters()
        ):
            parameter.add_(1.0)

    agent.sync_target_network()

    for online, target in zip(
        agent.online_network.parameters(),
        agent.target_network.parameters(),
    ):
        assert torch.equal(online, target)


def test_epsilon_decay(agent):

    initial_epsilon = agent.epsilon

    agent.decay_epsilon()

    assert agent.epsilon < initial_epsilon


def test_minimum_epsilon(agent):

    for _ in range(5000):
        agent.decay_epsilon()

    assert agent.epsilon == pytest.approx(
        agent.config.epsilon_min
    )


def test_model_save_load(agent, tmp_path):

    model_path = tmp_path / "dqn_model.pth"

    agent.save(model_path)

    loaded_agent = DQNAgent(
        config=agent.config,
        seed=123,
    )

    loaded_agent.load(model_path)

    for original, loaded in zip(
        agent.online_network.parameters(),
        loaded_agent.online_network.parameters(),
    ):
        assert torch.equal(original, loaded)


def test_training_episode(agent):

    env = RunwayEnv(
        config=EnvironmentConfig(
            episode_length=20
        )
    )

    obs, info = env.reset(seed=42)

    while True:

        action = agent.select_action(
            obs,
            training=True,
        )

        next_obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        agent.update(
            obs,
            action,
            reward,
            next_obs,
            terminated,
        )

        obs = next_obs

        if terminated or truncated:
            break

    assert agent.total_steps == 20
    assert len(agent.replay_buffer) == 20
    assert agent.optimization_steps > 0
    assert info["step"] == 20

    env.close()