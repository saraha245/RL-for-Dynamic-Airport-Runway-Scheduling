import numpy as np
import pytest

from agents.q_learning import QLearningAgent
from config import QLearningConfig, EnvironmentConfig
from environments.runway_env import RunwayEnv


@pytest.fixture
def agent():
    return QLearningAgent(seed=42)


def test_discretization_empty_state(agent):
    obs = np.zeros(6)

    assert agent.discretize_state(obs) == (
        0, 0, 0, 0, 0
    )


def test_discretization_nonempty_state(agent):
    obs = np.array([4, 2, 12, 7, 1, 12])

    assert agent.discretize_state(obs) == (
        3, 2, 3, 2, 1
    )


def test_q_table_initialization(agent):
    state = (0, 0, 0, 0, 0)

    assert np.array_equal(
        agent.get_q_values(state),
        np.zeros(3),
    )


def test_epsilon_greedy_probabilities(agent):
    obs = np.zeros(6)

    probabilities = agent.epsilon_greedy(obs)

    assert np.sum(probabilities) == pytest.approx(1.0)
    assert np.all(probabilities >= 0)


def test_full_exploration(agent):
    agent.epsilon = 1.0

    probabilities = agent.epsilon_greedy(
        np.zeros(6)
    )

    assert np.allclose(
        probabilities,
        [1 / 3, 1 / 3, 1 / 3],
    )


def test_greedy_action(agent):
    obs = np.zeros(6)
    state = agent.discretize_state(obs)

    agent.q_table[state] = np.array(
        [1.0, 5.0, 2.0]
    )

    assert agent.select_action(obs) == 1


def test_q_learning_update(agent):
    obs = np.zeros(6)
    next_obs = np.array([1, 0, 0, 0, 0, 0])

    state = agent.discretize_state(obs)
    next_state = agent.discretize_state(next_obs)

    agent.q_table[next_state] = np.array(
        [3.0, 1.0, 2.0]
    )

    agent.update(
        observation=obs,
        action=0,
        reward=2.0,
        next_observation=next_obs,
        terminated=False,
    )

    expected = agent.alpha * (
        2.0 + agent.gamma * 3.0
    )

    assert agent.q_table[state][0] == pytest.approx(
        expected
    )


def test_terminal_update(agent):
    obs = np.zeros(6)
    state = agent.discretize_state(obs)

    agent.update(
        observation=obs,
        action=0,
        reward=2.0,
        next_observation=obs,
        terminated=True,
    )

    assert agent.q_table[state][0] == pytest.approx(
        agent.alpha * 2.0
    )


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
    obs = np.zeros(6)
    state = agent.discretize_state(obs)

    agent.q_table[state] = np.array(
        [1.0, 2.0, 3.0]
    )

    model_path = tmp_path / "q_table.pkl"

    agent.save(model_path)

    loaded_agent = QLearningAgent()
    loaded_agent.load(model_path)

    assert np.array_equal(
        agent.q_table[state],
        loaded_agent.q_table[state],
    )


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

    assert len(agent.q_table) > 0
    assert info["step"] == 20

    env.close()