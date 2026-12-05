import numpy as np
import pytest

from gymnasium.utils.env_checker import check_env

from config import EnvironmentConfig
from environments.runway_env import (
    Action,
    Aircraft,
    RunwayEnv,
)


@pytest.fixture
def env():
    """Environment with traffic generation disabled."""

    config = EnvironmentConfig(
        landing_probability=0.0,
        takeoff_probability=0.0,
    )

    environment = RunwayEnv(config)
    environment.reset(seed=42)

    return environment


def test_gymnasium_compatibility():
    """Verify compliance with the Gymnasium API."""

    check_env(RunwayEnv(), skip_render_check=True)


def test_reset(env):
    """Verify that reset clears queues and statistics."""

    env.landing_queue.append(Aircraft(0, 5))
    env.step(Action.LAND)

    obs, info = env.reset(seed=42)

    assert np.array_equal(obs, np.zeros(6))
    assert info["completed_operations"] == 0
    assert info["total_reward"] == 0
    assert env.current_step == 0
    assert env.observation_space.contains(obs)


def test_landing(env):
    """Verify successful landing operations."""

    env.landing_queue.append(Aircraft(0, 5))

    obs, reward, terminated, truncated, info = (
        env.step(Action.LAND)
    )

    assert len(env.landing_queue) == 0
    assert info["completed_landings"] == 1
    assert info["average_landing_wait"] == 5
    assert reward == pytest.approx(2.0)


def test_takeoff(env):
    """Verify successful takeoff operations."""

    env.takeoff_queue.append(Aircraft(0, 3))

    _, reward, _, _, info = env.step(Action.TAKEOFF)

    assert len(env.takeoff_queue) == 0
    assert info["completed_takeoffs"] == 1
    assert info["average_takeoff_wait"] == 3
    assert reward == pytest.approx(2.0)


def test_fifo_order(env):
    """Verify that aircraft are processed in FIFO order."""

    env.landing_queue.append(Aircraft(0, 8))
    env.landing_queue.append(Aircraft(1, 3))

    env.step(Action.LAND)

    assert env.landing_wait_times == [8]
    assert env.landing_queue[0].aircraft_id == 1
    assert env.landing_queue[0].waiting_time == 4


def test_invalid_landing(env):
    """Landing with an empty queue should be penalized."""

    _, reward, _, _, info = env.step(Action.LAND)

    assert reward == pytest.approx(-1.0)
    assert info["invalid_actions"] == 1
    assert info["completed_operations"] == 0


def test_invalid_takeoff(env):
    """Takeoff with an empty queue should be penalized."""

    _, reward, _, _, info = env.step(Action.TAKEOFF)

    assert reward == pytest.approx(-1.0)
    assert info["invalid_actions"] == 1


def test_idle_empty_runway(env):
    """Idling with no waiting aircraft is valid."""

    _, reward, _, _, info = env.step(Action.IDLE)

    assert reward == pytest.approx(0.0)
    assert info["invalid_actions"] == 0
    assert info["idle_steps"] == 1


def test_waiting_time_increment(env):
    """Waiting aircraft accumulate delay each timestep."""

    env.landing_queue.append(Aircraft(0, 2))
    env.takeoff_queue.append(Aircraft(1, 4))

    _, reward, _, _, info = env.step(Action.IDLE)

    assert env.landing_queue[0].waiting_time == 3
    assert env.takeoff_queue[0].waiting_time == 5
    assert info["total_queue_delay"] == 2
    assert reward == pytest.approx(-0.2)


def test_urgency_penalty(env):
    """Delayed arrivals receive an additional penalty."""

    env.landing_queue.append(Aircraft(0, 9))

    obs, reward, _, _, info = env.step(Action.IDLE)

    assert obs[4] == 1
    assert obs[5] == 10
    assert info["total_urgent_delay"] == 1
    assert reward == pytest.approx(-0.6)


def test_urgent_landing(env):
    """Verify statistics for completed urgent arrivals."""

    env.landing_queue.append(Aircraft(0, 12))

    _, reward, _, _, info = env.step(Action.LAND)

    assert info["urgent_landings"] == 1
    assert info["average_urgent_wait"] == 12
    assert info["urgent_waiting"] == 0
    assert reward == pytest.approx(2.0)


def test_traffic_generation():
    """Verify deterministic traffic at probability 1."""

    config = EnvironmentConfig(
        landing_probability=1.0,
        takeoff_probability=1.0,
    )

    env = RunwayEnv(config)
    env.reset(seed=42)

    obs, _, _, _, info = env.step(Action.IDLE)

    assert obs[0] == 1
    assert obs[1] == 1
    assert info["total_arrivals"] == 1
    assert info["total_departures"] == 1


def test_single_runway_capacity(env):
    """Only one aircraft can be processed per timestep."""

    env.landing_queue.append(Aircraft(0))
    env.takeoff_queue.append(Aircraft(1))

    _, _, _, _, info = env.step(Action.LAND)

    assert info["completed_operations"] == 1
    assert len(env.takeoff_queue) == 1


def test_episode_truncation():
    """Verify that episodes end at the configured limit."""

    config = EnvironmentConfig(episode_length=5)

    env = RunwayEnv(config)
    env.reset(seed=42)

    for step in range(5):
        _, _, terminated, truncated, _ = (
            env.step(Action.IDLE)
        )

        assert terminated is False
        assert truncated == (step == 4)


def test_reproducibility():
    """Identical seeds and actions produce identical results."""

    env1 = RunwayEnv()
    env2 = RunwayEnv()

    env1.reset(seed=42)
    env2.reset(seed=42)

    for _ in range(50):
        obs1, reward1, _, _, info1 = env1.step(Action.IDLE)
        obs2, reward2, _, _, info2 = env2.step(Action.IDLE)

        assert np.array_equal(obs1, obs2)
        assert reward1 == reward2
        assert info1 == info2


def test_aircraft_conservation():
    """Every generated aircraft is completed or still queued."""

    env = RunwayEnv()
    env.reset(seed=42)
    env.action_space.seed(42)

    for _ in range(env.config.episode_length):
        action = env.action_space.sample()
        _, _, _, _, info = env.step(action)

        generated = (
            info["total_arrivals"]
            + info["total_departures"]
        )

        accounted_for = (
            info["completed_operations"]
            + info["remaining_aircraft"]
        )

        assert generated == accounted_for


def test_observation_bounds():
    """Observations must remain within the declared space."""

    config = EnvironmentConfig(
        landing_probability=1.0,
        takeoff_probability=1.0,
    )

    env = RunwayEnv(config)
    env.reset(seed=42)

    for _ in range(config.episode_length):
        obs, _, _, _, _ = env.step(Action.IDLE)

        assert env.observation_space.contains(obs)


def test_invalid_action_id(env):
    """Reject actions outside the declared action space."""

    with pytest.raises(ValueError):
        env.step(5)