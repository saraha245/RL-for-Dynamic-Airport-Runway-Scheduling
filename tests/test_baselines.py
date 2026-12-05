import numpy as np
import pytest

from agents.fcfs import FCFSAgent
from agents.landing_priority import LandingPriorityAgent
from environments.runway_env import Action, RunwayEnv
from config import TRAFFIC_CONFIGS


def make_observation(
    landing_count=0,
    takeoff_count=0,
    landing_wait=0,
    takeoff_wait=0,
    urgent_count=0,
    urgent_wait=0,
):
    return np.array(
        [
            landing_count,
            takeoff_count,
            landing_wait,
            takeoff_wait,
            urgent_count,
            urgent_wait,
        ],
        dtype=np.float32,
    )


@pytest.mark.parametrize(
    "agent",
    [FCFSAgent(), LandingPriorityAgent()],
)
def test_empty_queues(agent):
    obs = make_observation()

    assert agent.select_action(obs) == Action.IDLE


@pytest.mark.parametrize(
    "agent",
    [FCFSAgent(), LandingPriorityAgent()],
)
def test_only_landing_queue(agent):
    obs = make_observation(
        landing_count=3,
        landing_wait=5,
    )

    assert agent.select_action(obs) == Action.LAND


@pytest.mark.parametrize(
    "agent",
    [FCFSAgent(), LandingPriorityAgent()],
)
def test_only_takeoff_queue(agent):
    obs = make_observation(
        takeoff_count=3,
        takeoff_wait=5,
    )

    assert agent.select_action(obs) == Action.TAKEOFF


def test_fcfs_oldest_landing():
    agent = FCFSAgent()

    obs = make_observation(
        landing_count=2,
        takeoff_count=3,
        landing_wait=8,
        takeoff_wait=4,
    )

    assert agent.select_action(obs) == Action.LAND


def test_fcfs_oldest_takeoff():
    agent = FCFSAgent()

    obs = make_observation(
        landing_count=2,
        takeoff_count=3,
        landing_wait=4,
        takeoff_wait=8,
    )

    assert agent.select_action(obs) == Action.TAKEOFF


def test_fcfs_tie_breaking():
    agent = FCFSAgent()

    obs = make_observation(
        landing_count=2,
        takeoff_count=2,
        landing_wait=5,
        takeoff_wait=5,
    )

    assert agent.select_action(obs) == Action.LAND


def test_landing_priority():
    agent = LandingPriorityAgent()

    obs = make_observation(
        landing_count=1,
        takeoff_count=5,
        landing_wait=1,
        takeoff_wait=20,
    )

    assert agent.select_action(obs) == Action.LAND


@pytest.mark.parametrize(
    "agent",
    [FCFSAgent(), LandingPriorityAgent()],
)
@pytest.mark.parametrize(
    "traffic",
    ["low", "medium", "heavy"],
)
def test_baseline_full_episode(agent, traffic):
    env = RunwayEnv(
        config=TRAFFIC_CONFIGS[traffic]
    )

    obs, info = env.reset(seed=42)

    for _ in range(env.config.episode_length):
        action = agent.select_action(obs)

        # The agent should never idle unnecessarily.
        if obs[0] + obs[1] > 0:
            assert action != Action.IDLE

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        if terminated or truncated:
            break

    assert info["invalid_actions"] == 0

    assert info["completed_operations"] <= (
        env.config.episode_length
    )

    assert info["completed_operations"] + (
        info["remaining_aircraft"]
    ) == (
        info["total_arrivals"]
        + info["total_departures"]
    )

    assert info["step"] == env.config.episode_length

    env.close()