from dataclasses import dataclass


@dataclass(frozen=True)
class EnvironmentConfig:
    # Simulation parameters
    episode_length: int = 200
    timestep_minutes: int = 1

    # Traffic generation probabilities
    landing_probability: float = 0.4
    takeoff_probability: float = 0.4

    # Arrival urgency threshold
    urgency_threshold: int = 10

    # Reward function weights
    completion_reward: float = 2.0
    queue_penalty: float = 0.1
    urgency_penalty: float = 0.5
    invalid_action_penalty: float = 1.0


# Experimental traffic configurations
TRAFFIC_CONFIGS = {
    "low": EnvironmentConfig(
        landing_probability=0.2,
        takeoff_probability=0.2,
    ),
    "medium": EnvironmentConfig(
        landing_probability=0.4,
        takeoff_probability=0.4,
    ),
    "heavy": EnvironmentConfig(
        landing_probability=0.6,
        takeoff_probability=0.6,
    ),
}

DEFAULT_SEED = 42
