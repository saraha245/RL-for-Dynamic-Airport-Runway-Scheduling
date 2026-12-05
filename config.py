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


@dataclass(frozen=True)
class QLearningConfig:
    episodes: int = 2000

    # Learning parameters
    alpha: float = 0.1
    gamma: float = 0.90

    # Exploration parameters
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995


Q_LEARNING_CONFIG = QLearningConfig()


@dataclass(frozen=True)
class DQNConfig:
    episodes: int = 500

    # Neural network architecture
    hidden_sizes: tuple = (64, 64)

    # Learning parameters
    learning_rate: float = 0.001
    gamma: float = 0.95

    # Exploration parameters
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.99

    # Experience replay
    replay_capacity: int = 50000
    batch_size: int = 64
    learning_starts: int = 1000

    # Network update frequencies
    train_frequency: int = 4
    target_update_frequency: int = 500

    # Gradient clipping
    max_grad_norm: float = 10.0


DQN_CONFIG = DQNConfig()


@dataclass(frozen=True)
class TuningConfig:
    traffic_scenarios: tuple = (
        "medium",
        "heavy",
    )

    training_seeds: tuple = (
        40000,
        43000,
    )

    validation_episodes: int = 30

    validation_seed_start: int = 70000
    validation_seed_stride: int = 1000

    q_learning_episodes: int = 2000
    dqn_episodes: int = 500


TUNING_CONFIG = TuningConfig()


@dataclass(frozen=True)
class ExperimentConfig:
    training_seeds: tuple = (
        42,
        20000,
        23000,
    )

    evaluation_episodes: int = 50

    evaluation_seed_start: int = 100000
    evaluation_seed_stride: int = 1000

    q_learning_episodes: int = 2000
    dqn_episodes: int = 500

    traffic_scenarios: tuple = (
        "low",
        "medium",
        "heavy",
    )


EXPERIMENT_CONFIG = ExperimentConfig()