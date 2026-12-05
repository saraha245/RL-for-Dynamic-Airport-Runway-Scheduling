import pickle
from pathlib import Path

import numpy as np

from config import QLearningConfig


class QLearningAgent:
    """
    Tabular Q-learning agent for runway scheduling.

    Continuous-valued observation arrays are mapped
    to discrete states before accessing the Q-table.
    """

    name = "Q-Learning"

    def __init__(self, config=None, seed=42):
        self.config = (
            config if config is not None
            else QLearningConfig()
        )

        self.alpha = self.config.alpha
        self.gamma = self.config.gamma
        self.epsilon = self.config.epsilon_start

        self.n_actions = 3

        self.q_table = {}

        self.rng = np.random.default_rng(seed)

    @staticmethod
    def discretize_state(observation):
        """
        Convert the observation into a hashable
        tuple of discrete feature indices.
        """

        queue_bins = [1, 2, 4, 8]
        wait_bins = [1, 5, 10, 20]
        urgent_bins = [1, 2, 4]

        landing_count = int(
            np.digitize(observation[0], queue_bins)
        )

        takeoff_count = int(
            np.digitize(observation[1], queue_bins)
        )

        landing_wait = int(
            np.digitize(observation[2], wait_bins)
        )

        takeoff_wait = int(
            np.digitize(observation[3], wait_bins)
        )

        urgent_count = int(
            np.digitize(observation[4], urgent_bins)
        )

        return (
            landing_count,
            takeoff_count,
            landing_wait,
            takeoff_wait,
            urgent_count,
        )

    def get_q_values(self, state):
        """Initialize unseen states with zero Q-values."""

        if state not in self.q_table:
            self.q_table[state] = np.zeros(
                self.n_actions,
                dtype=np.float64,
            )

        return self.q_table[state]

    def epsilon_greedy(self, observation):
        """Return epsilon-greedy action probabilities."""

        state = self.discretize_state(observation)
        q_values = self.get_q_values(state)

        probabilities = np.full(
            self.n_actions,
            self.epsilon / self.n_actions,
        )

        # Distribute exploitation probability among
        # all equally optimal actions.
        best_actions = np.flatnonzero(
            q_values == np.max(q_values)
        )

        probabilities[best_actions] += (
            (1.0 - self.epsilon) / len(best_actions)
        )

        return probabilities

    def select_action(self, observation, training=False):
        """Select an exploratory or greedy action."""

        if training:
            probabilities = self.epsilon_greedy(
                observation
            )

            return int(
                self.rng.choice(
                    self.n_actions,
                    p=probabilities,
                )
            )

        state = self.discretize_state(observation)

        q_values = self.q_table.get(
            state,
            np.zeros(self.n_actions),
        )

        return int(np.argmax(q_values))

    def update(
        self,
        observation,
        action,
        reward,
        next_observation,
        terminated,
    ):
        """Perform one Q-learning update."""

        state = self.discretize_state(observation)

        q_values = self.get_q_values(state)

        if terminated:
            target = reward
        else:
            next_state = self.discretize_state(
                next_observation
            )

            next_q_values = self.get_q_values(
                next_state
            )

            target = (
                reward
                + self.gamma * np.max(next_q_values)
            )

        td_error = target - q_values[action]

        q_values[action] += self.alpha * td_error

        return float(td_error)

    def decay_epsilon(self):
        """Reduce exploration after each episode."""

        self.epsilon = max(
            self.config.epsilon_min,
            self.epsilon * self.config.epsilon_decay,
        )

    def save(self, filepath):
        """Save the learned Q-table."""

        filepath = Path(filepath)
        filepath.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with filepath.open("wb") as file:
            pickle.dump(self.q_table, file)

    def load(self, filepath):
        """Load a previously trained Q-table."""

        with Path(filepath).open("rb") as file:
            self.q_table = pickle.load(file)