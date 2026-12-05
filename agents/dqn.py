from collections import deque
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import DQNConfig


class QNetwork(nn.Module):
    """
    Neural network approximating Q(s, a).
    """

    def __init__(
        self,
        observation_size=6,
        n_actions=3,
        hidden_sizes=(64, 64),
    ):
        super().__init__()

        layers = []
        input_size = observation_size

        for hidden_size in hidden_sizes:
            layers.append(
                nn.Linear(input_size, hidden_size)
            )
            layers.append(nn.ReLU())

            input_size = hidden_size

        layers.append(
            nn.Linear(input_size, n_actions)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, observation):
        return self.network(observation)


class ReplayBuffer:
    """
    Stores previous environment transitions.
    """

    def __init__(self, capacity, seed=42):
        self.buffer = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def add(
        self,
        observation,
        action,
        reward,
        next_observation,
        terminated,
    ):
        self.buffer.append((
            np.array(
                observation,
                dtype=np.float32,
                copy=True,
            ),
            int(action),
            float(reward),
            np.array(
                next_observation,
                dtype=np.float32,
                copy=True,
            ),
            bool(terminated),
        ))

    def sample(self, batch_size):
        batch = self.rng.sample(
            self.buffer,
            batch_size,
        )

        observations, actions, rewards, next_obs, terminals = (
            zip(*batch)
        )

        return (
            np.stack(observations),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.stack(next_obs),
            np.array(terminals, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """
    Deep Q-Network agent for runway scheduling.
    """

    name = "DQN"

    def __init__(self, config=None, seed=42):
        self.config = (
            config if config is not None
            else DQNConfig()
        )

        self.n_actions = 3
        self.observation_size = 6

        self.gamma = self.config.gamma
        self.epsilon = self.config.epsilon_start

        self.total_steps = 0
        self.optimization_steps = 0

        self.rng = np.random.default_rng(seed)

        torch.manual_seed(seed)

        # Small networks are efficient on CPU.
        self.device = torch.device("cpu")
        torch.set_num_threads(1)

        self.online_network = QNetwork(
            observation_size=self.observation_size,
            n_actions=self.n_actions,
            hidden_sizes=self.config.hidden_sizes,
        ).to(self.device)

        self.target_network = QNetwork(
            observation_size=self.observation_size,
            n_actions=self.n_actions,
            hidden_sizes=self.config.hidden_sizes,
        ).to(self.device)

        self.sync_target_network()

        self.target_network.eval()

        for parameter in self.target_network.parameters():
            parameter.requires_grad = False

        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(),
            lr=self.config.learning_rate,
        )

        self.replay_buffer = ReplayBuffer(
            capacity=self.config.replay_capacity,
            seed=seed,
        )

    @staticmethod
    def normalize_observation(observation):
        """
        Compress large observation values while
        preserving distinctions between small values.
        """

        observation = np.asarray(
            observation,
            dtype=np.float32,
        )

        return (
            np.log1p(observation)
            / np.log1p(200.0)
        ).astype(np.float32)

    def select_action(
        self,
        observation,
        training=False,
    ):
        """Select an exploratory or greedy action."""

        if training:
            if self.rng.random() < self.epsilon:
                return int(
                    self.rng.integers(self.n_actions)
                )

        normalized = self.normalize_observation(
            observation
        )

        observation_tensor = torch.as_tensor(
            normalized,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.online_network(
                observation_tensor
            )

        return int(
            q_values.argmax(dim=1).item()
        )

    def sync_target_network(self):
        """Copy online parameters to target network."""

        self.target_network.load_state_dict(
            self.online_network.state_dict()
        )

    def compute_target_values(
        self,
        rewards,
        next_observations,
        terminals,
    ):
        """Calculate Bellman targets."""

        with torch.no_grad():
            next_q_values = self.target_network(
                next_observations
            )

            max_next_q = next_q_values.max(
                dim=1
            ).values

            targets = (
                rewards
                + self.gamma
                * (1.0 - terminals)
                * max_next_q
            )

        return targets

    def optimize(self):
        """Perform one mini-batch gradient update."""

        (
            observations,
            actions,
            rewards,
            next_observations,
            terminals,
        ) = self.replay_buffer.sample(
            self.config.batch_size
        )

        observations = torch.as_tensor(
            observations,
            dtype=torch.float32,
            device=self.device,
        )

        actions = torch.as_tensor(
            actions,
            dtype=torch.long,
            device=self.device,
        )

        rewards = torch.as_tensor(
            rewards,
            dtype=torch.float32,
            device=self.device,
        )

        next_observations = torch.as_tensor(
            next_observations,
            dtype=torch.float32,
            device=self.device,
        )

        terminals = torch.as_tensor(
            terminals,
            dtype=torch.float32,
            device=self.device,
        )

        # Q-values for actions actually taken.
        predicted_q = self.online_network(
            observations
        ).gather(
            1,
            actions.unsqueeze(1),
        ).squeeze(1)

        targets = self.compute_target_values(
            rewards,
            next_observations,
            terminals,
        )

        loss = F.smooth_l1_loss(
            predicted_q,
            targets,
        )

        self.optimizer.zero_grad()

        loss.backward()

        nn.utils.clip_grad_norm_(
            self.online_network.parameters(),
            self.config.max_grad_norm,
        )

        self.optimizer.step()

        self.optimization_steps += 1

        return float(loss.item())

    def update(
        self,
        observation,
        action,
        reward,
        next_observation,
        terminated,
    ):
        """
        Store a transition and train when appropriate.
        """

        self.replay_buffer.add(
            self.normalize_observation(observation),
            action,
            reward,
            self.normalize_observation(
                next_observation
            ),
            terminated,
        )

        self.total_steps += 1

        loss = None

        minimum_samples = max(
            self.config.learning_starts,
            self.config.batch_size,
        )

        if (
            len(self.replay_buffer) >= minimum_samples
            and self.total_steps
            % self.config.train_frequency == 0
        ):
            loss = self.optimize()

        if (
            self.total_steps
            % self.config.target_update_frequency == 0
        ):
            self.sync_target_network()

        return loss

    def decay_epsilon(self):
        """Reduce exploration after each episode."""

        self.epsilon = max(
            self.config.epsilon_min,
            self.epsilon * self.config.epsilon_decay,
        )

    def save(self, filepath):
        """Save trained network parameters."""

        filepath = Path(filepath)

        filepath.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        torch.save(
            self.online_network.state_dict(),
            filepath,
        )

    def load(self, filepath):
        """Load trained network parameters."""

        state_dict = torch.load(
            filepath,
            map_location=self.device,
            weights_only=True,
        )

        self.online_network.load_state_dict(
            state_dict
        )

        self.sync_target_network()

        self.online_network.eval()