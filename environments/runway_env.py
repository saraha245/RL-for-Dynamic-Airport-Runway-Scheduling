
from collections import deque
from dataclasses import dataclass
from enum import IntEnum

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config import EnvironmentConfig


class Action(IntEnum):
    LAND = 0
    TAKEOFF = 1
    IDLE = 2


@dataclass
class Aircraft:
    aircraft_id: int
    waiting_time: int = 0


class RunwayEnv(gym.Env):
    """
    Single-runway airport scheduling environment.

    The agent selects whether to land an aircraft,
    authorize a takeoff, or leave the runway idle.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, config=None, render_mode=None):
        super().__init__()

        self.config = (
            config if config is not None
            else EnvironmentConfig()
        )
        self.render_mode = render_mode

        # LAND, TAKEOFF, IDLE
        self.action_space = spaces.Discrete(3)

        # Each feature is bounded by the episode length.
        self.observation_space = spaces.Box(
            low=0,
            high=self.config.episode_length,
            shape=(6,),
            dtype=np.float32,
        )

        self._initialize_episode()

    def _initialize_episode(self):
        """Initialize queues and episode statistics."""

        self.landing_queue = deque()
        self.takeoff_queue = deque()

        self.current_step = 0
        self.next_aircraft_id = 0

        self.total_arrivals = 0
        self.total_departures = 0

        self.completed_landings = 0
        self.completed_takeoffs = 0

        self.landing_wait_times = []
        self.takeoff_wait_times = []
        self.urgent_wait_times = []

        self.invalid_actions = 0
        self.idle_steps = 0

        self.total_reward = 0.0
        self.total_queue_delay = 0
        self.total_urgent_delay = 0

    def _generate_traffic(self):
        """Generate aircraft using independent Bernoulli trials."""

        if self.np_random.random() < self.config.landing_probability:
            aircraft = Aircraft(self.next_aircraft_id)
            self.landing_queue.append(aircraft)

            self.next_aircraft_id += 1
            self.total_arrivals += 1

        if self.np_random.random() < self.config.takeoff_probability:
            aircraft = Aircraft(self.next_aircraft_id)
            self.takeoff_queue.append(aircraft)

            self.next_aircraft_id += 1
            self.total_departures += 1

    def _get_urgent_aircraft(self):
        """Return arriving aircraft above the urgency threshold."""

        return [
            aircraft
            for aircraft in self.landing_queue
            if aircraft.waiting_time >= self.config.urgency_threshold
        ]

    def _get_obs(self):
        """Construct the six-feature observation vector."""

        urgent_aircraft = self._get_urgent_aircraft()

        longest_landing_wait = max(
            (a.waiting_time for a in self.landing_queue),
            default=0,
        )

        longest_takeoff_wait = max(
            (a.waiting_time for a in self.takeoff_queue),
            default=0,
        )

        longest_urgent_wait = max(
            (a.waiting_time for a in urgent_aircraft),
            default=0,
        )

        return np.array(
            [
                len(self.landing_queue),
                len(self.takeoff_queue),
                longest_landing_wait,
                longest_takeoff_wait,
                len(urgent_aircraft),
                longest_urgent_wait,
            ],
            dtype=np.float32,
        )

    def _get_info(self):
        """Return airport-specific performance statistics."""

        all_wait_times = (
            self.landing_wait_times
            + self.takeoff_wait_times
        )

        completed_operations = (
            self.completed_landings
            + self.completed_takeoffs
        )

        return {
            "step": self.current_step,

            "landing_queue_size": len(self.landing_queue),
            "takeoff_queue_size": len(self.takeoff_queue),

            "total_arrivals": self.total_arrivals,
            "total_departures": self.total_departures,

            "completed_landings": self.completed_landings,
            "completed_takeoffs": self.completed_takeoffs,
            "completed_operations": completed_operations,

            "average_wait": (
                float(np.mean(all_wait_times))
                if all_wait_times else 0.0
            ),

            "average_landing_wait": (
                float(np.mean(self.landing_wait_times))
                if self.landing_wait_times else 0.0
            ),

            "average_takeoff_wait": (
                float(np.mean(self.takeoff_wait_times))
                if self.takeoff_wait_times else 0.0
            ),

            "max_wait": max(all_wait_times, default=0),

            "average_urgent_wait": (
                float(np.mean(self.urgent_wait_times))
                if self.urgent_wait_times else 0.0
            ),

            "urgent_landings": len(self.urgent_wait_times),
            "urgent_waiting": len(self._get_urgent_aircraft()),

            "total_queue_delay": self.total_queue_delay,
            "total_urgent_delay": self.total_urgent_delay,

            "throughput": (
                completed_operations / self.current_step
                if self.current_step > 0 else 0.0
            ),

            "invalid_actions": self.invalid_actions,
            "idle_steps": self.idle_steps,
            "total_reward": self.total_reward,

            "remaining_aircraft": (
                len(self.landing_queue)
                + len(self.takeoff_queue)
            ),
        }

    def reset(self, *, seed=None, options=None):
        """Start a new simulation episode."""

        super().reset(seed=seed)

        self._initialize_episode()

        return self._get_obs(), self._get_info()

    def step(self, action):
        """Execute one runway scheduling decision."""

        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action ID: {action}")

        if self.current_step >= self.config.episode_length:
            raise RuntimeError(
                "Episode has ended. Call reset() first."
            )

        completed = 0
        invalid = 0

        # Process the selected runway operation.
        if action == Action.LAND:
            if self.landing_queue:
                aircraft = self.landing_queue.popleft()

                self.completed_landings += 1
                self.landing_wait_times.append(
                    aircraft.waiting_time
                )

                # Urgency applies only to arriving aircraft because airborne waiting represents greater operational concern.
                if (
                    aircraft.waiting_time
                    >= self.config.urgency_threshold
                ):
                    self.urgent_wait_times.append(
                        aircraft.waiting_time
                    )

                completed = 1
            else:
                invalid = 1

        elif action == Action.TAKEOFF:
            if self.takeoff_queue:
                aircraft = self.takeoff_queue.popleft()

                self.completed_takeoffs += 1
                self.takeoff_wait_times.append(
                    aircraft.waiting_time
                )

                completed = 1
            else:
                invalid = 1

        # Count all timesteps without a completed operation.
        if completed == 0:
            self.idle_steps += 1

        self.invalid_actions += invalid

        # Aircraft remaining in the queues accumulate delay.
        for aircraft in self.landing_queue:
            aircraft.waiting_time += 1

        for aircraft in self.takeoff_queue:
            aircraft.waiting_time += 1

        queue_size = (
            len(self.landing_queue)
            + len(self.takeoff_queue)
        )

        urgent_count = len(self._get_urgent_aircraft())

        self.total_queue_delay += queue_size
        self.total_urgent_delay += urgent_count

        # Calculate immediate reward.
        reward = (
            self.config.completion_reward * completed
            - self.config.queue_penalty * queue_size
            - self.config.urgency_penalty * urgent_count
            - self.config.invalid_action_penalty * invalid
        )

        self.total_reward += reward

        self.current_step += 1

        # New traffic becomes available for the next decision.
        self._generate_traffic()

        # The simulation has no natural terminal state.
        terminated = False

        # End the episode at the configured time limit.
        truncated = (
            self.current_step >= self.config.episode_length
        )

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self.render()

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info,
        )

    def render(self):
        """Display the current simulation state."""

        print(
            f"Step: {self.current_step:3d} | "
            f"Landing queue: {len(self.landing_queue):3d} | "
            f"Takeoff queue: {len(self.takeoff_queue):3d} | "
            f"Urgent arrivals: {len(self._get_urgent_aircraft()):3d} | "
            f"Completed: "
            f"{self.completed_landings + self.completed_takeoffs:3d} | "
            f"Reward: {self.total_reward:.2f}"
        )
