import argparse
from pathlib import Path

import pandas as pd
import numpy as np

from agents.q_learning import QLearningAgent
from agents.dqn import DQNAgent

from config import (
    TRAFFIC_CONFIGS,
    QLearningConfig,
    DQNConfig,
)

from environments.runway_env import RunwayEnv

from dataclasses import replace


def train_agent(
    agent_type="q_learning",
    traffic="medium",
    episodes=None,
    seed=42,
    agent_config=None,
    model_dir="models",
    history_dir="results/training",
    verbose=True,
):
    env = RunwayEnv(
        config=TRAFFIC_CONFIGS[traffic]
    )

    if agent_type == "q_learning":

        if agent_config is None:
            agent_config = QLearningConfig()

        if episodes is None:
            episodes = agent_config.episodes

        agent_config = replace(
            agent_config,
            episodes=episodes,
        )

        agent = QLearningAgent(
            config=agent_config,
            seed=seed,
        )

        extension = "pkl"

    elif agent_type == "dqn":

        if agent_config is None:
            agent_config = DQNConfig()

        if episodes is None:
            episodes = agent_config.episodes

        agent_config = replace(
            agent_config,
            episodes=episodes,
        )

        agent = DQNAgent(
            config=agent_config,
            seed=seed,
        )

        extension = "pth"

    else:
        raise ValueError(
            f"Unknown agent: {agent_type}"
        )

    if episodes <= 0:
        raise ValueError(
            "Number of episodes must be positive."
        )

    history = []

    for episode in range(episodes):

        obs, info = env.reset(
            seed=seed + episode
        )

        epsilon_used = agent.epsilon

        episode_losses = []

        while True:

            action = agent.select_action(
                obs,
                training=True,
            )

            next_obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            update_result = agent.update(
                observation=obs,
                action=action,
                reward=reward,
                next_observation=next_obs,
                terminated=terminated,
            )

            if (
                agent_type == "dqn"
                and update_result is not None
            ):
                episode_losses.append(
                    update_result
                )

            obs = next_obs

            if terminated or truncated:
                break

        record = {
            "episode": episode + 1,
            "agent": agent.name,
            "traffic": traffic,
            "seed": seed,
            "epsilon": epsilon_used,
            **info,
        }

        if agent_type == "q_learning":
            record["q_table_size"] = len(
                agent.q_table
            )

        elif agent_type == "dqn":

            record["mean_loss"] = (
                float(np.mean(episode_losses))
                if episode_losses else None
            )

            record["replay_size"] = len(
                agent.replay_buffer
            )

            record["optimization_steps"] = (
                agent.optimization_steps
            )

        history.append(record)

        agent.decay_epsilon()

        print_interval = (
            100 if agent_type == "q_learning"
            else 25
        )

        if verbose and (
                (episode + 1) % print_interval == 0
                or episode == 0
                or episode + 1 == episodes
        ):

            recent_rewards = [
                row["total_reward"]
                for row in history[-100:]
            ]

            mean_reward = float(
                np.mean(recent_rewards)
            )

            message = (
                f"Episode {episode + 1:5d}/{episodes} | "
                f"Reward: {info['total_reward']:9.2f} | "
                f"Mean reward: {mean_reward:9.2f} | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

            if agent_type == "q_learning":

                message += (
                    f" | States: {len(agent.q_table)}"
                )

            elif agent_type == "dqn":

                mean_loss = record["mean_loss"]

                loss_text = (
                    f"{mean_loss:.4f}"
                    if mean_loss is not None
                    else "N/A"
                )

                message += (
                    f" | Loss: {loss_text}"
                    f" | Replay: "
                    f"{len(agent.replay_buffer)}"
                )

            print(message, flush=True)

    model_path = Path(model_dir) / (
        f"{agent_type}_{traffic}"
        f"_seed{seed}.{extension}"
    )

    history_path = Path(history_dir) / (
        f"{agent_type}_{traffic}"
        f"_seed{seed}.csv"
    )

    agent.save(model_path)

    history_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        history_path,
        index=False,
    )

    if verbose:
        print(f"\nModel saved to: {model_path}")
        print(
            f"Training history saved to: "
            f"{history_path}"
        )

    env.close()

    return agent, history_df


def train_q_learning(
    traffic="medium",
    episodes=2000,
    seed=42,
):
    return train_agent(
        agent_type="q_learning",
        traffic=traffic,
        episodes=episodes,
        seed=seed,
    )


def train_dqn(
    traffic="medium",
    episodes=500,
    seed=42,
):
    return train_agent(
        agent_type="dqn",
        traffic=traffic,
        episodes=episodes,
        seed=seed,
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train runway scheduling agents"
    )

    parser.add_argument(
        "--agent",
        choices=["q_learning", "dqn"],
        default="q_learning",
    )

    parser.add_argument(
        "--traffic",
        choices=list(TRAFFIC_CONFIGS.keys()),
        default="medium",
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    train_agent(
        agent_type=args.agent,
        traffic=args.traffic,
        episodes=args.episodes,
        seed=args.seed,
    )