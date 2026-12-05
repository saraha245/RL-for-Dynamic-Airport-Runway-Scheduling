import argparse
from pathlib import Path

import pandas as pd

from agents.q_learning import QLearningAgent

from config import (
    TRAFFIC_CONFIGS,
    QLearningConfig,
)

from environments.runway_env import RunwayEnv


def train_q_learning(
    traffic="medium",
    episodes=2000,
    seed=42,
):
    env = RunwayEnv(
        config=TRAFFIC_CONFIGS[traffic]
    )

    agent_config = QLearningConfig(
        episodes=episodes
    )

    agent = QLearningAgent(
        config=agent_config,
        seed=seed,
    )

    history = []

    for episode in range(episodes):

        # Vary traffic between training episodes.
        obs, info = env.reset(
            seed=seed + episode
        )

        epsilon_used = agent.epsilon

        while True:
            action = agent.select_action(
                obs,
                training=True,
            )

            next_obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            agent.update(
                observation=obs,
                action=action,
                reward=reward,
                next_observation=next_obs,
                terminated=terminated,
            )

            obs = next_obs

            if terminated or truncated:
                break

        history.append({
            "episode": episode + 1,
            "agent": agent.name,
            "traffic": traffic,
            "seed": seed,
            "epsilon": epsilon_used,
            "q_table_size": len(agent.q_table),
            **info,
        })

        agent.decay_epsilon()

        if (
            (episode + 1) % 100 == 0
            or episode == 0
            or episode + 1 == episodes
        ):
            recent_rewards = [
                row["total_reward"]
                for row in history[-100:]
            ]

            mean_reward = (
                sum(recent_rewards)
                / len(recent_rewards)
            )

            print(
                f"Episode {episode + 1:5d}/{episodes} | "
                f"Reward: {info['total_reward']:9.2f} | "
                f"Mean reward: {mean_reward:9.2f} | "
                f"Epsilon: {agent.epsilon:.3f} | "
                f"States: {len(agent.q_table)}"
            )

    model_path = Path(
        f"models/q_learning_{traffic}_seed{seed}.pkl"
    )

    history_path = Path(
        f"results/training/"
        f"q_learning_{traffic}_seed{seed}.csv"
    )

    agent.save(model_path)

    history_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(history).to_csv(
        history_path,
        index=False,
    )

    print(f"\nModel saved to: {model_path}")
    print(f"Training history saved to: {history_path}")

    env.close()

    return agent, pd.DataFrame(history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train runway scheduling agents"
    )

    parser.add_argument(
        "--agent",
        choices=["q_learning"],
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
        default=2000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    train_q_learning(
        traffic=args.traffic,
        episodes=args.episodes,
        seed=args.seed,
    )