import argparse
from pathlib import Path

import pandas as pd

from config import (
    DEFAULT_SEED,
    EXPERIMENT_CONFIG,
    TRAFFIC_CONFIGS,
)

from agents.fcfs import FCFSAgent
from agents.landing_priority import LandingPriorityAgent
from agents.q_learning import QLearningAgent
from agents.dqn import DQNAgent

from environments.runway_env import RunwayEnv


AGENT_TYPES = [
    "fcfs",
    "landing_priority",
    "q_learning",
    "dqn",
]


def load_agent(
    agent_type,
    traffic,
    training_seed=DEFAULT_SEED,
):
    """
    Initialize a baseline agent or load a trained
    reinforcement learning agent.
    """

    if agent_type == "fcfs":
        return FCFSAgent()

    if agent_type == "landing_priority":
        return LandingPriorityAgent()

    if agent_type == "q_learning":

        agent = QLearningAgent(
            seed=training_seed
        )

        model_path = Path("models") / (
            f"q_learning_{traffic}"
            f"_seed{training_seed}.pkl"
        )

    elif agent_type == "dqn":

        agent = DQNAgent(
            seed=training_seed
        )

        model_path = Path("models") / (
            f"dqn_{traffic}"
            f"_seed{training_seed}.pth"
        )

    else:
        raise ValueError(
            f"Unknown agent type: {agent_type}"
        )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    agent.load(model_path)

    return agent


def evaluate_agent(
    agent_type,
    traffic,
    training_seed=DEFAULT_SEED,
    evaluation_episodes=50,
    evaluation_seed_start=100000,
    run_id=1,
):
    """
    Evaluate an agent on unseen stochastic traffic.

    Returns a DataFrame containing one row per
    evaluation episode.
    """

    if evaluation_episodes < 1:
        raise ValueError(
            "Evaluation episodes must be positive."
        )

    env = RunwayEnv(
        config=TRAFFIC_CONFIGS[traffic]
    )

    agent = load_agent(
        agent_type=agent_type,
        traffic=traffic,
        training_seed=training_seed,
    )

    records = []

    for episode in range(evaluation_episodes):

        evaluation_seed = (
            evaluation_seed_start + episode
        )

        obs, info = env.reset(
            seed=evaluation_seed
        )

        unnecessary_idle_steps = 0

        while True:

            # RL agents use greedy evaluation.
            # Baselines use deterministic policies.
            action = agent.select_action(obs)

            # Count intentional idling when at least
            # one aircraft is available for service.
            if action == 2 and obs[0] + obs[1] > 0:
                unnecessary_idle_steps += 1

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            if terminated or truncated:
                break

        generated_aircraft = (
            info["total_arrivals"]
            + info["total_departures"]
        )

        completion_rate = (
            info["completed_operations"]
            / generated_aircraft
            if generated_aircraft > 0
            else 0.0
        )

        records.append({
            "agent": agent.name,
            "agent_type": agent_type,
            "traffic": traffic,
            "run_id": run_id,

            "training_seed": (
                training_seed
                if agent_type in [
                    "q_learning",
                    "dqn",
                ]
                else None
            ),

            "evaluation_episode": episode + 1,
            "evaluation_seed": evaluation_seed,
            "generated_aircraft": generated_aircraft,
            "completion_rate": completion_rate,

            "unnecessary_idle_steps": (
                unnecessary_idle_steps
            ),

            **info,
        })

    env.close()

    return pd.DataFrame(records)


def print_evaluation_summary(results):
    """
    Print mean performance metrics by agent.
    """

    metrics = [
        "total_reward",
        "average_wait",
        "average_landing_wait",
        "average_takeoff_wait",
        "max_wait",
        "total_queue_delay",
        "total_urgent_delay",
        "throughput",
        "completion_rate",
        "remaining_aircraft",
        "invalid_actions",
        "unnecessary_idle_steps",
    ]

    summary = (
        results.groupby("agent")[metrics]
        .mean()
        .round(3)
    )

    print("\nEVALUATION SUMMARY\n")
    print(summary.to_string())


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate runway scheduling agents"
    )

    parser.add_argument(
        "--agent",
        choices=AGENT_TYPES + ["all"],
        default="all",
    )

    parser.add_argument(
        "--traffic",
        choices=list(TRAFFIC_CONFIGS.keys()),
        default="medium",
    )

    parser.add_argument(
        "--training-seed",
        type=int,
        default=DEFAULT_SEED,
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=EXPERIMENT_CONFIG.evaluation_episodes,
    )

    parser.add_argument(
        "--evaluation-seed",
        type=int,
        default=EXPERIMENT_CONFIG.evaluation_seed_start,
    )

    args = parser.parse_args()

    selected_agents = (
        AGENT_TYPES
        if args.agent == "all"
        else [args.agent]
    )

    frames = []

    for agent_type in selected_agents:

        print(
            f"Evaluating {agent_type} | "
            f"Traffic: {args.traffic} | "
            f"Episodes: {args.episodes}"
        )

        results = evaluate_agent(
            agent_type=agent_type,
            traffic=args.traffic,
            training_seed=args.training_seed,
            evaluation_episodes=args.episodes,
            evaluation_seed_start=args.evaluation_seed,
        )

        frames.append(results)

    all_results = pd.concat(
        frames,
        ignore_index=True,
    )

    output_dir = Path("results/evaluation")

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = output_dir / (
        f"evaluation_{args.agent}_{args.traffic}"
        f"_seed{args.training_seed}"
        f"_eval{args.evaluation_seed}.csv"
    )

    all_results.to_csv(
        output_path,
        index=False,
    )

    print_evaluation_summary(all_results)

    print(f"\nResults saved to: {output_path}")