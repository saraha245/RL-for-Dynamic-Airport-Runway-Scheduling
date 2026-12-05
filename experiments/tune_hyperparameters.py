import argparse
import json

from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from config import (
    QLearningConfig,
    DQNConfig,
    TUNING_CONFIG,
    TRAFFIC_CONFIGS,
)

from agents.q_learning import QLearningAgent
from agents.dqn import DQNAgent

from environments.runway_env import RunwayEnv
from experiments.train import train_agent


OUTPUT_DIR = Path("results/tuning")


def get_candidates(agent_type):
    """
    Define one-factor-at-a-time hyperparameter
    configurations.
    """

    if agent_type == "q_learning":

        base = QLearningConfig(
            alpha=0.1,
            gamma=0.99,
        )

        return {
            "original": base,

            "lower_lr": replace(
                base,
                alpha=0.05,
            ),

            "higher_lr": replace(
                base,
                alpha=0.2,
            ),

            "gamma_095": replace(
                base,
                gamma=0.95,
            ),

            "gamma_090": replace(
                base,
                gamma=0.90,
            ),
        }

    if agent_type == "dqn":

        base = DQNConfig(
            learning_rate=0.001,
            gamma=0.99,
        )

        return {
            "original": base,

            "lower_lr": replace(
                base,
                learning_rate=0.0005,
            ),

            "higher_lr": replace(
                base,
                learning_rate=0.003,
            ),

            "gamma_095": replace(
                base,
                gamma=0.95,
            ),

            "gamma_090": replace(
                base,
                gamma=0.90,
            ),
        }

    raise ValueError(
        f"Unknown agent: {agent_type}"
    )


def validate_agent(
    agent,
    traffic,
    validation_seed_start,
    episodes,
):
    """
    Evaluate a trained agent on unseen validation
    traffic without exploration.
    """

    env = RunwayEnv(
        config=TRAFFIC_CONFIGS[traffic]
    )

    records = []

    for episode in range(episodes):

        seed = validation_seed_start + episode

        obs, info = env.reset(seed=seed)

        unnecessary_idle_steps = 0

        while True:

            action = agent.select_action(obs)

            if action == 2 and obs[0] + obs[1] > 0:
                unnecessary_idle_steps += 1

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            if terminated or truncated:
                break

        records.append({
            "validation_seed": seed,
            "unnecessary_idle_steps": (
                unnecessary_idle_steps
            ),
            **info,
        })

    env.close()

    return pd.DataFrame(records)


def load_candidate(
    agent_type,
    agent_config,
    seed,
    model_path,
):
    """Load a previously trained tuning model."""

    if agent_type == "q_learning":

        agent = QLearningAgent(
            config=agent_config,
            seed=seed,
        )

    else:

        agent = DQNAgent(
            config=agent_config,
            seed=seed,
        )

    agent.load(model_path)

    return agent


def run_tuning(
    num_seeds=2,
    force_retrain=False,
):
    """
    Train and validate all candidate configurations.
    """

    config = TUNING_CONFIG

    if not 1 <= num_seeds <= len(
        config.training_seeds
    ):
        raise ValueError(
            "Number of seeds must be 1 or 2."
        )

    training_seeds = (
        config.training_seeds[:num_seeds]
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = []
    validation_frames = []

    total_jobs = (
        2
        * 5
        * len(config.traffic_scenarios)
        * len(training_seeds)
    )

    job_number = 0

    experiment_start = perf_counter()

    for agent_type in [
        "q_learning",
        "dqn",
    ]:

        candidates = get_candidates(agent_type)

        episodes = (
            config.q_learning_episodes
            if agent_type == "q_learning"
            else config.dqn_episodes
        )

        extension = (
            "pkl"
            if agent_type == "q_learning"
            else "pth"
        )

        for candidate_name, agent_config in (
            candidates.items()
        ):

            agent_config = replace(
                agent_config,
                episodes=episodes,
            )

            candidate_dir = (
                OUTPUT_DIR
                / agent_type
                / candidate_name
            )

            model_dir = (
                candidate_dir / "models"
            )

            history_dir = (
                candidate_dir / "training"
            )

            candidate_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            config_path = (
                candidate_dir / "config.json"
            )

            config_data = json.loads(
                json.dumps(asdict(agent_config))
            )

            matching_config = False

            if config_path.exists():

                with config_path.open() as file:

                    matching_config = (
                        json.load(file)
                        == config_data
                    )

            # Prevent reuse of models trained with
            # a different configuration.
            if (
                config_path.exists()
                and not matching_config
            ):

                for path in model_dir.glob("*"):
                    if path.is_file():
                        path.unlink()

                for path in history_dir.glob("*"):
                    if path.is_file():
                        path.unlink()

            with config_path.open("w") as file:

                json.dump(
                    config_data,
                    file,
                    indent=4,
                )

            for traffic in (
                config.traffic_scenarios
            ):

                for run_index, seed in enumerate(
                    training_seeds
                ):

                    job_number += 1

                    print(
                        f"\n[{job_number}/{total_jobs}] "
                        f"{agent_type} | "
                        f"{candidate_name} | "
                        f"{traffic} | "
                        f"seed={seed}",
                        flush=True,
                    )

                    model_path = model_dir / (
                        f"{agent_type}_{traffic}"
                        f"_seed{seed}.{extension}"
                    )

                    history_path = history_dir / (
                        f"{agent_type}_{traffic}"
                        f"_seed{seed}.csv"
                    )

                    complete = False

                    if (
                        matching_config
                        and model_path.exists()
                        and history_path.exists()
                        and not force_retrain
                    ):

                        history = pd.read_csv(
                            history_path
                        )

                        complete = (
                            len(history) == episodes
                            and history["episode"].iloc[-1]
                            == episodes
                        )

                    if complete:

                        agent = load_candidate(
                            agent_type,
                            agent_config,
                            seed,
                            model_path,
                        )

                        runtime = None

                        print(
                            "Reusing completed model.",
                            flush=True,
                        )

                    else:

                        start = perf_counter()

                        agent, history = train_agent(
                            agent_type=agent_type,
                            traffic=traffic,
                            episodes=episodes,
                            seed=seed,
                            agent_config=agent_config,
                            model_dir=model_dir,
                            history_dir=history_dir,
                            verbose=False,
                        )

                        runtime = (
                            perf_counter() - start
                        )

                        print(
                            f"Training time: "
                            f"{runtime:.2f} seconds",
                            flush=True,
                        )

                    validation_seed_start = (
                        config.validation_seed_start
                        + run_index
                        * config.validation_seed_stride
                    )

                    validation_df = validate_agent(
                        agent=agent,
                        traffic=traffic,
                        validation_seed_start=(
                            validation_seed_start
                        ),
                        episodes=(
                            config.validation_episodes
                        ),
                    )

                    learning_rate = (
                        agent_config.alpha
                        if agent_type == "q_learning"
                        else agent_config.learning_rate
                    )

                    metadata = {
                        "agent_type": agent_type,
                        "candidate": candidate_name,
                        "traffic": traffic,
                        "training_seed": seed,
                        "run_id": run_index + 1,
                        "learning_rate": learning_rate,
                        "gamma": agent_config.gamma,
                    }

                    for key, value in metadata.items():

                        validation_df[key] = value

                    validation_frames.append(
                        validation_df
                    )

                    record = {
                        **metadata,

                        "training_episodes": episodes,

                        "runtime_seconds": runtime,

                        "mean_reward": validation_df[
                            "total_reward"
                        ].mean(),

                        "mean_queue_delay": validation_df[
                            "total_queue_delay"
                        ].mean(),

                        "mean_urgent_delay": validation_df[
                            "total_urgent_delay"
                        ].mean(),

                        "mean_landing_wait": validation_df[
                            "average_landing_wait"
                        ].mean(),

                        "mean_takeoff_wait": validation_df[
                            "average_takeoff_wait"
                        ].mean(),

                        "mean_throughput": validation_df[
                            "throughput"
                        ].mean(),

                        "mean_invalid_actions": validation_df[
                            "invalid_actions"
                        ].mean(),

                        "mean_unnecessary_idle": validation_df[
                            "unnecessary_idle_steps"
                        ].mean(),
                    }

                    records.append(record)

                    print(
                        f"Validation reward: "
                        f"{record['mean_reward']:.3f} | "
                        f"Queue delay: "
                        f"{record['mean_queue_delay']:.3f}",
                        flush=True,
                    )

                    # Save incrementally.
                    pd.DataFrame(records).to_csv(
                        OUTPUT_DIR / "tuning_runs.csv",
                        index=False,
                    )

                    pd.concat(
                        validation_frames,
                        ignore_index=True,
                    ).to_csv(
                        OUTPUT_DIR
                        / "validation_results.csv",
                        index=False,
                    )

    results = pd.DataFrame(records)

    summarize_tuning(results)

    elapsed = (
        perf_counter() - experiment_start
    )

    print(
        f"\nTuning completed in "
        f"{elapsed / 60:.2f} minutes."
    )

    return results


def summarize_tuning(results):
    """
    Compare candidates and select the configuration
    with the greatest average validation reward
    improvement over the original configuration.
    """

    summary = (
        results.groupby([
            "agent_type",
            "candidate",
            "traffic",
            "learning_rate",
            "gamma",
        ])
        .agg(
            mean_reward=(
                "mean_reward", "mean"
            ),
            std_reward=(
                "mean_reward", "std"
            ),
            mean_queue_delay=(
                "mean_queue_delay", "mean"
            ),
            mean_urgent_delay=(
                "mean_urgent_delay", "mean"
            ),
            mean_throughput=(
                "mean_throughput", "mean"
            ),
            mean_invalid_actions=(
                "mean_invalid_actions", "mean"
            ),
            mean_unnecessary_idle=(
                "mean_unnecessary_idle", "mean"
            ),
        )
        .reset_index()
    )

    # Match each candidate against the original
    # configuration under the same traffic scenario.
    originals = summary[
        summary["candidate"] == "original"
    ][[
        "agent_type",
        "traffic",
        "mean_reward",
    ]].rename(columns={
        "mean_reward": "original_reward"
    })

    summary = summary.merge(
        originals,
        on=["agent_type", "traffic"],
        validate="many_to_one",
    )

    summary["reward_improvement"] = (
        summary["mean_reward"]
        - summary["original_reward"]
    )

    rankings = (
        summary.groupby([
            "agent_type",
            "candidate",
            "learning_rate",
            "gamma",
        ])
        .agg(
            mean_reward_improvement=(
                "reward_improvement", "mean"
            ),
            mean_reward=(
                "mean_reward", "mean"
            ),
            mean_queue_delay=(
                "mean_queue_delay", "mean"
            ),
            mean_urgent_delay=(
                "mean_urgent_delay", "mean"
            ),
        )
        .reset_index()
    )

    # Prefer the original configuration if the
    # reward improvements are exactly tied.
    rankings["original_preference"] = (
        rankings["candidate"] == "original"
    )

    rankings = rankings.sort_values(
        [
            "agent_type",
            "mean_reward_improvement",
            "original_preference",
        ],
        ascending=[True, False, False],
    ).drop(columns=["original_preference"])

    selected = (
        rankings.groupby("agent_type")
        .head(1)
        .reset_index(drop=True)
    )

    summary.to_csv(
        OUTPUT_DIR / "tuning_summary.csv",
        index=False,
    )

    rankings.to_csv(
        OUTPUT_DIR / "candidate_rankings.csv",
        index=False,
    )

    selected.to_csv(
        OUTPUT_DIR / "selected_parameters.csv",
        index=False,
    )

    print("\nVALIDATION RESULTS BY TRAFFIC\n")

    print(
        summary.round(4).to_string(index=False)
    )

    print("\nCANDIDATE RANKINGS\n")

    print(
        rankings.round(4).to_string(index=False)
    )

    print("\nSELECTED PARAMETERS\n")

    print(
        selected.round(4).to_string(index=False)
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Tune RL hyperparameters"
    )

    parser.add_argument(
        "--seeds",
        type=int,
        choices=[1, 2],
        default=2,
    )

    parser.add_argument(
        "--force-retrain",
        action="store_true",
    )

    args = parser.parse_args()

    run_tuning(
        num_seeds=args.seeds,
        force_retrain=args.force_retrain,
    )