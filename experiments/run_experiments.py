import argparse
import json

from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import pandas as pd

from config import (
    QLearningConfig,
    DQNConfig,
    EXPERIMENT_CONFIG,
    TRAFFIC_CONFIGS,
)

from experiments.train import train_agent

from experiments.evaluate import (
    AGENT_TYPES,
    evaluate_agent,
)


OUTPUT_DIR = Path("results/evaluation")


def model_paths(agent_type, traffic, seed):
    """
    Return model, training history, and configuration
    metadata paths for a training run.
    """

    extension = (
        "pkl"
        if agent_type == "q_learning"
        else "pth"
    )

    stem = (
        f"{agent_type}_{traffic}_seed{seed}"
    )

    model_path = Path("models") / (
        f"{stem}.{extension}"
    )

    history_path = Path("results/training") / (
        f"{stem}.csv"
    )

    metadata_path = Path("models") / (
        f"{stem}.json"
    )

    return model_path, history_path, metadata_path


def get_training_config(agent_type, episodes):
    """
    Construct the selected final agent configuration.
    """

    if agent_type == "q_learning":

        return replace(
            QLearningConfig(),
            episodes=episodes,
        )

    if agent_type == "dqn":

        return replace(
            DQNConfig(),
            episodes=episodes,
        )

    raise ValueError(
        f"Unknown RL agent: {agent_type}"
    )


def get_metadata(
    agent_type,
    traffic,
    seed,
    episodes,
):
    """
    Record the exact configuration used for training.
    """

    metadata = {
        "agent_type": agent_type,
        "traffic": traffic,
        "training_seed": seed,

        "agent_config": asdict(
            get_training_config(
                agent_type,
                episodes,
            )
        ),

        "environment_config": asdict(
            TRAFFIC_CONFIGS[traffic]
        ),
    }

    # Normalize tuples to JSON-compatible lists.
    return json.loads(
        json.dumps(metadata)
    )


def training_complete(
    agent_type,
    traffic,
    seed,
    episodes,
):
    """
    Check whether a compatible completed training
    run already exists.
    """

    model_path, history_path, metadata_path = (
        model_paths(
            agent_type,
            traffic,
            seed,
        )
    )

    if not (
        model_path.exists()
        and history_path.exists()
        and metadata_path.exists()
    ):
        return False

    try:

        with metadata_path.open() as file:
            saved_metadata = json.load(file)

        expected_metadata = get_metadata(
            agent_type,
            traffic,
            seed,
            episodes,
        )

        if saved_metadata != expected_metadata:
            return False

        history = pd.read_csv(history_path)

        if len(history) != episodes:
            return False

        if history["episode"].iloc[-1] != episodes:
            return False

        if not (history["seed"] == seed).all():
            return False

        if not (history["traffic"] == traffic).all():
            return False

        return True

    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
    ):
        return False


def run_experiments(
    num_runs=3,
    evaluation_episodes=50,
    force_retrain=False,
):
    """
    Train and evaluate all scheduling algorithms
    under the controlled experimental protocol.
    """

    config = EXPERIMENT_CONFIG

    if not 1 <= num_runs <= len(
        config.training_seeds
    ):
        raise ValueError(
            "Number of runs must be between 1 and "
            f"{len(config.training_seeds)}."
        )

    if not (
        1 <= evaluation_episodes
        <= config.evaluation_seed_stride
    ):
        raise ValueError(
            "Invalid number of evaluation episodes."
        )

    training_seeds = (
        config.training_seeds[:num_runs]
    )

    traffic_scenarios = (
        config.traffic_scenarios
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    experiment_start = perf_counter()

    training_records = []

    total_training_jobs = (
        len(traffic_scenarios)
        * len(training_seeds)
        * 2
    )

    total_evaluation_jobs = (
        len(traffic_scenarios)
        * len(training_seeds)
        * len(AGENT_TYPES)
    )

    print("\n" + "=" * 70)
    print("CONTROLLED RUNWAY SCHEDULING EXPERIMENTS")
    print("=" * 70)

    print(f"Traffic scenarios: {traffic_scenarios}")
    print(f"Training seeds: {training_seeds}")
    print(f"Training jobs: {total_training_jobs}")
    print(
        f"Evaluation episodes per run: "
        f"{evaluation_episodes}"
    )

    print(
        f"Total evaluation episodes: "
        f"{total_evaluation_jobs * evaluation_episodes}"
    )

    # -------------------------------------------------
    # PHASE 1: Train RL agents
    # -------------------------------------------------

    print("\n" + "=" * 70)
    print("PHASE 1: TRAINING RL AGENTS")
    print("=" * 70)

    job_number = 0

    for traffic in traffic_scenarios:

        for seed in training_seeds:

            for agent_type in [
                "q_learning",
                "dqn",
            ]:

                job_number += 1

                episodes = (
                    config.q_learning_episodes
                    if agent_type == "q_learning"
                    else config.dqn_episodes
                )

                print(
                    f"\n[{job_number}/{total_training_jobs}] "
                    f"{agent_type} | "
                    f"Traffic: {traffic} | "
                    f"Seed: {seed}",
                    flush=True,
                )

                model_path, history_path, metadata_path = (
                    model_paths(
                        agent_type,
                        traffic,
                        seed,
                    )
                )

                if (
                    not force_retrain
                    and training_complete(
                        agent_type,
                        traffic,
                        seed,
                        episodes,
                    )
                ):

                    print(
                        "Reusing compatible completed model.",
                        flush=True,
                    )

                    runtime = None
                    status = "reused"

                else:

                    # Remove stale metadata before training.
                    # An interrupted run must not appear
                    # to be a completed compatible run.
                    metadata_path.unlink(
                        missing_ok=True
                    )

                    start = perf_counter()

                    agent_config = get_training_config(
                        agent_type,
                        episodes,
                    )

                    agent, history = train_agent(
                        agent_type=agent_type,
                        traffic=traffic,
                        episodes=episodes,
                        seed=seed,
                        agent_config=agent_config,
                        verbose=False,
                    )

                    runtime = (
                        perf_counter() - start
                    )

                    status = "trained"

                    metadata = get_metadata(
                        agent_type,
                        traffic,
                        seed,
                        episodes,
                    )

                    with metadata_path.open("w") as file:

                        json.dump(
                            metadata,
                            file,
                            indent=4,
                        )

                    print(
                        f"Training completed in "
                        f"{runtime:.2f} seconds.",
                        flush=True,
                    )

                    print(
                        f"Final 100-episode mean reward: "
                        f"{history['total_reward'].tail(100).mean():.3f}",
                        flush=True,
                    )

                    del agent
                    del history

                training_records.append({
                    "agent_type": agent_type,
                    "traffic": traffic,
                    "training_seed": seed,
                    "training_episodes": episodes,

                    "training_steps": (
                        episodes
                        * TRAFFIC_CONFIGS[
                            traffic
                        ].episode_length
                    ),

                    "runtime_seconds": runtime,
                    "status": status,
                })

                pd.DataFrame(
                    training_records
                ).to_csv(
                    OUTPUT_DIR / "training_runs.csv",
                    index=False,
                )

    # -------------------------------------------------
    # PHASE 2: Evaluate all scheduling algorithms
    # -------------------------------------------------

    print("\n" + "=" * 70)
    print("PHASE 2: EVALUATING ALL AGENTS")
    print("=" * 70)

    evaluation_frames = []

    job_number = 0

    for traffic in traffic_scenarios:

        for run_index, seed in enumerate(
            training_seeds
        ):

            run_id = run_index + 1

            evaluation_seed_start = (
                config.evaluation_seed_start
                + run_index
                * config.evaluation_seed_stride
            )

            for agent_type in AGENT_TYPES:

                job_number += 1

                print(
                    f"\n[{job_number}/{total_evaluation_jobs}] "
                    f"{agent_type} | "
                    f"Traffic: {traffic} | "
                    f"Run: {run_id}",
                    flush=True,
                )

                results = evaluate_agent(
                    agent_type=agent_type,
                    traffic=traffic,
                    training_seed=seed,
                    evaluation_episodes=evaluation_episodes,
                    evaluation_seed_start=(
                        evaluation_seed_start
                    ),
                    run_id=run_id,
                )

                evaluation_frames.append(
                    results
                )

                print(
                    f"Mean reward: "
                    f"{results['total_reward'].mean():.3f} | "
                    f"Queue delay: "
                    f"{results['total_queue_delay'].mean():.3f} | "
                    f"Throughput: "
                    f"{results['throughput'].mean():.3f}",
                    flush=True,
                )

                # Save incremental evaluation results.
                pd.concat(
                    evaluation_frames,
                    ignore_index=True,
                ).to_csv(
                    OUTPUT_DIR
                    / "all_evaluation_results.csv",
                    index=False,
                )

    # -------------------------------------------------
    # PHASE 3: Save final results
    # -------------------------------------------------

    all_results = pd.concat(
        evaluation_frames,
        ignore_index=True,
    )

    all_results.to_csv(
        OUTPUT_DIR / "all_evaluation_results.csv",
        index=False,
    )

    elapsed = (
        perf_counter() - experiment_start
    )

    print("\n" + "=" * 70)
    print("EXPERIMENTS COMPLETE")
    print("=" * 70)

    print(
        f"Total training jobs: "
        f"{total_training_jobs}"
    )

    print(
        f"Total evaluation episodes: "
        f"{len(all_results)}"
    )

    print(
        f"Total runtime: "
        f"{elapsed / 60:.2f} minutes"
    )

    print(
        "\nTraining records saved to: "
        "results/evaluation/training_runs.csv"
    )

    print(
        "Evaluation results saved to: "
        "results/evaluation/all_evaluation_results.csv"
    )

    return all_results


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Run controlled runway scheduling experiments"
        )
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=len(
            EXPERIMENT_CONFIG.training_seeds
        ),
    )

    parser.add_argument(
        "--evaluation-episodes",
        type=int,
        default=(
            EXPERIMENT_CONFIG.evaluation_episodes
        ),
    )

    parser.add_argument(
        "--force-retrain",
        action="store_true",
    )

    args = parser.parse_args()

    run_experiments(
        num_runs=args.runs,
        evaluation_episodes=args.evaluation_episodes,
        force_retrain=args.force_retrain,
    )