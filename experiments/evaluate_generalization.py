import argparse

from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from config import (
    EnvironmentConfig,
    EXPERIMENT_CONFIG,
)

from environments.runway_env import RunwayEnv

from experiments.evaluate import load_agent


OUTPUT_DIR = Path("results/generalization")

RL_AGENTS = [
    "q_learning",
    "dqn",
]

BASELINES = [
    "fcfs",
    "landing_priority",
]

TRAINING_TRAFFIC = [
    "low",
    "medium",
    "heavy",
]

CORE_SCENARIOS = [
    "low",
    "medium",
    "heavy",
]

EVALUATION_SEED_START = 200000
EVALUATION_SEED_STRIDE = 1000


# ==================================================
# EXPERIMENTAL CONDITIONS
# ==================================================

TEST_SCENARIOS = {
    "symmetric_020": (0.1, 0.1),
    "low": (0.2, 0.2),
    "symmetric_060": (0.3, 0.3),
    "medium": (0.4, 0.4),
    "critical": (0.5, 0.5),
    "heavy": (0.6, 0.6),
    "symmetric_140": (0.7, 0.7),
    "symmetric_160": (0.8, 0.8),

    "departure_dominant_080": (0.2, 0.6),
    "arrival_dominant_080": (0.6, 0.2),

    "departure_dominant_120": (0.4, 0.8),
    "arrival_dominant_120": (0.8, 0.4),
}


def get_environment_config(test_scenario):

    landing_probability, takeoff_probability = (
        TEST_SCENARIOS[test_scenario]
    )

    return replace(
        EnvironmentConfig(),
        landing_probability=landing_probability,
        takeoff_probability=takeoff_probability,
    )


def get_training_conditions(test_scenario):

    if test_scenario in CORE_SCENARIOS:
        return TRAINING_TRAFFIC

    return ["medium", "heavy"]


# ==================================================
# POLICY DECISION CLASSIFICATION
# ==================================================

def classify_decision(obs, action, urgency_threshold):

    landing_count = int(obs[0])
    takeoff_count = int(obs[1])

    landing_wait = int(obs[2])
    takeoff_wait = int(obs[3])

    urgent_count = int(obs[4])

    empty = (
        landing_count == 0
        and takeoff_count == 0
    )

    both_nonempty = (
        landing_count > 0
        and takeoff_count > 0
    )

    invalid = (
        (action == 0 and landing_count == 0)
        or
        (action == 1 and takeoff_count == 0)
    )

    unnecessary_idle = (
        action == 2 and not empty
    )

    conditions = {
        "all_states": True,

        "empty_system": empty,

        "both_nonempty": both_nonempty,

        "landing_only": (
            landing_count > 0
            and takeoff_count == 0
        ),

        "takeoff_only": (
            takeoff_count > 0
            and landing_count == 0
        ),

        "urgent_arrivals": urgent_count > 0,

        "urgent_both_nonempty": (
            both_nonempty
            and urgent_count > 0
        ),

        "near_urgency_both_nonempty": (
            both_nonempty
            and urgency_threshold - 2
            <= landing_wait
            < urgency_threshold
        ),

        "departure_backlog": (
            takeoff_count >= 5
        ),

        "departure_backlog_both_nonempty": (
            both_nonempty
            and takeoff_count >= 5
        ),

        "landing_wait_longer": (
            both_nonempty
            and landing_wait > takeoff_wait
        ),

        "takeoff_wait_longer": (
            both_nonempty
            and takeoff_wait > landing_wait
        ),

        "equal_wait": (
            both_nonempty
            and landing_wait == takeoff_wait
        ),
    }

    active_conditions = [
        name
        for name, active in conditions.items()
        if active
    ]

    return (
        active_conditions,
        invalid,
        unnecessary_idle,
    )


# ==================================================
# WAITING-TIME BINS FOR POLICY ANALYSIS
# ==================================================

def waiting_time_bin(wait):

    if wait == 0:
        return "0"

    if wait <= 2:
        return "1-2"

    if wait <= 4:
        return "3-4"

    if wait <= 7:
        return "5-7"

    if wait <= 9:
        return "8-9"

    if wait <= 14:
        return "10-14"

    if wait <= 19:
        return "15-19"

    return "20+"


def queue_size_bin(count):

    if count == 0:
        return "0"

    if count == 1:
        return "1"

    if count <= 3:
        return "2-3"

    if count <= 7:
        return "4-7"

    if count <= 15:
        return "8-15"

    return "16+"


# ==================================================
# EVALUATE ONE FROZEN POLICY
# ==================================================

def evaluate_policy(
    agent_type,
    training_traffic,
    test_scenario,
    training_seed,
    run_id,
    evaluation_episodes,
):

    env_config = get_environment_config(
        test_scenario
    )

    env = RunwayEnv(
        config=env_config
    )

    agent = load_agent(
        agent_type=agent_type,
        traffic=training_traffic,
        training_seed=training_seed,
    )

    is_rl = agent_type in RL_AGENTS

    is_q_learning = (
        agent_type == "q_learning"
    )

    # Freeze the original Q-table state coverage.

    known_states = (
        frozenset(agent.q_table.keys())
        if is_q_learning
        else None
    )

    original_q_table_size = (
        len(agent.q_table)
        if is_q_learning
        else None
    )

    episode_records = []

    decision_counts = Counter()
    invalid_counts = Counter()
    idle_counts = Counter()
    unseen_counts = Counter()

    observed_state_counts = Counter()

    metadata = {
        "agent": agent.name,
        "agent_type": agent_type,

        "training_traffic": (
            training_traffic
            if is_rl
            else "baseline"
        ),

        "test_scenario": test_scenario,

        "training_seed": (
            training_seed
            if is_rl
            else None
        ),

        "run_id": run_id,

        "landing_probability":
            env_config.landing_probability,

        "takeoff_probability":
            env_config.takeoff_probability,

        "offered_demand": round(
            env_config.landing_probability
            + env_config.takeoff_probability,
            6,
        ),
    }

    seed_start = (
        EVALUATION_SEED_START
        + (run_id - 1)
        * EVALUATION_SEED_STRIDE
    )

    try:

        for episode in range(
            evaluation_episodes
        ):

            evaluation_seed = (
                seed_start + episode
            )

            obs, info = env.reset(
                seed=evaluation_seed
            )

            unnecessary_idle_steps = 0

            unseen_state_steps = 0

            decision_steps = 0

            invalid_action_steps = 0

            while True:

                # Measure state coverage before
                # selecting the greedy action.

                unseen = False

                if is_q_learning:

                    state = (
                        agent.discretize_state(obs)
                    )

                    unseen = (
                        state not in known_states
                    )

                    unseen_state_steps += int(
                        unseen
                    )

                # No exploration or updates.

                action = int(
                    agent.select_action(obs)
                )

                (
                    conditions,
                    invalid,
                    unnecessary_idle,
                ) = classify_decision(
                    obs,
                    action,
                    env_config.urgency_threshold,
                )

                decision_steps += 1

                invalid_action_steps += int(
                    invalid
                )

                unnecessary_idle_steps += int(
                    unnecessary_idle
                )

                # Conditional action frequencies.

                for condition in conditions:

                    key = (
                        condition,
                        action,
                    )

                    decision_counts[key] += 1

                    invalid_counts[key] += int(
                        invalid
                    )

                    idle_counts[key] += int(
                        unnecessary_idle
                    )

                    unseen_counts[key] += int(
                        unseen
                    )

                # Joint distribution of observed
                # states and selected actions.
                #
                # Store aggregated counts instead
                # of millions of individual rows.

                state_key = (
                    queue_size_bin(int(obs[0])),
                    queue_size_bin(int(obs[1])),
                    waiting_time_bin(int(obs[2])),
                    waiting_time_bin(int(obs[3])),
                    int(obs[4] > 0),
                    action,
                    int(invalid),
                    int(unnecessary_idle),
                    (
                        int(unseen)
                        if is_q_learning
                        else -1
                    ),
                )

                observed_state_counts[
                    state_key
                ] += 1

                (
                    obs,
                    reward,
                    terminated,
                    truncated,
                    info,
                ) = env.step(action)

                if terminated or truncated:
                    break

            assert (
                invalid_action_steps
                == info["invalid_actions"]
            )

            assert (
                decision_steps
                == env_config.episode_length
            )

            generated_aircraft = (
                info["total_arrivals"]
                + info["total_departures"]
            )

            completion_rate = (
                info["completed_operations"]
                / generated_aircraft
                if generated_aircraft > 0
                else np.nan
            )

            landing_completion_rate = (
                info["completed_landings"]
                / info["total_arrivals"]
                if info["total_arrivals"] > 0
                else np.nan
            )

            takeoff_completion_rate = (
                info["completed_takeoffs"]
                / info["total_departures"]
                if info["total_departures"] > 0
                else np.nan
            )

            episode_records.append({

                **metadata,

                "evaluation_episode":
                    episode + 1,

                "evaluation_seed":
                    evaluation_seed,

                "generated_aircraft":
                    generated_aircraft,

                "completion_rate":
                    completion_rate,

                "landing_completion_rate":
                    landing_completion_rate,

                "takeoff_completion_rate":
                    takeoff_completion_rate,

                "unnecessary_idle_steps":
                    unnecessary_idle_steps,

                "decision_steps":
                    decision_steps,

                "unseen_state_steps": (
                    unseen_state_steps
                    if is_q_learning
                    else np.nan
                ),

                "unseen_state_rate": (
                    unseen_state_steps
                    / decision_steps
                    if is_q_learning
                    else np.nan
                ),

                **info,
            })

    finally:

        env.close()

    # Verify that evaluation did not expand
    # or otherwise change Q-table coverage.

    if is_q_learning:

        assert (
            len(agent.q_table)
            == original_q_table_size
        )

        assert (
            frozenset(agent.q_table.keys())
            == known_states
        )

    # --------------------------------------------------
    # CONDITIONAL DECISION COUNTS
    # --------------------------------------------------

    decision_records = []

    conditions = sorted({
        condition
        for condition, _ in decision_counts
    })

    for condition in conditions:

        for action in range(3):

            key = (
                condition,
                action,
            )

            decision_records.append({

                **metadata,

                "condition": condition,

                "action": action,

                "action_name": [
                    "LAND",
                    "TAKEOFF",
                    "IDLE",
                ][action],

                "count":
                    decision_counts[key],

                "invalid_count":
                    invalid_counts[key],

                "unnecessary_idle_count":
                    idle_counts[key],

                "unseen_count": (
                    unseen_counts[key]
                    if is_q_learning
                    else np.nan
                ),
            })

    # --------------------------------------------------
    # OBSERVED STATE-ACTION DISTRIBUTION
    # --------------------------------------------------

    state_records = []

    for key, count in (
        observed_state_counts.items()
    ):

        (
            landing_queue_bin,
            takeoff_queue_bin,
            landing_wait_bin,
            takeoff_wait_bin,
            urgent_present,
            action,
            invalid,
            unnecessary_idle,
            unseen,
        ) = key

        state_records.append({

            **metadata,

            "landing_queue_bin":
                landing_queue_bin,

            "takeoff_queue_bin":
                takeoff_queue_bin,

            "landing_wait_bin":
                landing_wait_bin,

            "takeoff_wait_bin":
                takeoff_wait_bin,

            "urgent_present":
                urgent_present,

            "action":
                action,

            "invalid":
                invalid,

            "unnecessary_idle":
                unnecessary_idle,

            "unseen": (
                unseen
                if is_q_learning
                else np.nan
            ),

            "count":
                count,
        })

    episodes = pd.DataFrame(
        episode_records
    )

    decisions = pd.DataFrame(
        decision_records
    )

    states = pd.DataFrame(
        state_records
    )

    expected_steps = (
        evaluation_episodes
        * env_config.episode_length
    )

    assert (
        decisions.loc[
            decisions["condition"]
            == "all_states",
            "count",
        ].sum()
        == expected_steps
    )

    assert (
        states["count"].sum()
        == expected_steps
    )

    return (
        episodes,
        decisions,
        states,
    )


# ==================================================
# MATCHED BASELINE COMPARISONS
# ==================================================

def add_baseline_comparisons(df):

    keys = [
        "test_scenario",
        "run_id",
        "evaluation_seed",
    ]

    baseline_metrics = [
        "total_reward",
        "total_queue_delay",
        "total_urgent_delay",
        "total_arrivals",
        "total_departures",
    ]

    lp = df[
        df["agent_type"]
        == "landing_priority"
    ][
        keys + baseline_metrics
    ].rename(
        columns={
            metric: f"lp_{metric}"
            for metric in baseline_metrics
        }
    )

    fcfs = df[
        df["agent_type"] == "fcfs"
    ][
        keys + ["total_reward"]
    ].rename(
        columns={
            "total_reward":
                "fcfs_total_reward"
        }
    )

    df = df.merge(
        lp,
        on=keys,
        validate="many_to_one",
    )

    df = df.merge(
        fcfs,
        on=keys,
        validate="many_to_one",
    )

    assert (
        df["total_arrivals"]
        == df["lp_total_arrivals"]
    ).all()

    assert (
        df["total_departures"]
        == df["lp_total_departures"]
    ).all()

    df["optimality_gap"] = (
        df["lp_total_reward"]
        - df["total_reward"]
    )

    assert (
        df["optimality_gap"] >= -1e-6
    ).all()

    df["optimality_gap"] = (
        df["optimality_gap"]
        .clip(lower=0)
    )

    df["optimal_episode"] = (
        np.isclose(
            df["optimality_gap"],
            0,
            atol=1e-6,
            rtol=0,
        ).astype(float)
    )

    df["reward_difference_fcfs"] = (
        df["total_reward"]
        - df["fcfs_total_reward"]
    )

    df["additional_queue_delay"] = (
        df["total_queue_delay"]
        - df["lp_total_queue_delay"]
    )

    df["additional_urgent_delay"] = (
        df["total_urgent_delay"]
        - df["lp_total_urgent_delay"]
    )

    df["invalid_action_rate"] = (
        df["invalid_actions"]
        / df["decision_steps"]
    )

    df["unnecessary_idle_rate"] = (
        df["unnecessary_idle_steps"]
        / df["decision_steps"]
    )

    df["has_invalid_action"] = (
        df["invalid_actions"] > 0
    ).astype(float)

    df["has_unnecessary_idle"] = (
        df["unnecessary_idle_steps"] > 0
    ).astype(float)

    df["zero_urgent_delay"] = (
        df["total_urgent_delay"] == 0
    ).astype(float)

    df["completion_rate_gap"] = (
        df["landing_completion_rate"]
        - df["takeoff_completion_rate"]
    )

    df["absolute_completion_rate_gap"] = (
        df["completion_rate_gap"].abs()
    )

    return df


# ==================================================
# EXPERIMENTAL VALIDATION
# ==================================================

def validate_results(
    episodes,
    decisions,
    states,
    expected_episodes,
):

    assert len(episodes) == expected_episodes

    print("PASS: Expected evaluation episode count")

    assert (
        episodes["completed_landings"]
        + episodes["landing_queue_size"]
        == episodes["total_arrivals"]
    ).all()

    assert (
        episodes["completed_takeoffs"]
        + episodes["takeoff_queue_size"]
        == episodes["total_departures"]
    ).all()

    print("PASS: Aircraft conservation")

    reconstructed_reward = (
        2.0 * episodes["completed_operations"]
        - 0.1 * episodes["total_queue_delay"]
        - 0.5 * episodes["total_urgent_delay"]
        - episodes["invalid_actions"]
    )

    assert np.allclose(
        reconstructed_reward,
        episodes["total_reward"],
        atol=1e-6,
        rtol=0,
    )

    print("PASS: Reward consistency")

    lp = episodes[
        episodes["agent_type"]
        == "landing_priority"
    ]

    assert (
        lp["total_urgent_delay"] == 0
    ).all()

    assert (
        lp["invalid_actions"] == 0
    ).all()

    assert (
        lp["unnecessary_idle_steps"] == 0
    ).all()

    print("PASS: Optimal reference behavior")

    assert (
        episodes["optimality_gap"] >= 0
    ).all()

    print("PASS: Reward upper bound")

    for metric in [
        "completion_rate",
        "landing_completion_rate",
        "takeoff_completion_rate",
        "invalid_action_rate",
        "unnecessary_idle_rate",
        "unseen_state_rate",
    ]:

        assert (
            episodes[metric]
            .dropna()
            .between(0, 1)
            .all()
        )

    print("PASS: Derived rate validity")

    total_steps = (
        episodes["decision_steps"].sum()
    )

    all_decisions = decisions[
        decisions["condition"]
        == "all_states"
    ]

    assert (
        all_decisions["count"].sum()
        == total_steps
    )

    assert (
        states["count"].sum()
        == total_steps
    )

    print("PASS: Decision count conservation")

    assert (
        all_decisions["invalid_count"].sum()
        == episodes["invalid_actions"].sum()
    )

    assert (
        all_decisions[
            "unnecessary_idle_count"
        ].sum()
        == episodes[
            "unnecessary_idle_steps"
        ].sum()
    )

    print("PASS: Policy error consistency")

    assert (
        all_decisions["unseen_count"].sum()
        == episodes["unseen_state_steps"].sum()
    )

    print("PASS: Unseen-state count consistency")

    matched = episodes.groupby([
        "test_scenario",
        "run_id",
        "evaluation_seed",
    ])

    assert (
        matched["total_arrivals"]
        .nunique() == 1
    ).all()

    assert (
        matched["total_departures"]
        .nunique() == 1
    ).all()

    print("PASS: Matched stochastic traffic")

    print(
        "\nAll supplementary validation checks passed."
    )


# ==================================================
# COMPLETE EVALUATION PIPELINE
# ==================================================

def run_generalization(
    num_runs=3,
    evaluation_episodes=50,
    smoke=False,
):

    if not (
        1 <= num_runs
        <= len(EXPERIMENT_CONFIG.training_seeds)
    ):

        raise ValueError(
            "Invalid number of independent runs."
        )

    if not (
        1 <= evaluation_episodes
        <= EVALUATION_SEED_STRIDE
    ):

        raise ValueError(
            "Invalid evaluation episode count."
        )

    if smoke:

        scenarios = [
            "medium",
            "arrival_dominant_120",
        ]

        num_runs = 1
        evaluation_episodes = 2

        output_dir = (
            OUTPUT_DIR / "smoke"
        )

    else:

        scenarios = list(
            TEST_SCENARIOS.keys()
        )

        output_dir = OUTPUT_DIR

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    seeds = (
        EXPERIMENT_CONFIG.training_seeds[
            :num_runs
        ]
    )

    episode_frames = []
    decision_frames = []
    state_frames = []

    jobs = []

    for scenario in scenarios:

        for run_index, seed in enumerate(
            seeds
        ):

            run_id = run_index + 1

            # Evaluate each baseline only once
            # per matched test condition.

            for agent_type in BASELINES:

                jobs.append((
                    agent_type,
                    "medium",
                    scenario,
                    seed,
                    run_id,
                ))

            for training_traffic in (
                get_training_conditions(
                    scenario
                )
            ):

                for agent_type in RL_AGENTS:

                    jobs.append((
                        agent_type,
                        training_traffic,
                        scenario,
                        seed,
                        run_id,
                    ))

    expected_episodes = (
        len(jobs) * evaluation_episodes
    )

    print(
        f"Evaluation jobs: {len(jobs)}"
    )

    print(
        f"Evaluation episodes: "
        f"{expected_episodes}"
    )

    print(
        f"Environment interactions: "
        f"{expected_episodes * 200:,}"
    )

    start = perf_counter()

    for job_index, job in enumerate(
        jobs,
        start=1,
    ):

        (
            agent_type,
            training_traffic,
            scenario,
            seed,
            run_id,
        ) = job

        job_start = perf_counter()

        (
            episodes,
            decisions,
            states,
        ) = evaluate_policy(

            agent_type=agent_type,

            training_traffic=training_traffic,

            test_scenario=scenario,

            training_seed=seed,

            run_id=run_id,

            evaluation_episodes=
                evaluation_episodes,
        )

        episode_frames.append(episodes)
        decision_frames.append(decisions)
        state_frames.append(states)

        mean_reward = (
            episodes["total_reward"].mean()
        )

        elapsed = (
            perf_counter() - job_start
        )

        print(
            f"[{job_index}/{len(jobs)}] "
            f"{agent_type} | "
            f"Train: {training_traffic} | "
            f"Test: {scenario} | "
            f"Run: {run_id} | "
            f"Reward: {mean_reward:.3f} | "
            f"{elapsed:.2f}s",
            flush=True,
        )

    episodes = pd.concat(
        episode_frames,
        ignore_index=True,
    )

    decisions = pd.concat(
        decision_frames,
        ignore_index=True,
    )

    states = pd.concat(
        state_frames,
        ignore_index=True,
    )

    episodes = add_baseline_comparisons(
        episodes
    )

    validate_results(
        episodes,
        decisions,
        states,
        expected_episodes,
    )

    outputs = {
        "evaluation_results.csv":
            episodes,

        "decision_statistics.csv":
            decisions,

        "observed_state_actions.csv":
            states,
    }

    for filename, data in outputs.items():

        path = output_dir / filename

        data.to_csv(
            path,
            index=False,
        )

        print(
            f"Saved: {path} | "
            f"Rows: {len(data):,}"
        )

    runtime = (
        perf_counter() - start
    )

    print(
        f"\nTotal runtime: "
        f"{runtime / 60:.2f} minutes"
    )

    print(
        "Supplementary evaluation complete."
    )

    return (
        episodes,
        decisions,
        states,
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate frozen runway scheduling "
            "policies under unseen traffic."
        )
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    run_generalization(
        num_runs=args.runs,
        evaluation_episodes=args.episodes,
        smoke=args.smoke,
    )