from pathlib import Path

import numpy as np
import pandas as pd

from scipy import stats


EVALUATION_DIR = Path("results/evaluation")
OUTPUT_DIR = Path("results/advanced/tables")

TRAFFIC_ORDER = ["low", "medium", "heavy"]

AGENT_ORDER = [
    "FCFS",
    "Landing Priority",
    "Q-Learning",
    "DQN",
]

MATCH_KEYS = [
    "traffic",
    "run_id",
    "evaluation_seed",
]

TOLERANCE = 1e-6


def safe_divide(numerator, denominator):
    """
    Return NaN when a rate is undefined.
    """

    return numerator.div(
        denominator.replace(0, np.nan)
    )


def load_results():

    df = pd.read_csv(
        EVALUATION_DIR
        / "all_evaluation_results.csv"
    )

    assert len(df) == 1800

    matched = df.groupby(MATCH_KEYS)

    assert (matched.size() == 4).all()
    assert (matched["agent"].nunique() == 4).all()

    assert (
        matched["total_arrivals"].nunique() == 1
    ).all()

    assert (
        matched["total_departures"].nunique() == 1
    ).all()

    return df


# --------------------------------------------------
# DERIVED EPISODE-LEVEL METRICS
# --------------------------------------------------

def derive_metrics(df):

    df = df.copy()

    # Aircraft-specific completion rates.

    df["landing_completion_rate"] = safe_divide(
        df["completed_landings"],
        df["total_arrivals"],
    )

    df["takeoff_completion_rate"] = safe_divide(
        df["completed_takeoffs"],
        df["total_departures"],
    )

    # Signed and absolute service imbalances.

    df["completion_rate_gap"] = (
        df["landing_completion_rate"]
        - df["takeoff_completion_rate"]
    )

    df["absolute_completion_rate_gap"] = (
        df["completion_rate_gap"].abs()
    )

    df["waiting_time_gap"] = (
        df["average_takeoff_wait"]
        - df["average_landing_wait"]
    )

    df["absolute_waiting_time_gap"] = (
        df["waiting_time_gap"].abs()
    )

    # Waiting-time comparisons are undefined if
    # either aircraft category has no completions.

    missing_wait = (
        (df["completed_landings"] == 0)
        | (df["completed_takeoffs"] == 0)
    )

    df.loc[
        missing_wait,
        [
            "waiting_time_gap",
            "absolute_waiting_time_gap",
        ],
    ] = np.nan

    # Remaining queue composition.

    df["remaining_landings"] = (
        df["landing_queue_size"]
    )

    df["remaining_takeoffs"] = (
        df["takeoff_queue_size"]
    )

    df["urgent_delay_per_arrival"] = safe_divide(
        df["total_urgent_delay"],
        df["total_arrivals"],
    )

    df["urgent_landing_rate"] = safe_divide(
        df["urgent_landings"],
        df["completed_landings"],
    )

    # Episode-level reliability indicators.

    df["zero_urgent_delay"] = (
        df["total_urgent_delay"] == 0
    ).astype(float)

    df["has_invalid_action"] = (
        df["invalid_actions"] > 0
    ).astype(float)

    df["has_unnecessary_idle"] = (
        df["unnecessary_idle_steps"] > 0
    ).astype(float)

    df["has_remaining_urgent_arrivals"] = (
        df["urgent_waiting"] > 0
    ).astype(float)

    # Reward decomposition.

    df["completion_reward"] = (
        2.0 * df["completed_operations"]
    )

    df["queue_penalty"] = (
        -0.1 * df["total_queue_delay"]
    )

    df["urgency_penalty"] = (
        -0.5 * df["total_urgent_delay"]
    )

    df["invalid_action_penalty"] = (
        -1.0 * df["invalid_actions"]
    )

    reconstructed_reward = (
        df["completion_reward"]
        + df["queue_penalty"]
        + df["urgency_penalty"]
        + df["invalid_action_penalty"]
    )

    assert np.allclose(
        reconstructed_reward,
        df["total_reward"],
        atol=TOLERANCE,
        rtol=0,
    )

    # Matched baseline rewards.

    lp = df[
        df["agent"] == "Landing Priority"
    ][
        MATCH_KEYS + ["total_reward"]
    ].rename(
        columns={"total_reward": "optimal_reward"}
    )

    fcfs = df[
        df["agent"] == "FCFS"
    ][
        MATCH_KEYS + ["total_reward"]
    ].rename(
        columns={"total_reward": "fcfs_reward"}
    )

    df = df.merge(
        lp,
        on=MATCH_KEYS,
        validate="many_to_one",
    )

    df = df.merge(
        fcfs,
        on=MATCH_KEYS,
        validate="many_to_one",
    )

    df["optimality_gap"] = (
        df["optimal_reward"]
        - df["total_reward"]
    )

    assert (
        df["optimality_gap"] >= -TOLERANCE
    ).all()

    df["optimality_gap"] = (
        df["optimality_gap"].clip(lower=0)
    )

    df["optimal_episode"] = np.isclose(
        df["optimality_gap"],
        0,
        atol=TOLERANCE,
        rtol=0,
    ).astype(float)

    df["reward_difference_fcfs"] = (
        df["total_reward"]
        - df["fcfs_reward"]
    )

    df["reward_difference_lp"] = (
        df["total_reward"]
        - df["optimal_reward"]
    )

    df["fcfs_optimality_gap"] = (
        df["optimal_reward"]
        - df["fcfs_reward"]
    ).clip(lower=0)

    return df


# --------------------------------------------------
# RUN-LEVEL STATISTICAL SUMMARIES
# --------------------------------------------------

ADVANCED_METRICS = [
    "total_reward",
    "total_queue_delay",
    "total_urgent_delay",
    "average_landing_wait",
    "average_takeoff_wait",
    "max_wait",
    "throughput",
    "completion_rate",
    "invalid_actions",
    "unnecessary_idle_steps",
    "landing_completion_rate",
    "takeoff_completion_rate",
    "completion_rate_gap",
    "absolute_completion_rate_gap",
    "waiting_time_gap",
    "absolute_waiting_time_gap",
    "remaining_landings",
    "remaining_takeoffs",
    "urgent_waiting",
    "urgent_delay_per_arrival",
    "urgent_landing_rate",
    "zero_urgent_delay",
    "has_invalid_action",
    "has_unnecessary_idle",
    "has_remaining_urgent_arrivals",
    "completion_reward",
    "queue_penalty",
    "urgency_penalty",
    "invalid_action_penalty",
    "optimality_gap",
    "optimal_episode",
    "reward_difference_fcfs",
    "reward_difference_lp",
]


def confidence_interval(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(values)
    ]

    n = len(values)

    if n == 0:
        return np.nan, np.nan, np.nan, 0

    mean = values.mean()

    if n < 2:
        return mean, np.nan, np.nan, n

    std = values.std(ddof=1)

    half_width = (
        stats.t.ppf(0.975, df=n - 1)
        * std
        / np.sqrt(n)
    )

    return mean, std, half_width, n


def summarize_metrics(df):

    run_means = (
        df.groupby(
            ["traffic", "agent", "run_id"]
        )[ADVANCED_METRICS]
        .mean()
        .reset_index()
    )

    records = []

    for (traffic, agent), group in (
        run_means.groupby(["traffic", "agent"])
    ):

        for metric in ADVANCED_METRICS:

            mean, std, half_width, n = (
                confidence_interval(group[metric])
            )

            records.append({
                "traffic": traffic,
                "agent": agent,
                "metric": metric,
                "n_runs": n,
                "mean": mean,
                "std": std,
                "ci95_half_width": half_width,
                "ci95_lower": mean - half_width,
                "ci95_upper": mean + half_width,
            })

    summary = pd.DataFrame(records)

    return run_means, summary


# --------------------------------------------------
# DISTRIBUTION AND TAIL ANALYSIS
# --------------------------------------------------

def worst_fraction_mean(
    values,
    fraction=0.05,
    lower_is_worse=True,
):

    values = np.sort(
        np.asarray(values, dtype=float)
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return np.nan

    count = max(
        1,
        int(np.ceil(fraction * len(values))),
    )

    if lower_is_worse:
        return values[:count].mean()

    return values[-count:].mean()


def summarize_distributions(df):

    metrics = {
        "total_reward": True,
        "optimality_gap": False,
        "total_queue_delay": False,
        "total_urgent_delay": False,
        "average_landing_wait": False,
        "average_takeoff_wait": False,
        "max_wait": False,
        "remaining_aircraft": False,
    }

    records = []

    for (traffic, agent), group in (
        df.groupby(["traffic", "agent"])
    ):

        for metric, lower_is_worse in (
            metrics.items()
        ):

            values = group[metric].dropna()

            records.append({
                "traffic": traffic,
                "agent": agent,
                "metric": metric,
                "n_episodes": len(values),
                "mean": values.mean(),
                "std": values.std(ddof=1),
                "minimum": values.min(),
                "p05": values.quantile(0.05),
                "p25": values.quantile(0.25),
                "median": values.median(),
                "p75": values.quantile(0.75),
                "p95": values.quantile(0.95),
                "p99": values.quantile(0.99),
                "maximum": values.max(),
                "worst_5_percent_mean":
                    worst_fraction_mean(
                        values,
                        fraction=0.05,
                        lower_is_worse=lower_is_worse,
                    ),
            })

    return pd.DataFrame(records)


# --------------------------------------------------
# OPTIMALITY ANALYSIS
# --------------------------------------------------

def summarize_optimality(df):

    records = []

    for (traffic, agent), group in (
        df.groupby(["traffic", "agent"])
    ):

        mean_gap = group[
            "optimality_gap"
        ].mean()

        fcfs_gap = group[
            "fcfs_optimality_gap"
        ].mean()

        if fcfs_gap > TOLERANCE:

            gap_closed = (
                100.0
                * (1.0 - mean_gap / fcfs_gap)
            )

        else:

            gap_closed = np.nan

        records.append({
            "traffic": traffic,
            "agent": agent,
            "mean_optimality_gap": mean_gap,
            "median_optimality_gap":
                group["optimality_gap"].median(),
            "p95_optimality_gap":
                group["optimality_gap"].quantile(0.95),
            "maximum_optimality_gap":
                group["optimality_gap"].max(),
            "optimal_episode_count":
                int(group["optimal_episode"].sum()),
            "optimal_episode_percentage":
                100.0 * group["optimal_episode"].mean(),
            "fcfs_gap_closed_percentage":
                gap_closed,
        })

    return pd.DataFrame(records)


# --------------------------------------------------
# TRAINING EFFICIENCY
# --------------------------------------------------

def summarize_training():

    runs = pd.read_csv(
        EVALUATION_DIR / "training_runs.csv"
    )

    records = []

    for _, row in runs.iterrows():

        agent_type = row["agent_type"]
        traffic = row["traffic"]
        seed = int(row["training_seed"])

        path = Path("results/training") / (
            f"{agent_type}_{traffic}_seed{seed}.csv"
        )

        history = pd.read_csv(path)

        assert len(history) == int(
            row["training_episodes"]
        )

        first = history.head(100)
        last = history.tail(100)

        record = {
            "agent_type": agent_type,
            "traffic": traffic,
            "training_seed": seed,
            "training_episodes":
                row["training_episodes"],
            "training_steps":
                row["training_steps"],
            "runtime_seconds":
                row["runtime_seconds"],
            "first_100_mean_reward":
                first["total_reward"].mean(),
            "last_100_mean_reward":
                last["total_reward"].mean(),
            "reward_improvement": (
                last["total_reward"].mean()
                - first["total_reward"].mean()
            ),
            "last_100_reward_std":
                last["total_reward"].std(),
            "last_100_mean_queue_delay":
                last["total_queue_delay"].mean(),
            "last_100_mean_urgent_delay":
                last["total_urgent_delay"].mean(),
            "last_100_mean_invalid_actions":
                last["invalid_actions"].mean(),
            "final_epsilon":
                history["epsilon"].iloc[-1],
        }

        runtime = row["runtime_seconds"]

        record["interactions_per_second"] = (
            row["training_steps"] / runtime
            if pd.notna(runtime) and runtime > 0
            else np.nan
        )

        if "q_table_size" in history.columns:

            record["final_q_table_size"] = (
                history["q_table_size"].iloc[-1]
            )

        if "mean_loss" in history.columns:

            record["last_100_mean_loss"] = (
                last["mean_loss"].mean()
            )

        records.append(record)

    return pd.DataFrame(records)


# --------------------------------------------------
# MAIN ANALYSIS
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_results()
    df = derive_metrics(df)

    run_means, summary = summarize_metrics(df)

    distributions = summarize_distributions(df)

    optimality = summarize_optimality(df)

    training = summarize_training()

    outputs = {
        "episode_metrics.csv": df,
        "advanced_run_means.csv": run_means,
        "advanced_summary.csv": summary,
        "distribution_statistics.csv": distributions,
        "optimality_summary.csv": optimality,
        "training_efficiency.csv": training,
    }

    for filename, data in outputs.items():

        path = OUTPUT_DIR / filename

        data.to_csv(
            path,
            index=False,
        )

        print(f"Saved: {path}")

    print("\nOPTIMALITY ANALYSIS\n")

    print(
        optimality.round(4).to_string(index=False)
    )

    selected_metrics = [
        "landing_completion_rate",
        "takeoff_completion_rate",
        "absolute_completion_rate_gap",
        "absolute_waiting_time_gap",
        "remaining_landings",
        "remaining_takeoffs",
        "zero_urgent_delay",
        "has_invalid_action",
        "has_unnecessary_idle",
    ]

    print("\nSERVICE EQUITY AND RELIABILITY\n")

    table = summary[
        summary["metric"].isin(selected_metrics)
    ].pivot(
        index=["traffic", "agent"],
        columns="metric",
        values="mean",
    )

    print(table.round(4).to_string())

    print("\nAdvanced analysis complete.")


if __name__ == "__main__":

    main()