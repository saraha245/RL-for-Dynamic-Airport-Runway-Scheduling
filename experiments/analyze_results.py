from pathlib import Path

import numpy as np
import pandas as pd

from scipy import stats


OUTPUT_DIR = Path("results/evaluation")


METRICS = [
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


TRAFFIC_ORDER = [
    "low",
    "medium",
    "heavy",
]


AGENT_ORDER = [
    "FCFS",
    "Landing Priority",
    "Q-Learning",
    "DQN",
]


def confidence_interval(values):
    """
    Calculate the sample mean, sample standard
    deviation, and 95% Student's t confidence
    interval half-width.
    """

    values = np.asarray(
        values,
        dtype=float,
    )

    n = len(values)

    if n == 0:
        return np.nan, np.nan, np.nan

    mean = float(np.mean(values))

    if n < 2:
        return mean, np.nan, np.nan

    std = float(
        np.std(
            values,
            ddof=1,
        )
    )

    standard_error = (
        std / np.sqrt(n)
    )

    critical_value = stats.t.ppf(
        0.975,
        df=n - 1,
    )

    half_width = float(
        critical_value
        * standard_error
    )

    return mean, std, half_width


def summarize_results(df):
    """
    Aggregate episode-level results into independent
    run-level means, then calculate statistics
    across runs.
    """

    run_means = (
        df.groupby([
            "traffic",
            "agent",
            "run_id",
        ])[METRICS]
        .mean()
        .reset_index()
    )

    records = []

    for traffic in TRAFFIC_ORDER:

        for agent in AGENT_ORDER:

            subset = run_means[
                (run_means["traffic"] == traffic)
                & (run_means["agent"] == agent)
            ]

            if subset.empty:
                continue

            for metric in METRICS:

                values = subset[
                    metric
                ].to_numpy()

                mean, std, half_width = (
                    confidence_interval(values)
                )

                records.append({
                    "traffic": traffic,
                    "agent": agent,
                    "metric": metric,
                    "n_runs": len(values),
                    "mean": mean,
                    "std": std,

                    "ci95_half_width": (
                        half_width
                    ),

                    "ci95_lower": (
                        mean - half_width
                    ),

                    "ci95_upper": (
                        mean + half_width
                    ),
                })

    summary = pd.DataFrame(records)

    return run_means, summary


def paired_comparisons(run_means):
    """
    Compare RL agents against deterministic baselines
    using matched run-level means.

    Differences are calculated as:
        RL agent - baseline
    """

    comparison_metrics = [
        "total_reward",
        "total_queue_delay",
        "total_urgent_delay",
        "average_landing_wait",
        "average_takeoff_wait",
    ]

    rl_agents = [
        "Q-Learning",
        "DQN",
    ]

    baselines = [
        "FCFS",
        "Landing Priority",
    ]

    records = []

    for traffic in TRAFFIC_ORDER:

        traffic_data = run_means[
            run_means["traffic"] == traffic
        ]

        for metric in comparison_metrics:

            pivot = traffic_data.pivot(
                index="run_id",
                columns="agent",
                values=metric,
            )

            for agent in rl_agents:

                for baseline in baselines:

                    if (
                        agent not in pivot.columns
                        or baseline not in pivot.columns
                    ):
                        continue

                    matched = pivot[
                        [agent, baseline]
                    ].dropna()

                    differences = (
                        matched[agent]
                        - matched[baseline]
                    ).to_numpy(
                        dtype=float,
                        copy=True,
                    )

                    n = len(differences)

                    if n == 0:
                        continue

                    # Remove negligible floating-point
                    # differences from equivalent results.
                    differences[
                        np.isclose(
                            differences,
                            0.0,
                            atol=1e-9,
                            rtol=0.0,
                        )
                    ] = 0.0

                    mean, std, half_width = (
                        confidence_interval(
                            differences
                        )
                    )

                    if n < 2:

                        p_value = np.nan

                    elif np.all(
                        differences == 0.0
                    ):

                        # Identical observed results.
                        p_value = 1.0

                    elif np.isclose(
                        std,
                        0.0,
                        atol=1e-12,
                        rtol=0.0,
                    ):

                        # A conventional t-test is
                        # undefined with zero variance.
                        p_value = np.nan

                    else:

                        test = stats.ttest_1samp(
                            differences,
                            popmean=0.0,
                        )

                        p_value = float(
                            test.pvalue
                        )

                    records.append({
                        "traffic": traffic,
                        "agent": agent,
                        "baseline": baseline,
                        "metric": metric,
                        "n_pairs": n,

                        "mean_difference": mean,

                        "std_difference": std,

                        "ci95_lower": (
                            mean - half_width
                        ),

                        "ci95_upper": (
                            mean + half_width
                        ),

                        "p_value": p_value,
                    })

    return pd.DataFrame(records)


def print_summary(summary, comparisons):
    """
    Print the principal experimental findings.
    """

    print("\n" + "=" * 70)
    print("FINAL PERFORMANCE SUMMARY")
    print("=" * 70)

    display_metrics = [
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

    for traffic in TRAFFIC_ORDER:

        subset = summary[
            summary["traffic"] == traffic
        ]

        if subset.empty:
            continue

        table = subset.pivot(
            index="agent",
            columns="metric",
            values="mean",
        )

        table = table.reindex(
            index=AGENT_ORDER,
            columns=display_metrics,
        )

        print(
            f"\n{traffic.upper()} TRAFFIC\n"
        )

        print(
            table.round(3).to_string()
        )

    print("\n" + "=" * 70)
    print("REWARD WITH 95% CONFIDENCE INTERVALS")
    print("=" * 70)

    reward_summary = summary[
        summary["metric"] == "total_reward"
    ][[
        "traffic",
        "agent",
        "n_runs",
        "mean",
        "std",
        "ci95_half_width",
        "ci95_lower",
        "ci95_upper",
    ]]

    print(
        reward_summary.round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("PAIRED REWARD COMPARISONS")
    print("=" * 70)

    reward_comparisons = comparisons[
        comparisons["metric"] == "total_reward"
    ]

    print(
        reward_comparisons.round(4)
        .to_string(index=False)
    )


def analyze_results():
    """
    Load final evaluation data, compute statistics,
    and save analysis outputs.
    """

    input_path = (
        OUTPUT_DIR
        / "all_evaluation_results.csv"
    )

    if not input_path.exists():
        raise FileNotFoundError(
            "Evaluation results not found. "
            "Run experiments.run_experiments first."
        )

    df = pd.read_csv(input_path)

    if df.empty:
        raise ValueError(
            "Evaluation dataset is empty."
        )

    print(
        f"Loaded {len(df)} evaluation episodes."
    )

    run_means, summary = summarize_results(df)

    comparisons = paired_comparisons(
        run_means
    )

    run_means.to_csv(
        OUTPUT_DIR / "run_means.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "summary_statistics.csv",
        index=False,
    )

    comparisons.to_csv(
        OUTPUT_DIR / "paired_comparisons.csv",
        index=False,
    )

    print_summary(
        summary,
        comparisons,
    )

    print("\nAnalysis files saved:")

    print(
        OUTPUT_DIR / "run_means.csv"
    )

    print(
        OUTPUT_DIR / "summary_statistics.csv"
    )

    print(
        OUTPUT_DIR / "paired_comparisons.csv"
    )

    return run_means, summary, comparisons


if __name__ == "__main__":
    analyze_results()