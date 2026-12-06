from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.ticker import PercentFormatter
from scipy import stats

from experiments.plot_advanced_results import (
    configure_style,
    COLORS,
    MARKERS,
    AGENT_ORDER,
    TRAFFIC_ORDER,
)


TABLE_DIR = Path("results/advanced/tables")
EVALUATION_DIR = Path("results/evaluation")
TRAINING_DIR = Path("results/training")

FIGURE_DIR = Path(
    "results/advanced/publication_figures"
)

RL_AGENTS = [
    "Q-Learning",
    "DQN",
]

DETAIL_AGENTS = [
    "Landing Priority",
    "Q-Learning",
    "DQN",
]

SHORT_NAMES = {
    "FCFS": "FCFS",
    "Landing Priority": "LP",
    "Q-Learning": "QL",
    "DQN": "DQN",
}


def save_figure(fig, filename):

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for extension in ["png", "pdf"]:

        path = FIGURE_DIR / (
            f"{filename}.{extension}"
        )

        fig.savefig(
            path,
            bbox_inches="tight",
            dpi=300,
            facecolor="white",
        )

        print(f"Saved: {path}")

    plt.close(fig)


def panel_label(ax, label):

    ax.text(
        0.0,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="bottom",
    )


def mean_ci(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(values)
    ]

    n = len(values)

    if n == 0:
        return np.nan, np.nan

    mean = values.mean()

    if n < 2:
        return mean, np.nan

    half_width = (
        stats.t.ppf(0.975, n - 1)
        * values.std(ddof=1)
        / np.sqrt(n)
    )

    return mean, half_width


# ==================================================
# 1. HEAVY-TRAFFIC REWARD DETAIL
# ==================================================

def plot_heavy_reward_detail(
    summary,
    run_means,
):

    metric = "total_reward"

    subset = summary[
        (summary["traffic"] == "heavy")
        & (summary["metric"] == metric)
    ].set_index("agent")

    fig, ax = plt.subplots(
        figsize=(6.8, 3.3)
    )

    for i, agent in enumerate(
        DETAIL_AGENTS
    ):

        row = subset.loc[agent]

        values = run_means[
            (run_means["traffic"] == "heavy")
            & (run_means["agent"] == agent)
        ][metric]

        ax.scatter(
            values,
            np.full(len(values), i),
            color=COLORS[agent],
            alpha=0.35,
            s=24,
            zorder=2,
        )

        ax.errorbar(
            row["mean"],
            i,
            xerr=row["ci95_half_width"],
            fmt=MARKERS[agent],
            color=COLORS[agent],
            markeredgecolor="black",
            markeredgewidth=0.5,
            markersize=8,
            capsize=5,
            linewidth=1.8,
            zorder=3,
        )

    ax.set_yticks(
        range(len(DETAIL_AGENTS))
    )

    ax.set_yticklabels(DETAIL_AGENTS)

    ax.invert_yaxis()

    ax.axvline(
        0,
        color="black",
        linestyle=":",
        linewidth=0.8,
    )

    ax.set_xlabel(
        "Cumulative episode reward"
    )

    ax.set_title(
        "Heavy traffic: near-optimal policies"
    )

    ax.grid(axis="y", visible=False)
    ax.margins(x=0.15, y=0.25)

    fig.tight_layout()

    save_figure(
        fig,
        "heavy_reward_detail",
    )


# ==================================================
# 2. HEAVY-TRAFFIC PAIRED REWARD DIFFERENCES
# ==================================================

def plot_heavy_paired_differences(
    comparisons,
):

    df = comparisons[
        (comparisons["traffic"] == "heavy")
        & (comparisons["metric"] == "total_reward")
    ]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(9, 3.4),
        sharey=True,
    )

    for j, baseline in enumerate(
        ["FCFS", "Landing Priority"]
    ):

        ax = axes[j]

        for i, agent in enumerate(
            RL_AGENTS
        ):

            row = df[
                (df["agent"] == agent)
                & (df["baseline"] == baseline)
            ].iloc[0]

            mean = row["mean_difference"]

            error = np.array([
                [
                    max(
                        0,
                        mean - row["ci95_lower"],
                    )
                ],
                [
                    max(
                        0,
                        row["ci95_upper"] - mean,
                    )
                ],
            ])

            ax.errorbar(
                mean,
                i,
                xerr=error,
                fmt=MARKERS[agent],
                color=COLORS[agent],
                markersize=8,
                capsize=5,
                linewidth=1.8,
            )

        ax.axvline(
            0,
            color="black",
            linestyle="--",
            linewidth=0.9,
        )

        ax.set_yticks(range(2))
        ax.set_yticklabels(RL_AGENTS)

        ax.set_title(
            f"Relative to {baseline}"
        )

        ax.set_xlabel(
            "RL reward minus baseline"
        )

        ax.grid(axis="y", visible=False)

        ax.margins(x=0.15, y=0.35)

        panel_label(
            ax,
            f"({chr(97 + j)})",
        )

    axes[0].invert_yaxis()

    fig.tight_layout()

    save_figure(
        fig,
        "heavy_paired_differences",
    )


# ==================================================
# 3. HEAVY-TRAFFIC OPTIMALITY GAP
# ==================================================

def plot_heavy_optimality_gap(df):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(9.5, 3.8),
    )

    ax = axes[0]

    for i, agent in enumerate(
        DETAIL_AGENTS
    ):

        subset = df[
            (df["traffic"] == "heavy")
            & (df["agent"] == agent)
        ]

        run_values = (
            subset.groupby("run_id")[
                "optimality_gap"
            ].mean()
        )

        mean, error = mean_ci(run_values)

        ax.scatter(
            run_values,
            np.full(len(run_values), i),
            color=COLORS[agent],
            alpha=0.35,
            s=25,
        )

        ax.errorbar(
            mean,
            i,
            xerr=error,
            fmt=MARKERS[agent],
            color=COLORS[agent],
            markersize=7,
            capsize=4,
            linewidth=1.7,
        )

    ax.set_yticks(range(3))
    ax.set_yticklabels(DETAIL_AGENTS)

    ax.invert_yaxis()

    ax.axvline(
        0,
        color="black",
        linestyle=":",
        linewidth=0.8,
    )

    ax.set_xlabel(
        "Mean reward optimality gap"
    )

    ax.set_title(
        "Run-level estimates"
    )

    ax.grid(axis="y", visible=False)
    ax.margins(y=0.25)

    panel_label(ax, "(a)")

    ax = axes[1]

    for i, agent in enumerate(
        RL_AGENTS
    ):

        values = df[
            (df["traffic"] == "heavy")
            & (df["agent"] == agent)
        ]["optimality_gap"]

        median = values.median()
        p95 = values.quantile(0.95)
        maximum = values.max()

        ax.hlines(
            i,
            0,
            maximum,
            color=COLORS[agent],
            alpha=0.4,
            linewidth=1.5,
        )

        ax.hlines(
            i,
            0,
            p95,
            color=COLORS[agent],
            linewidth=6,
        )

        ax.scatter(
            median,
            i,
            marker=MARKERS[agent],
            color=COLORS[agent],
            edgecolor="black",
            s=65,
            zorder=4,
        )

        ax.scatter(
            maximum,
            i,
            marker="|",
            color=COLORS[agent],
            s=100,
        )

    ax.set_yticks(range(2))
    ax.set_yticklabels(RL_AGENTS)

    ax.invert_yaxis()

    ax.set_xlim(left=0)

    ax.set_xlabel(
        "Episode reward optimality gap"
    )

    ax.set_title(
        "Median, 95th percentile and maximum"
    )

    ax.grid(axis="y", visible=False)
    ax.margins(y=0.35)

    panel_label(ax, "(b)")

    fig.tight_layout()

    save_figure(
        fig,
        "heavy_optimality_gap_detail",
    )


# ==================================================
# 4. OPTIMALITY GAP TAIL PROBABILITY
# ==================================================

def plot_optimality_gap_ccdf(df):

    fig, ax = plt.subplots(
        figsize=(6.5, 4.2)
    )

    heavy = df[
        (df["traffic"] == "heavy")
        & (df["agent"].isin(RL_AGENTS))
    ]

    maximum = heavy[
        "optimality_gap"
    ].max()

    thresholds = np.linspace(
        0,
        maximum * 1.05,
        500,
    )

    for agent in RL_AGENTS:

        values = heavy[
            heavy["agent"] == agent
        ]["optimality_gap"].to_numpy()

        probabilities = np.array([
            np.mean(values > threshold)
            for threshold in thresholds
        ])

        ax.step(
            thresholds,
            probabilities,
            where="post",
            color=COLORS[agent],
            linewidth=2,
            label=agent,
            linestyle=(
                "-"
                if agent == "Q-Learning"
                else "--"
            ),
        )

    for threshold in [25, 50, 100]:

        ax.axvline(
            threshold,
            color="gray",
            linestyle=":",
            linewidth=0.8,
            alpha=0.6,
        )

    ax.set_xlabel(
        "Reward optimality gap threshold"
    )

    ax.set_ylabel(
        "Probability of exceeding threshold"
    )

    ax.set_ylim(0, 1.03)
    ax.set_xlim(left=0)

    ax.yaxis.set_major_formatter(
        PercentFormatter(1)
    )

    ax.set_title(
        "Heavy traffic: optimality gap tail risk"
    )

    ax.legend(frameon=False)

    fig.tight_layout()

    save_figure(
        fig,
        "heavy_optimality_gap_ccdf",
    )


# ==================================================
# 5. RELATIVE REWARD DECOMPOSITION
# ==================================================

def plot_relative_reward_decomposition(df):

    components = [
        "completion_reward",
        "queue_penalty",
        "urgency_penalty",
        "invalid_action_penalty",
        "total_reward",
    ]

    labels = [
        "Completion reward",
        "Queue penalty",
        "Urgency penalty",
        "Invalid-action penalty",
        "Net reward",
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(11, 4.1),
        sharey=True,
    )

    for j, traffic in enumerate(
        TRAFFIC_ORDER
    ):

        ax = axes[j]

        means = (
            df[df["traffic"] == traffic]
            .groupby("agent")[components]
            .mean()
        )

        baseline = means.loc[
            "Landing Priority"
        ]

        y = np.arange(len(components))

        for i, agent in enumerate(
            RL_AGENTS
        ):

            difference = (
                means.loc[agent] - baseline
            )

            offset = (
                -0.17 if i == 0 else 0.17
            )

            ax.barh(
                y + offset,
                difference.to_numpy(),
                height=0.30,
                color=COLORS[agent],
                label=agent,
            )

        ax.axvline(
            0,
            color="black",
            linewidth=0.9,
        )

        ax.set_yticks(y)
        ax.set_yticklabels(labels)

        ax.set_title(
            f"{traffic.capitalize()} traffic"
        )

        ax.set_xlabel(
            "Difference from LP"
        )

        ax.grid(axis="y", visible=False)

        ax.margins(x=0.15)

        panel_label(
            ax,
            f"({chr(97 + j)})",
        )

    axes[0].invert_yaxis()

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.90]
    )

    save_figure(
        fig,
        "relative_reward_decomposition",
    )


# ==================================================
# 6. PAIRED QUEUE DELAY DIFFERENCES
# ==================================================

def plot_paired_queue_delay(df):

    metric = "total_queue_delay"

    keys = [
        "traffic",
        "run_id",
        "evaluation_seed",
    ]

    baseline = df[
        df["agent"] == "Landing Priority"
    ][keys + [metric]].rename(
        columns={
            metric: "baseline_queue_delay"
        }
    )

    matched = df.merge(
        baseline,
        on=keys,
        validate="many_to_one",
    )

    matched["delay_difference"] = (
        matched[metric]
        - matched["baseline_queue_delay"]
    )

    matched.loc[
        np.isclose(
            matched["delay_difference"],
            0.0,
            atol=1e-9,
            rtol=0,
        ),
        "delay_difference",
    ] = 0.0

    run_means = (
        matched.groupby(
            ["traffic", "agent", "run_id"]
        )["delay_difference"]
        .mean()
        .reset_index()
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(10, 3.4),
        sharey=True,
    )

    for j, traffic in enumerate(
        TRAFFIC_ORDER
    ):

        ax = axes[j]

        for i, agent in enumerate(
            RL_AGENTS
        ):

            values = run_means[
                (run_means["traffic"] == traffic)
                & (run_means["agent"] == agent)
            ]["delay_difference"]

            mean, error = mean_ci(values)

            ax.errorbar(
                mean,
                i,
                xerr=error,
                fmt=MARKERS[agent],
                color=COLORS[agent],
                markersize=7,
                capsize=4,
                linewidth=1.6,
            )

        ax.axvline(
            0,
            color="black",
            linestyle="--",
            linewidth=0.8,
        )

        ax.set_yticks(range(2))
        ax.set_yticklabels(RL_AGENTS)

        ax.set_title(
            f"{traffic.capitalize()} traffic"
        )

        ax.set_xlabel(
            "Additional delay (aircraft-min)"
        )

        ax.grid(axis="y", visible=False)
        ax.margins(x=0.15, y=0.35)

        if traffic == "medium":
            ax.set_xlim(-1, 1)
            ax.set_xticks([-1, 0, 1])

        panel_label(
            ax,
            f"({chr(97 + j)})",
        )

    axes[0].invert_yaxis()

    fig.tight_layout()

    save_figure(
        fig,
        "paired_queue_delay_differences",
    )


# ==================================================
# 7. HEAVY-TRAFFIC URGENT DELAY DETAIL
# ==================================================

def plot_heavy_urgent_delay(
    df,
    summary,
):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(9.5, 3.8),
    )

    metric = "total_urgent_delay"

    subset = summary[
        (summary["traffic"] == "heavy")
        & (summary["metric"] == metric)
    ].set_index("agent")

    ax = axes[0]

    for i, agent in enumerate(
        DETAIL_AGENTS
    ):

        row = subset.loc[agent]

        ax.errorbar(
            row["mean"],
            i,
            xerr=row["ci95_half_width"],
            fmt=MARKERS[agent],
            color=COLORS[agent],
            markersize=7,
            capsize=4,
            linewidth=1.6,
        )

    ax.set_yticks(range(3))
    ax.set_yticklabels(DETAIL_AGENTS)

    ax.invert_yaxis()

    ax.axvline(
        0,
        color="black",
        linestyle=":",
        linewidth=0.8,
    )

    ax.set_xlabel(
        "Urgent delay (aircraft-min)"
    )

    ax.set_title(
        "Mean urgent delay"
    )

    ax.grid(axis="y", visible=False)
    ax.margins(y=0.25)

    panel_label(ax, "(a)")

    ax = axes[1]

    for agent in DETAIL_AGENTS:

        values = np.sort(
            df[
                (df["traffic"] == "heavy")
                & (df["agent"] == agent)
            ][metric].to_numpy()
        )

        probabilities = (
            np.arange(1, len(values) + 1)
            / len(values)
        )

        ax.step(
            np.r_[0, values],
            np.r_[0, probabilities],
            where="post",
            color=COLORS[agent],
            linewidth=1.8,
            label=agent,
            linestyle={
                "Landing Priority": ":",
                "Q-Learning": "-",
                "DQN": "--",
            }[agent],
        )

    ax.set_xlabel(
        "Urgent delay (aircraft-min)"
    )

    ax.set_ylabel(
        "Cumulative probability"
    )

    ax.set_title(
        "Episode-level distribution"
    )

    ax.set_ylim(0, 1.03)
    ax.set_xlim(left=0)

    ax.yaxis.set_major_formatter(
        PercentFormatter(1)
    )

    ax.legend(frameon=False)

    panel_label(ax, "(b)")

    fig.tight_layout()

    save_figure(
        fig,
        "heavy_urgent_delay_detail",
    )


# ==================================================
# SHARED TRAINING DATA LOADER
# ==================================================

def load_training_histories():

    runs = pd.read_csv(
        EVALUATION_DIR / "training_runs.csv"
    )

    histories = {}

    for _, row in runs.iterrows():

        agent_type = row["agent_type"]
        traffic = row["traffic"]
        seed = int(row["training_seed"])

        path = TRAINING_DIR / (
            f"{agent_type}_{traffic}"
            f"_seed{seed}.csv"
        )

        history = (
            pd.read_csv(path)
            .sort_values("episode")
        )

        assert len(history) == int(
            row["training_episodes"]
        )

        histories[
            (agent_type, traffic, seed)
        ] = history

    return histories


# ==================================================
# 8. LATE-STAGE TRAINING STABILITY
# ==================================================

def plot_training_late_stage(
    histories,
    rolling_window=100,
):

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(11, 6.2),
    )

    for i, (agent_type, agent) in enumerate([
        ("q_learning", "Q-Learning"),
        ("dqn", "DQN"),
    ]):

        for j, traffic in enumerate(
            TRAFFIC_ORDER
        ):

            ax = axes[i, j]

            curves = []

            for key, history in (
                histories.items()
            ):

                if key[:2] != (
                    agent_type,
                    traffic,
                ):
                    continue

                reward = (
                    history["total_reward"]
                    .rolling(
                        rolling_window,
                        min_periods=1,
                    )
                    .mean()
                    .to_numpy()
                )

                curves.append(reward)

            curves = np.stack(curves)

            start = len(curves[0]) // 2

            curves = curves[:, start:]

            interactions = (
                np.arange(
                    start + 1,
                    start + 1 + curves.shape[1],
                )
                * 200
                / 1000
            )

            for curve in curves:

                ax.plot(
                    interactions,
                    curve,
                    color=COLORS[agent],
                    alpha=0.25,
                    linewidth=0.9,
                )

            mean = curves.mean(axis=0)

            ax.plot(
                interactions,
                mean,
                color=COLORS[agent],
                linewidth=2,
            )

            n = len(curves)

            if n > 1:

                error = (
                    stats.t.ppf(0.975, n - 1)
                    * curves.std(axis=0, ddof=1)
                    / np.sqrt(n)
                )

                ax.fill_between(
                    interactions,
                    mean - error,
                    mean + error,
                    color=COLORS[agent],
                    alpha=0.12,
                )

            ax.set_title(
                f"{agent}: {traffic}"
            )

            ax.set_xlabel(
                "Interactions (thousands)"
            )

            if j == 0:

                ax.set_ylabel(
                    "Training episode reward"
                )

            panel_label(
                ax,
                f"({chr(97 + i * 3 + j)})",
            )

    fig.tight_layout()

    save_figure(
        fig,
        "training_late_stage",
    )


# ==================================================
# 9. EXPLORATION SCHEDULE
# ==================================================

def plot_exploration_schedule(histories):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(9.5, 3.6),
    )

    for j, common_budget in enumerate(
        [False, True]
    ):

        ax = axes[j]

        for agent_type, agent in [
            ("q_learning", "Q-Learning"),
            ("dqn", "DQN"),
        ]:

            selected = [
                history
                for key, history in histories.items()
                if key[0] == agent_type
            ]

            curves = np.stack([
                history["epsilon"].to_numpy()
                for history in selected
            ])

            # Exploration schedules should be
            # identical within each algorithm.

            assert np.allclose(
                curves,
                curves[0],
            )

            epsilon = curves[0]

            if common_budget:

                epsilon = epsilon[:500]

            interactions = (
                np.arange(len(epsilon))
                * 200
                / 1000
            )

            ax.plot(
                interactions,
                epsilon,
                color=COLORS[agent],
                linewidth=2,
                label=agent,
            )

        ax.axhline(
            0.05,
            color="gray",
            linestyle=":",
            linewidth=0.9,
            label="Minimum epsilon",
        )

        ax.set_title(
            "Shared interaction budget"
            if common_budget
            else "Full training budget"
        )

        ax.set_xlabel(
            "Interactions (thousands)"
        )

        ax.set_ylabel("Exploration rate")

        ax.set_ylim(0, 1.03)

        panel_label(
            ax,
            f"({chr(97 + j)})",
        )

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.89]
    )

    save_figure(
        fig,
        "exploration_schedule",
    )


# ==================================================
# 10. EPISODE-LEVEL POLICY RELIABILITY
# ==================================================

def plot_policy_error_frequency(summary):

    metrics = [
        (
            "has_invalid_action",
            "At least one invalid action",
        ),
        (
            "has_unnecessary_idle",
            "At least one unnecessary idle",
        ),
        (
            "zero_urgent_delay",
            "Zero urgent delay",
        ),
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(11, 4.1),
        sharey=True,
    )

    x = np.arange(len(AGENT_ORDER))

    for j, (metric, title) in enumerate(
        metrics
    ):

        ax = axes[j]

        for i, traffic in enumerate(
            TRAFFIC_ORDER
        ):

            subset = (
                summary[
                    (summary["traffic"] == traffic)
                    & (summary["metric"] == metric)
                ]
                .set_index("agent")
                .reindex(AGENT_ORDER)
            )

            offset = (i - 1) * 0.25

            ax.bar(
                x + offset,
                subset["mean"],
                width=0.23,
                label=traffic.capitalize(),
                color=[
                    "#94a3b8",
                    "#60a5fa",
                    "#d97706",
                ][i],
                edgecolor="black",
                linewidth=0.4,
                hatch=[
                    "",
                    "//",
                    "..",
                ][i],
            )

        ax.set_xticks(x)

        ax.set_xticklabels([
            SHORT_NAMES[agent]
            for agent in AGENT_ORDER
        ])

        ax.set_title(title)

        ax.set_ylim(0, 1.05)

        ax.yaxis.set_major_formatter(
            PercentFormatter(1)
        )

        ax.grid(axis="x", visible=False)

        panel_label(
            ax,
            f"({chr(97 + j)})",
        )

    axes[0].set_ylabel(
        "Percentage of evaluation episodes"
    )

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.89]
    )

    save_figure(
        fig,
        "policy_error_frequency",
    )


# ==================================================
# ADDITIONAL REPORT-READY TAIL STATISTICS
# ==================================================

def save_tail_probabilities(df):

    records = []

    heavy = df[
        df["traffic"] == "heavy"
    ]

    for agent in AGENT_ORDER:

        values = heavy[
            heavy["agent"] == agent
        ]["optimality_gap"]

        for threshold in [
            5, 10, 25, 50, 75, 100
        ]:

            count = int(
                (values > threshold).sum()
            )

            records.append({
                "agent": agent,
                "threshold": threshold,
                "n_episodes": len(values),
                "exceedance_count": count,
                "exceedance_probability":
                    count / len(values),
            })

    result = pd.DataFrame(records)

    path = TABLE_DIR / (
        "optimality_gap_tail_probabilities.csv"
    )

    result.to_csv(
        path,
        index=False,
    )

    print(f"Saved: {path}")

    print("\nHEAVY-TRAFFIC TAIL PROBABILITIES\n")

    table = result.pivot(
        index="agent",
        columns="threshold",
        values="exceedance_probability",
    ).reindex(AGENT_ORDER)

    print(
        (100 * table).round(2).to_string()
    )


# ==================================================
# MAIN PIPELINE
# ==================================================

def main():

    configure_style()

    df = pd.read_csv(
        TABLE_DIR / "episode_metrics.csv"
    )

    summary = pd.read_csv(
        TABLE_DIR / "advanced_summary.csv"
    )

    run_means = pd.read_csv(
        TABLE_DIR / "advanced_run_means.csv"
    )

    comparisons = pd.read_csv(
        EVALUATION_DIR
        / "paired_comparisons.csv"
    )

    assert len(df) == 1800
    assert len(run_means) == 36
    assert len(summary) == 396

    histories = load_training_histories()

    assert len(histories) == 18

    plot_heavy_reward_detail(
        summary,
        run_means,
    )

    plot_heavy_paired_differences(
        comparisons,
    )

    plot_heavy_optimality_gap(df)

    plot_optimality_gap_ccdf(df)

    plot_relative_reward_decomposition(df)

    plot_paired_queue_delay(df)

    plot_heavy_urgent_delay(
        df,
        summary,
    )

    plot_training_late_stage(histories)

    plot_exploration_schedule(histories)

    plot_policy_error_frequency(summary)

    save_tail_probabilities(df)

    print(
        "\nPublication figures generated successfully."
    )


if __name__ == "__main__":

    main()