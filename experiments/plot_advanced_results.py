from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.ticker import PercentFormatter
from scipy import stats


TABLE_DIR = Path("results/advanced/tables")
FIGURE_DIR = Path("results/advanced/figures")
EVALUATION_DIR = Path("results/evaluation")
TRAINING_DIR = Path("results/training")
TUNING_DIR = Path("results/tuning")

TRAFFIC_ORDER = ["low", "medium", "heavy"]

AGENT_ORDER = [
    "FCFS",
    "Landing Priority",
    "Q-Learning",
    "DQN",
]

SHORT_NAMES = [
    "FCFS",
    "LP",
    "QL",
    "DQN",
]

COLORS = {
    "FCFS": "#64748b",
    "Landing Priority": "#d97706",
    "Q-Learning": "#2563eb",
    "DQN": "#059669",
}

MARKERS = {
    "FCFS": "o",
    "Landing Priority": "s",
    "Q-Learning": "^",
    "DQN": "D",
}


def configure_style():

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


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


def shared_legend(fig, ax, columns=4):

    handles, labels = (
        ax.get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=columns,
        frameon=False,
    )


# --------------------------------------------------
# FIGURE 1: SCENARIO-SPECIFIC PERFORMANCE
# --------------------------------------------------

def plot_scenario_comparison(
    summary,
    metric,
    xlabel,
    filename,
    zero_reference=False,
):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(11, 3.6),
        sharex=False,
        sharey=True,
    )

    for ax, traffic in zip(
        axes,
        TRAFFIC_ORDER,
    ):

        subset = summary[
            (summary["traffic"] == traffic)
            & (summary["metric"] == metric)
        ].set_index("agent")

        for i, agent in enumerate(AGENT_ORDER):

            row = subset.loc[agent]

            ax.errorbar(
                row["mean"],
                i,
                xerr=row["ci95_half_width"],
                fmt=MARKERS[agent],
                color=COLORS[agent],
                markersize=6,
                capsize=4,
                linewidth=1.5,
            )

        ax.set_title(
            f"{traffic.capitalize()} traffic"
        )

        ax.set_yticks(
            range(len(AGENT_ORDER))
        )

        ax.set_yticklabels(AGENT_ORDER)

        ax.set_xlabel(xlabel)

        ax.grid(
            axis="y",
            visible=False,
        )

        if zero_reference:

            ax.axvline(
                0,
                color="black",
                linestyle=":",
                linewidth=1,
            )

        ax.margins(x=0.15)

    axes[0].invert_yaxis()

    fig.tight_layout()

    save_figure(fig, filename)


# --------------------------------------------------
# FIGURE 2: PAIRED REWARD DIFFERENCES
# --------------------------------------------------

def plot_paired_comparisons():

    df = pd.read_csv(
        EVALUATION_DIR / "paired_comparisons.csv"
    )

    df = df[
        df["metric"] == "total_reward"
    ]

    comparisons = [
        ("Q-Learning", "FCFS"),
        ("DQN", "FCFS"),
        ("Q-Learning", "Landing Priority"),
        ("DQN", "Landing Priority"),
    ]

    labels = [
        "QL vs. FCFS",
        "DQN vs. FCFS",
        "QL vs. LP",
        "DQN vs. LP",
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(11, 3.6),
        sharey=True,
    )

    for ax, traffic in zip(
        axes,
        TRAFFIC_ORDER,
    ):

        for i, (agent, baseline) in enumerate(
            comparisons
        ):

            row = df[
                (df["traffic"] == traffic)
                & (df["agent"] == agent)
                & (df["baseline"] == baseline)
            ].iloc[0]

            mean = row["mean_difference"]

            errors = np.array([
                [max(0, mean - row["ci95_lower"])],
                [max(0, row["ci95_upper"] - mean)],
            ])

            ax.errorbar(
                mean,
                i,
                xerr=errors,
                fmt=MARKERS[agent],
                color=COLORS[agent],
                capsize=4,
                markersize=6,
            )

        ax.axvline(
            0,
            color="black",
            linestyle="--",
            linewidth=1,
        )

        ax.set_yticks(range(4))
        ax.set_yticklabels(labels)

        ax.set_title(
            f"{traffic.capitalize()} traffic"
        )

        ax.set_xlabel(
            "RL reward minus baseline"
        )

        ax.grid(axis="y", visible=False)
        ax.margins(x=0.15)

    axes[0].invert_yaxis()

    fig.tight_layout()

    save_figure(
        fig,
        "paired_reward_differences",
    )


# --------------------------------------------------
# FIGURE 3: OPTIMALITY RELIABILITY
# --------------------------------------------------

def plot_optimality(summary):

    plot_scenario_comparison(
        summary=summary,
        metric="optimality_gap",
        xlabel="Reward optimality gap",
        filename="optimality_gap",
        zero_reference=True,
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(10.5, 3.8),
        sharey=True,
    )

    for ax, traffic in zip(
        axes,
        TRAFFIC_ORDER,
    ):

        subset = summary[
            (summary["traffic"] == traffic)
            & (summary["metric"] == "optimal_episode")
        ].set_index("agent")

        for i, agent in enumerate(AGENT_ORDER):

            value = subset.loc[agent, "mean"]

            ax.bar(
                i,
                value,
                color=COLORS[agent],
                edgecolor="black",
                linewidth=0.5,
            )

            ax.text(
                i,
                value + 0.025,
                f"{100 * value:.1f}%",
                ha="center",
                fontsize=8,
            )

        ax.set_xticks(range(4))
        ax.set_xticklabels(SHORT_NAMES)

        ax.set_title(
            f"{traffic.capitalize()} traffic"
        )

        ax.set_ylim(0, 1.15)

        ax.yaxis.set_major_formatter(
            PercentFormatter(1)
        )

        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel(
        "Episodes attaining optimal reward"
    )

    fig.tight_layout()

    save_figure(
        fig,
        "optimal_episode_frequency",
    )


# --------------------------------------------------
# FIGURE 4: REWARD DECOMPOSITION
# --------------------------------------------------

def plot_reward_decomposition(df):

    components = [
        "completion_reward",
        "queue_penalty",
        "urgency_penalty",
        "invalid_action_penalty",
    ]

    labels = [
        "Completed operations",
        "Queue penalty",
        "Urgency penalty",
        "Invalid-action penalty",
    ]

    component_colors = [
        "#059669",
        "#64748b",
        "#d97706",
        "#dc2626",
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4.2),
    )

    for ax, traffic in zip(
        axes,
        TRAFFIC_ORDER,
    ):

        means = (
            df[df["traffic"] == traffic]
            .groupby("agent")[
                components + ["total_reward"]
            ]
            .mean()
            .reindex(AGENT_ORDER)
        )

        x = np.arange(4)

        positive = np.zeros(4)
        negative = np.zeros(4)

        for metric, label, color in zip(
            components,
            labels,
            component_colors,
        ):

            values = means[metric].to_numpy()

            bottom = np.where(
                values >= 0,
                positive,
                negative,
            )

            ax.bar(
                x,
                values,
                bottom=bottom,
                color=color,
                label=label,
                width=0.65,
            )

            positive += np.maximum(values, 0)
            negative += np.minimum(values, 0)

        ax.scatter(
            x,
            means["total_reward"],
            color="black",
            marker="D",
            s=24,
            label="Net reward",
            zorder=5,
        )

        ax.axhline(
            0,
            color="black",
            linewidth=0.8,
        )

        ax.set_xticks(x)
        ax.set_xticklabels(SHORT_NAMES)

        ax.set_title(
            f"{traffic.capitalize()} traffic"
        )

        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel(
        "Mean reward contribution"
    )

    shared_legend(
        fig,
        axes[0],
        columns=3,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.83]
    )

    save_figure(
        fig,
        "reward_decomposition",
    )


# --------------------------------------------------
# FIGURE 5: EMPIRICAL DISTRIBUTIONS
# --------------------------------------------------

def plot_ecdf(
    df,
    metric,
    xlabel,
    filename,
):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(11, 3.7),
        sharey=True,
    )

    for ax, traffic in zip(
        axes,
        TRAFFIC_ORDER,
    ):

        for agent in AGENT_ORDER:

            values = (
                df[
                    (df["traffic"] == traffic)
                    & (df["agent"] == agent)
                ][metric]
                .dropna()
                .sort_values()
                .to_numpy()
            )

            if len(values) == 0:
                continue

            probability = (
                np.arange(1, len(values) + 1)
                / len(values)
            )

            ax.step(
                np.r_[values[0], values],
                np.r_[0, probability],
                where="post",
                color=COLORS[agent],
                linewidth=1.6,
                label=agent,
                linestyle={
                    "FCFS": "-",
                    "Landing Priority": "--",
                    "Q-Learning": "-.",
                    "DQN": ":",
                }[agent],
            )

        ax.set_title(
            f"{traffic.capitalize()} traffic"
        )

        ax.set_xlabel(xlabel)

        ax.set_ylim(0, 1.03)

    axes[0].set_ylabel(
        "Empirical cumulative probability"
    )

    shared_legend(fig, axes[0])

    fig.tight_layout(
        rect=[0, 0, 1, 0.90]
    )

    save_figure(fig, filename)


# --------------------------------------------------
# FIGURE 6: ARRIVAL-DEPARTURE TRADE-OFF
# --------------------------------------------------

def plot_waiting_tradeoff(run_means):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(11, 3.8),
    )

    for ax, traffic in zip(
        axes,
        TRAFFIC_ORDER,
    ):

        for agent in AGENT_ORDER:

            group = run_means[
                (run_means["traffic"] == traffic)
                & (run_means["agent"] == agent)
            ]

            x = group["average_landing_wait"]
            y = group["average_takeoff_wait"]

            # Individual run-level observations.

            ax.scatter(
                x,
                y,
                color=COLORS[agent],
                marker=MARKERS[agent],
                alpha=0.3,
                s=25,
            )

            # Overall mean.

            ax.scatter(
                x.mean(),
                y.mean(),
                color=COLORS[agent],
                marker=MARKERS[agent],
                edgecolor="black",
                linewidth=0.5,
                s=85,
                label=agent,
                zorder=5,
            )

        ax.set_title(
            f"{traffic.capitalize()} traffic"
        )

        ax.set_xlabel(
            "Mean landing wait (min)"
        )

        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)

    axes[0].set_ylabel(
        "Mean takeoff wait (min)"
    )

    shared_legend(fig, axes[0])

    fig.tight_layout(
        rect=[0, 0, 1, 0.90]
    )

    save_figure(
        fig,
        "arrival_departure_tradeoff",
    )


# --------------------------------------------------
# FIGURE 7: SERVICE COMPLETION EQUITY
# --------------------------------------------------

def plot_completion_equity(summary):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(11, 3.8),
        sharey=True,
    )

    for ax, traffic in zip(
        axes,
        TRAFFIC_ORDER,
    ):

        subset = summary[
            summary["traffic"] == traffic
        ]

        x = np.arange(4)

        for metric, offset, label, color in [
            (
                "landing_completion_rate",
                -0.18,
                "Arrivals",
                "#2563eb",
            ),
            (
                "takeoff_completion_rate",
                0.18,
                "Departures",
                "#d97706",
            ),
        ]:

            data = (
                subset[subset["metric"] == metric]
                .set_index("agent")
                .reindex(AGENT_ORDER)
            )

            ax.bar(
                x + offset,
                data["mean"],
                width=0.34,
                color=color,
                label=label,
                yerr=data["ci95_half_width"],
                capsize=3,
                edgecolor="black",
                linewidth=0.4,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(SHORT_NAMES)

        ax.set_title(
            f"{traffic.capitalize()} traffic"
        )

        ax.yaxis.set_major_formatter(
            PercentFormatter(1)
        )

        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel(
        "Aircraft completion rate"
    )

    shared_legend(
        fig,
        axes[0],
        columns=2,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.90]
    )

    save_figure(
        fig,
        "completion_equity",
    )


# --------------------------------------------------
# FIGURE 8: REMAINING QUEUE COMPOSITION
# --------------------------------------------------

def plot_remaining_queues(df):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(10.5, 3.8),
    )

    for ax, traffic in zip(
        axes,
        TRAFFIC_ORDER,
    ):

        means = (
            df[df["traffic"] == traffic]
            .groupby("agent")[
                [
                    "remaining_landings",
                    "remaining_takeoffs",
                ]
            ]
            .mean()
            .reindex(AGENT_ORDER)
        )

        x = np.arange(4)

        ax.bar(
            x,
            means["remaining_landings"],
            color="#2563eb",
            label="Remaining arrivals",
        )

        ax.bar(
            x,
            means["remaining_takeoffs"],
            bottom=means["remaining_landings"],
            color="#d97706",
            label="Remaining departures",
        )

        ax.set_xticks(x)
        ax.set_xticklabels(SHORT_NAMES)

        ax.set_title(
            f"{traffic.capitalize()} traffic"
        )

        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel(
        "Mean unfinished aircraft"
    )

    shared_legend(
        fig,
        axes[0],
        columns=2,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.90]
    )

    save_figure(
        fig,
        "remaining_queue_composition",
    )


# --------------------------------------------------
# FIGURE 9: TRAINING SEED VARIABILITY
# --------------------------------------------------

def plot_training_curves(
    common_budget=False,
    rolling_window=100,
):

    runs = pd.read_csv(
        EVALUATION_DIR / "training_runs.csv"
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 3.9),
    )

    for ax, traffic in zip(
        axes,
        TRAFFIC_ORDER,
    ):

        for agent_type, agent in [
            ("q_learning", "Q-Learning"),
            ("dqn", "DQN"),
        ]:

            selected = runs[
                (runs["traffic"] == traffic)
                & (runs["agent_type"] == agent_type)
            ]

            curves = []

            for _, row in selected.iterrows():

                seed = int(row["training_seed"])

                path = TRAINING_DIR / (
                    f"{agent_type}_{traffic}"
                    f"_seed{seed}.csv"
                )

                history = pd.read_csv(path)

                reward = (
                    history["total_reward"]
                    .rolling(
                        rolling_window,
                        min_periods=1,
                    )
                    .mean()
                    .to_numpy()
                )

                if common_budget:
                    reward = reward[:500]

                interactions = (
                    np.arange(1, len(reward) + 1)
                    * 200
                    / 1000
                )

                ax.plot(
                    interactions,
                    reward,
                    color=COLORS[agent],
                    alpha=0.18,
                    linewidth=0.8,
                )

                curves.append(reward)

            curves = np.stack(curves)

            mean = curves.mean(axis=0)

            n = len(curves)

            interactions = (
                np.arange(1, len(mean) + 1)
                * 200
                / 1000
            )

            ax.plot(
                interactions,
                mean,
                color=COLORS[agent],
                linewidth=1.8,
                label=agent,
            )

            if n > 1:

                half_width = (
                    stats.t.ppf(0.975, n - 1)
                    * curves.std(axis=0, ddof=1)
                    / np.sqrt(n)
                )

                ax.fill_between(
                    interactions,
                    mean - half_width,
                    mean + half_width,
                    color=COLORS[agent],
                    alpha=0.10,
                )

        ax.set_title(
            f"{traffic.capitalize()} traffic"
        )

        ax.set_xlabel(
            "Environment interactions (thousands)"
        )

        ax.axhline(
            0,
            color="black",
            linewidth=0.6,
        )

    axes[0].set_ylabel(
        "Training episode reward"
    )

    shared_legend(
        fig,
        axes[0],
        columns=2,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.90]
    )

    filename = (
        "training_common_budget"
        if common_budget
        else "training_seed_variability"
    )

    save_figure(fig, filename)


# --------------------------------------------------
# FIGURE 10: TRAFFIC-SPECIFIC PARAMETER SENSITIVITY
# --------------------------------------------------

def plot_tuning_sensitivity():

    df = pd.read_csv(
        TUNING_DIR / "tuning_summary.csv"
    )

    candidates = [
        "original",
        "lower_lr",
        "higher_lr",
        "gamma_095",
        "gamma_090",
    ]

    labels = {
        "q_learning": [
            "Original",
            "Alpha 0.05",
            "Alpha 0.20",
            "Gamma 0.95",
            "Gamma 0.90",
        ],
        "dqn": [
            "Original",
            "LR 0.0005",
            "LR 0.003",
            "Gamma 0.95",
            "Gamma 0.90",
        ],
    }

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10, 6.5),
    )

    for i, agent_type in enumerate(
        ["q_learning", "dqn"]
    ):

        for j, traffic in enumerate(
            ["medium", "heavy"]
        ):

            ax = axes[i, j]

            subset = (
                df[
                    (df["agent_type"] == agent_type)
                    & (df["traffic"] == traffic)
                ]
                .set_index("candidate")
                .reindex(candidates)
            )

            values = subset[
                "reward_improvement"
            ].to_numpy()

            selected = (
                "gamma_090"
                if agent_type == "q_learning"
                else "gamma_095"
            )

            colors = [
                "#2563eb"
                if candidate == selected
                else "#a3aab5"
                for candidate in candidates
            ]

            bars = ax.barh(
                np.arange(5),
                values,
                color=colors,
            )

            ax.set_yticks(np.arange(5))

            ax.set_yticklabels(
                labels[agent_type]
            )

            ax.invert_yaxis()

            ax.axvline(
                0,
                color="black",
                linewidth=0.8,
            )

            agent_name = (
                "Q-Learning"
                if agent_type == "q_learning"
                else "DQN"
            )

            ax.set_title(
                f"{agent_name}: {traffic} traffic"
            )

            ax.set_xlabel(
                "Reward improvement over original"
            )

            ax.bar_label(
                bars,
                fmt="%.2f",
                padding=3,
                fontsize=8,
            )

            ax.margins(x=0.25)
            ax.grid(axis="y", visible=False)

    fig.tight_layout()

    save_figure(
        fig,
        "tuning_by_traffic",
    )


# --------------------------------------------------
# MAIN PLOTTING PIPELINE
# --------------------------------------------------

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

    plot_scenario_comparison(
        summary,
        "total_reward",
        "Cumulative reward",
        "reward_by_scenario",
    )

    plot_scenario_comparison(
        summary,
        "total_queue_delay",
        "Queue delay (aircraft-min)",
        "queue_delay_by_scenario",
    )

    plot_scenario_comparison(
        summary,
        "total_urgent_delay",
        "Urgent delay (aircraft-min)",
        "urgent_delay_by_scenario",
    )

    plot_scenario_comparison(
        summary,
        "throughput",
        "Operations per minute",
        "throughput_by_scenario",
    )

    plot_paired_comparisons()

    plot_optimality(summary)

    plot_reward_decomposition(df)

    plot_ecdf(
        df,
        "total_reward",
        "Episode reward",
        "reward_ecdf",
    )

    plot_ecdf(
        df,
        "optimality_gap",
        "Reward optimality gap",
        "optimality_gap_ecdf",
    )

    plot_ecdf(
        df,
        "total_urgent_delay",
        "Urgent delay (aircraft-min)",
        "urgent_delay_ecdf",
    )

    plot_waiting_tradeoff(run_means)

    plot_completion_equity(summary)

    plot_remaining_queues(df)

    plot_training_curves(
        common_budget=False
    )

    plot_training_curves(
        common_budget=True
    )

    plot_tuning_sensitivity()

    print("\nAdvanced figures generated.")


if __name__ == "__main__":

    main()