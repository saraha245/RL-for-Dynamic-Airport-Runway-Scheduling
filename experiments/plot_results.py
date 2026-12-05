import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy import stats

from config import (
    EXPERIMENT_CONFIG,
    TRAFFIC_CONFIGS,
)


EVALUATION_DIR = Path("results/evaluation")
TRAINING_DIR = Path("results/training")
TUNING_DIR = Path("results/tuning")
FIGURE_DIR = Path("results/figures")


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

COLORS = {
    "FCFS": "#64748b",
    "Landing Priority": "#d97706",
    "Q-Learning": "#2563eb",
    "DQN": "#059669",
}

HATCHES = {
    "FCFS": "//",
    "Landing Priority": "\\\\",
    "Q-Learning": "..",
    "DQN": "",
}


def configure_style():
    """
    Configure consistent publication-style figures.
    """

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def save_figure(fig, filename):
    """
    Save a figure as both high-resolution PNG
    and vector PDF.
    """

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
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

        print(f"Saved: {path}")

    plt.close(fig)


def add_shared_legend(fig, ax):
    """
    Add a shared legend above the subplots.
    """

    handles, labels = (
        ax.get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=4,
        frameon=False,
    )


def grouped_bar_plot(
    ax,
    summary,
    metric,
    ylabel,
    title,
    scale=1.0,
    show_legend=False,
):
    """
    Draw grouped bars for all agents across traffic
    scenarios using run-level 95% confidence
    intervals.
    """

    x = np.arange(
        len(TRAFFIC_ORDER)
    )

    width = 0.19

    metric_data = summary[
        summary["metric"] == metric
    ]

    for index, agent in enumerate(
        AGENT_ORDER
    ):

        subset = (
            metric_data[
                metric_data["agent"] == agent
            ]
            .set_index("traffic")
            .reindex(TRAFFIC_ORDER)
        )

        means = (
            subset["mean"]
            .to_numpy(dtype=float)
            * scale
        )

        errors = (
            subset["ci95_half_width"]
            .to_numpy(dtype=float)
            * scale
        )

        offset = (
            index
            - (len(AGENT_ORDER) - 1) / 2
        ) * width

        # NaN intervals indicate insufficient
        # independent runs.
        yerr = (
            errors
            if np.isfinite(errors).all()
            else None
        )

        ax.bar(
            x + offset,
            means,
            width=width,
            yerr=yerr,
            capsize=3,
            color=COLORS[agent],
            hatch=HATCHES[agent],
            edgecolor="black",
            linewidth=0.5,
            label=agent,
            error_kw={
                "elinewidth": 1,
                "capthick": 1,
            },
        )

    ax.set_xticks(x)

    ax.set_xticklabels([
        traffic.capitalize()
        for traffic in TRAFFIC_ORDER
    ])

    ax.set_xlabel("Traffic scenario")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.grid(
        axis="x",
        visible=False,
    )

    ax.axhline(
        0,
        color="black",
        linewidth=0.7,
    )

    if show_legend:

        ax.legend(
            loc="best",
            frameon=False,
        )


# -----------------------------------------------------
# FIGURE 1: HYPERPARAMETER SENSITIVITY
# -----------------------------------------------------

def plot_hyperparameter_tuning():
    """
    Compare candidate configurations using mean
    validation reward improvement over the original.
    """

    path = (
        TUNING_DIR
        / "candidate_rankings.csv"
    )

    if not path.exists():

        print(
            "Skipping tuning figure: "
            "candidate rankings not found."
        )

        return

    rankings = pd.read_csv(path)

    candidate_order = [
        "original",
        "lower_lr",
        "higher_lr",
        "gamma_095",
        "gamma_090",
    ]

    labels = {
        "q_learning": [
            "Original",
            "Alpha = 0.05",
            "Alpha = 0.20",
            "Gamma = 0.95",
            "Gamma = 0.90",
        ],

        "dqn": [
            "Original",
            "LR = 0.0005",
            "LR = 0.003",
            "Gamma = 0.95",
            "Gamma = 0.90",
        ],
    }

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 4.2),
    )

    for ax, agent_type, agent_name in zip(
        axes,
        ["q_learning", "dqn"],
        ["Q-Learning", "DQN"],
    ):

        subset = (
            rankings[
                rankings["agent_type"]
                == agent_type
            ]
            .set_index("candidate")
            .reindex(candidate_order)
        )

        values = subset[
            "mean_reward_improvement"
        ].to_numpy(dtype=float)

        best_index = int(
            np.nanargmax(values)
        )

        colors = [
            COLORS[agent_name]
            if index == best_index
            else "#b0b7c3"

            for index in range(
                len(candidate_order)
            )
        ]

        y = np.arange(
            len(candidate_order)
        )

        bars = ax.barh(
            y,
            values,
            color=colors,
            edgecolor="black",
            linewidth=0.5,
        )

        ax.set_yticks(y)

        ax.set_yticklabels(
            labels[agent_type]
        )

        ax.invert_yaxis()

        ax.axvline(
            0,
            color="black",
            linewidth=0.8,
        )

        ax.set_xlabel(
            "Mean reward improvement"
        )

        ax.set_title(agent_name)

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
            fontsize=9,
        )

        ax.margins(x=0.22)

        ax.grid(
            axis="y",
            visible=False,
        )

    fig.tight_layout()

    save_figure(
        fig,
        "hyperparameter_tuning",
    )


# -----------------------------------------------------
# FIGURE 2: TRAINING LEARNING CURVES
# -----------------------------------------------------

def plot_training_curves(
    rolling_window=100,
):
    """
    Plot smoothed training rewards across independent
    training runs.

    The horizontal axis uses environment interactions
    rather than episode counts.
    """

    runs_path = (
        EVALUATION_DIR
        / "training_runs.csv"
    )

    training_runs = pd.read_csv(
        runs_path
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13, 4.2),
        sharey=False,
    )

    for ax, traffic in zip(
        axes,
        TRAFFIC_ORDER,
    ):

        for agent_type, agent_name in [
            ("q_learning", "Q-Learning"),
            ("dqn", "DQN"),
        ]:

            subset = training_runs[
                (
                    training_runs["traffic"]
                    == traffic
                )
                & (
                    training_runs["agent_type"]
                    == agent_type
                )
            ]

            curves = []

            for _, row in subset.iterrows():

                seed = int(
                    row["training_seed"]
                )

                path = TRAINING_DIR / (
                    f"{agent_type}_{traffic}"
                    f"_seed{seed}.csv"
                )

                history = pd.read_csv(
                    path
                ).sort_values("episode")

                expected_episodes = int(
                    row["training_episodes"]
                )

                if len(history) != expected_episodes:

                    raise ValueError(
                        f"Incomplete training history: "
                        f"{path}"
                    )

                reward = history[
                    "total_reward"
                ].rolling(
                    window=rolling_window,
                    min_periods=1,
                ).mean()

                curves.append(
                    reward.to_numpy(
                        dtype=float
                    )
                )

            if not curves:
                continue

            curves = np.stack(
                curves,
                axis=0,
            )

            mean = curves.mean(
                axis=0
            )

            n = curves.shape[0]

            interactions = (
                np.arange(
                    1,
                    len(mean) + 1,
                )
                * TRAFFIC_CONFIGS[
                    traffic
                ].episode_length
                / 1000
            )

            ax.plot(
                interactions,
                mean,
                color=COLORS[agent_name],
                linewidth=1.7,
                label=agent_name,
            )

            if n > 1:

                std = curves.std(
                    axis=0,
                    ddof=1,
                )

                critical_value = stats.t.ppf(
                    0.975,
                    df=n - 1,
                )

                half_width = (
                    critical_value
                    * std
                    / np.sqrt(n)
                )

                ax.fill_between(
                    interactions,
                    mean - half_width,
                    mean + half_width,
                    color=COLORS[agent_name],
                    alpha=0.15,
                    linewidth=0,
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
            alpha=0.5,
        )

    axes[0].set_ylabel(
        "Training episode reward"
    )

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
        rect=[0, 0, 1, 0.91]
    )

    save_figure(
        fig,
        "training_curves",
    )


# -----------------------------------------------------
# FIGURE 3: OVERALL REWARD
# -----------------------------------------------------

def plot_reward_comparison(summary):

    fig, ax = plt.subplots(
        figsize=(8.5, 4.8)
    )

    grouped_bar_plot(
        ax=ax,
        summary=summary,
        metric="total_reward",
        ylabel="Cumulative episode reward",
        title="Scheduling performance by traffic scenario",
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        ncol=4,
        frameon=False,
    )

    fig.tight_layout()

    save_figure(
        fig,
        "reward_comparison",
    )


# -----------------------------------------------------
# FIGURE 4: QUEUE AND URGENT DELAY
# -----------------------------------------------------

def plot_delay_comparison(summary):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.5, 4.5),
    )

    grouped_bar_plot(
        ax=axes[0],
        summary=summary,
        metric="total_queue_delay",
        ylabel="Accumulated aircraft-minutes",
        title="(a) Total queue delay",
    )

    grouped_bar_plot(
        ax=axes[1],
        summary=summary,
        metric="total_urgent_delay",
        ylabel="Accumulated urgent aircraft-minutes",
        title="(b) Total urgent arrival delay",
    )

    add_shared_legend(
        fig,
        axes[0],
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.91]
    )

    save_figure(
        fig,
        "delay_comparison",
    )


# -----------------------------------------------------
# FIGURE 5: SCHEDULING FAIRNESS
# -----------------------------------------------------

def plot_waiting_time_comparison(summary):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13, 4.5),
    )

    grouped_bar_plot(
        ax=axes[0],
        summary=summary,
        metric="average_landing_wait",
        ylabel="Waiting time (minutes)",
        title="(a) Mean landing wait",
    )

    grouped_bar_plot(
        ax=axes[1],
        summary=summary,
        metric="average_takeoff_wait",
        ylabel="Waiting time (minutes)",
        title="(b) Mean takeoff wait",
    )

    grouped_bar_plot(
        ax=axes[2],
        summary=summary,
        metric="max_wait",
        ylabel="Waiting time (minutes)",
        title="(c) Mean episode maximum wait",
    )

    add_shared_legend(
        fig,
        axes[0],
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.91]
    )

    save_figure(
        fig,
        "waiting_time_comparison",
    )


# -----------------------------------------------------
# FIGURE 6: RUNWAY EFFICIENCY
# -----------------------------------------------------

def plot_runway_efficiency(summary):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13, 4.5),
    )

    grouped_bar_plot(
        ax=axes[0],
        summary=summary,
        metric="throughput",
        ylabel="Operations per minute",
        title="(a) Runway throughput",
    )

    grouped_bar_plot(
        ax=axes[1],
        summary=summary,
        metric="completion_rate",
        ylabel="Aircraft served (%)",
        title="(b) Completion rate",
        scale=100.0,
    )

    grouped_bar_plot(
        ax=axes[2],
        summary=summary,
        metric="remaining_aircraft",
        ylabel="Number of aircraft",
        title="(c) Remaining aircraft",
    )

    add_shared_legend(
        fig,
        axes[0],
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.91]
    )

    save_figure(
        fig,
        "runway_efficiency",
    )


# -----------------------------------------------------
# OPTIONAL FIGURE 7: POLICY ERRORS
# -----------------------------------------------------

def plot_policy_errors(summary):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.5, 4.5),
    )

    grouped_bar_plot(
        ax=axes[0],
        summary=summary,
        metric="invalid_actions",
        ylabel="Invalid actions per episode",
        title="(a) Invalid scheduling actions",
    )

    grouped_bar_plot(
        ax=axes[1],
        summary=summary,
        metric="unnecessary_idle_steps",
        ylabel="Idle timesteps per episode",
        title="(b) Unnecessary runway idling",
    )

    add_shared_legend(
        fig,
        axes[0],
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.91]
    )

    save_figure(
        fig,
        "policy_errors",
    )


# -----------------------------------------------------
# MAIN PLOTTING PIPELINE
# -----------------------------------------------------

def generate_all_figures(
    rolling_window=100,
):

    configure_style()

    summary_path = (
        EVALUATION_DIR
        / "summary_statistics.csv"
    )

    if not summary_path.exists():

        raise FileNotFoundError(
            "Summary statistics not found. "
            "Run experiments.analyze_results first."
        )

    summary = pd.read_csv(
        summary_path
    )

    expected_rows = (
        len(TRAFFIC_ORDER)
        * len(AGENT_ORDER)
        * 12
    )

    if len(summary) != expected_rows:

        raise ValueError(
            f"Expected {expected_rows} summary rows, "
            f"but found {len(summary)}."
        )

    expected_runs = len(
        EXPERIMENT_CONFIG.training_seeds
    )

    if not (
        summary["n_runs"] == expected_runs
    ).all():

        raise ValueError(
            "Summary statistics do not contain "
            "the expected number of runs."
        )

    print("\nGenerating experimental figures...\n")

    plot_hyperparameter_tuning()

    plot_training_curves(
        rolling_window=rolling_window
    )

    plot_reward_comparison(
        summary
    )

    plot_delay_comparison(
        summary
    )

    plot_waiting_time_comparison(
        summary
    )

    plot_runway_efficiency(
        summary
    )

    plot_policy_errors(
        summary
    )

    print(
        "\nAll figures generated successfully."
    )

    print(
        f"Output directory: {FIGURE_DIR}"
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Generate runway scheduling "
            "experimental figures"
        )
    )

    parser.add_argument(
        "--rolling-window",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--tuning-only",
        action="store_true",
    )

    args = parser.parse_args()

    if args.rolling_window < 1:

        parser.error(
            "Rolling window must be positive."
        )

    configure_style()

    if args.tuning_only:

        plot_hyperparameter_tuning()

    else:

        generate_all_figures(
            rolling_window=args.rolling_window
        )