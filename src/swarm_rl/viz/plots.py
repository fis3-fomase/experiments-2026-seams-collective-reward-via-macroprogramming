"""Metric plots for a finished run.

These read ground truth (true distances, arrival counts) on purpose: they are the external
evaluation of an experiment, not something any agent ever saw.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PANELS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("Distance to goal (ground truth)", ("true_distance_mean", "true_distance_median"), "distance"),
    ("Phyelds estimate vs. truth", ("field_estimate_mean", "field_estimate_error"), "distance"),
    ("Agents near the goal", ("agents_in_goal_region", "agents_near_goal"), "agents"),
    (
        "Connectivity & wall pile-up",
        ("mean_degree", "connected_components", "boundary_pinned"),
        "count / fraction",
    ),
    ("Field coverage", ("field_coverage", "n_sources"), "fraction / count"),
    ("Reward (from the field)", ("reward_mean",), "reward"),
    ("Losses", ("loss_actor", "loss_qvalue", "loss_q"), "loss"),
    ("Exploration", ("exploration",), "sigma / epsilon"),
)


def load_run(run_dir: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(Path(run_dir) / "metrics.csv")
    if "step" not in frame.columns:
        frame["step"] = range(1, len(frame) + 1)
    return frame


def plot_run(run_dir: str | Path, output: str | Path | None = None) -> Path:
    """One figure summarising a single run."""
    run_dir = Path(run_dir)
    frame = load_run(run_dir)
    figure, axes = plt.subplots(4, 2, figsize=(13, 14), constrained_layout=True)

    for axis, (title, columns, ylabel) in zip(axes.ravel(), PANELS, strict=False):
        drawn = False
        for column in columns:
            if column not in frame:
                continue
            # Losses and exploration are logged every `log_every` steps, so these series are
            # mostly NaN. Dropping the gaps is what makes them visible: a line plot of isolated
            # non-NaN points surrounded by NaNs draws nothing at all.
            series = frame[["step", column]].dropna()
            if series.empty:
                continue
            marker = "o" if len(series) < len(frame) // 4 else None
            axis.plot(
                series["step"],
                series[column],
                label=column,
                linewidth=1.2,
                marker=marker,
                markersize=2.5,
            )
            drawn = True
        axis.set_title(title)
        axis.set_xlabel("simulation step")
        axis.set_ylabel(ylabel)
        if drawn:
            axis.legend(fontsize=8)
        else:
            axis.text(0.5, 0.5, "not recorded", ha="center", va="center", transform=axis.transAxes)
    figure.suptitle(f"swarm-rl run: {run_dir.name}", fontsize=13)

    destination = Path(output) if output else run_dir / "metrics.png"
    figure.savefig(destination, dpi=130)
    plt.close(figure)
    return destination


def compare_runs(
    runs: dict[str, str | Path],
    output: str | Path,
    columns: tuple[str, ...] = ("true_distance_mean", "agents_in_goal_region", "reward_mean"),
) -> Path:
    """Overlay several runs -- this is how learning is distinguished from the field's own effect."""
    figure, axes = plt.subplots(
        1, len(columns), figsize=(5.5 * len(columns), 4.2), constrained_layout=True
    )
    axes = [axes] if len(columns) == 1 else list(axes)
    for label, run_dir in runs.items():
        frame = load_run(run_dir)
        for axis, column in zip(axes, columns, strict=True):
            if column in frame:
                axis.plot(
                    frame["step"],
                    frame[column].rolling(25, min_periods=1).mean(),
                    label=label,
                    linewidth=1.4,
                )
    for axis, column in zip(axes, columns, strict=True):
        axis.set_title(column)
        axis.set_xlabel("simulation step")
        axis.legend()
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=130)
    plt.close(figure)
    return destination


def summarise(run_dir: str | Path, window: int = 100) -> dict[str, float]:
    """Headline numbers: where the swarm started and where it ended up."""
    frame = load_run(run_dir)
    head, tail = frame.head(window), frame.tail(window)
    summary = {
        "steps": float(len(frame)),
        "true_distance_start": float(head["true_distance_mean"].mean()),
        "true_distance_end": float(tail["true_distance_mean"].mean()),
        "agents_in_goal_start": float(head["agents_in_goal_region"].mean()),
        "agents_in_goal_end": float(tail["agents_in_goal_region"].mean()),
        "field_coverage_end": float(tail["field_coverage"].mean()),
    }
    summary["true_distance_change"] = summary["true_distance_end"] - summary["true_distance_start"]
    if "reward_mean" in frame:
        summary["reward_end"] = float(tail["reward_mean"].mean())
    return summary
