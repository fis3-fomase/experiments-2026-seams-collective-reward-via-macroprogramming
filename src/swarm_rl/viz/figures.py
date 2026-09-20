"""The report's figures. One function per question the campaign asks."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

from swarm_rl.viz.report import with_ci
from swarm_rl.viz.style import (
    AXIS,
    CATEGORICAL,
    CONTROL,
    INK_SOFT,
    MUTED,
    NEGATIVE,
    POSITIVE,
    RADIUS_RAMP,
    SIZE_COLORS,
    label_end,
    strip,
)

FIELD_RAMP = LinearSegmentedColormap.from_list("field", RADIUS_RAMP)
"""The same validated blue steps the radius encoding uses -- one hue, light to dark."""

EMPHASISED_RADII = (5.0, 10.0, 15.0, 30.0)
"""Four radii carry colour; the others are drawn as grey context. Six blues are not separable."""


def _save(figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def _radius_color(radius: float) -> tuple[str, float, float]:
    """Colour, linewidth and z-order for one radius: emphasised or context."""
    if radius in EMPHASISED_RADII:
        return RADIUS_RAMP[EMPHASISED_RADII.index(radius)], 2.0, 3.0
    return "#cfcdc4", 1.2, 1.0


# -- 1. scaling ----------------------------------------------------------------------------------


def scaling(summary: pd.DataFrame, path: Path, *, groups: tuple[str, ...],
            control_groups: tuple[str, ...] = (), title: str = "") -> Path:
    """Does performance depend on the swarm size, or only on how many neighbours each agent has?"""
    data = summary[summary["group"].isin(groups)]
    control = summary[summary["group"].isin(control_groups)]
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)

    for axis, x, xlabel in (
        (axes[0], "communication_radius", "communication radius (arena units)"),
        (axes[1], "final_mean_degree", "mean degree actually measured (neighbours per agent)"),
    ):
        if not control.empty:
            level = control["near_fraction"]
            axis.axhspan(level.min(), level.max(), color=CONTROL, alpha=0.35, lw=0, zorder=0)
            axis.annotate("random policy", xy=(0.02, level.max()),
                          xycoords=("axes fraction", "data"), xytext=(0, 4),
                          textcoords="offset points", color=INK_SOFT, fontsize=8)
        ends = []
        for size, colour in SIZE_COLORS.items():
            subset = data[data["agents"] == size]
            if subset.empty:
                continue
            # Always aggregate over seeds by the *cell* (the radius that was configured); the
            # measured degree is an outcome, so it is averaged inside the cell, never grouped on.
            cell = with_ci(subset, ["communication_radius"], "near_fraction")
            cell[x] = (cell["communication_radius"] if x == "communication_radius"
                       else subset.groupby("communication_radius")["final_mean_degree"].mean()
                       .reindex(cell["communication_radius"]).to_numpy())
            cell = cell.sort_values(x)
            axis.fill_between(cell[x], cell["lo"], cell["hi"], color=colour, alpha=0.16, lw=0)
            axis.plot(cell[x], cell["mean"], color=colour, marker="o", markersize=5,
                      markeredgecolor="#fcfcfb", markeredgewidth=1.2, label=f"{size} agents")
            # Every size saturates at the same value, so the end labels would print on top of each
            # other; nudge them apart vertically and let the legend carry the identity.
            ends.append((cell[x].iloc[-1], cell["mean"].iloc[-1], f"{size}", colour))
        for rank, (x_end, y_end, text, colour) in enumerate(sorted(ends, key=lambda e: -e[1])):
            axis.annotate(text, xy=(x_end, y_end), xytext=(6, 9 - 10 * rank),
                          textcoords="offset points", color=colour, fontsize=8.5,
                          fontweight="semibold", va="center")
        axis.set_xlabel(xlabel)
        axis.set_ylim(-0.03, 1.03)
        strip(axis)
    axes[1].set_xscale("log")
    axes[0].set_ylabel("agents near the goal (fraction, final 200 steps)")
    axes[0].set_title("Reach of the reward")
    axes[1].set_title("The same runs, against measured connectivity")
    axes[0].legend(loc="upper left")
    if title:
        figure.suptitle(title)
    return _save(figure, path)


# -- 2. learning curves ------------------------------------------------------------------------


def learning_curves(curves: pd.DataFrame, path: Path, *, group: str, title: str,
                    drift_at: int | None = None) -> Path:
    """One facet per swarm size; inside a facet, one line per communication radius."""
    data = curves[curves["group"] == group]
    sizes = sorted(data["agents"].unique())
    figure, axes = plt.subplots(1, len(sizes), figsize=(4.3 * len(sizes), 4.0), sharey=True,
                                constrained_layout=True)
    axes = np.atleast_1d(axes)

    for axis, size in zip(axes, sizes, strict=True):
        facet = data[data["agents"] == size]
        for radius in sorted(facet["communication_radius"].unique()):
            colour, width, order = _radius_color(radius)
            series = facet[facet["communication_radius"] == radius].groupby("step")[
                "near_fraction"].mean()
            axis.plot(series.index, series.to_numpy(), color=colour, lw=width, zorder=order)
            if radius in EMPHASISED_RADII:
                label_end(axis, series.index[-1], series.iloc[-1], f"r={radius:.0f}", colour)
        if drift_at:
            axis.axvline(drift_at, color=MUTED, lw=1.0, zorder=0.5)
            axis.annotate("goal starts drifting", xy=(drift_at, 1.0), xytext=(4, -8),
                          textcoords="offset points", color=INK_SOFT, fontsize=8)
        axis.set_title(f"{int(size)} agents")
        axis.set_xlabel("simulation step")
        axis.set_ylim(-0.03, 1.08)
        strip(axis)
    axes[0].set_ylabel("agents near the goal (fraction)")
    present = sorted(set(data["communication_radius"]))
    shown = [r for r in EMPHASISED_RADII if r in present]
    handles = [Line2D([], [], color=_radius_color(r)[0], lw=2) for r in shown]
    names = [f"radius {r:.0f}" for r in shown]
    if any(r not in EMPHASISED_RADII for r in present):
        handles.append(Line2D([], [], color="#cfcdc4", lw=1.2))
        names.append("other radii")
    figure.legend(handles, names, loc="outside lower center", ncols=len(handles))
    figure.suptitle(title, x=0.01, ha="left")
    return _save(figure, path)


# -- 3. the arena ---------------------------------------------------------------------------------


def arena_panels(runs: list[tuple[str, Path]], path: Path, *, title: str) -> Path:
    """Where the swarm actually ended up, with the communication radius drawn to scale."""
    figure, axes = plt.subplots(1, len(runs), figsize=(3.4 * len(runs), 4.0), sharex=True,
                                sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    mappable = None
    # One colour scale for every panel, or the shared colourbar would mean a different thing in each.
    finite = [f[np.isfinite(f)] for f in
              (np.load(Path(d) / "snapshots.npz")["field"][-1] for _, d in runs)]
    vmax = float(np.percentile(np.concatenate([f for f in finite if f.size]), 95)) or 1.0
    for axis, (label, run_dir) in zip(axes, runs, strict=True):
        data = np.load(Path(run_dir) / "snapshots.npz")
        positions, field = data["positions"][-1], data["field"][-1]
        sources, goal = data["sources"][-1].astype(bool), np.atleast_2d(data["goal"])[-1]
        width, height = data["environment_size"]
        config = pd.read_json(Path(run_dir) / "config.json", typ="series")["simulation"]
        radius = float(config["communication_radius"])

        for x_min, y_min, x_max, y_max in config["obstacles"]:
            axis.add_patch(Rectangle((x_min, y_min), x_max - x_min, y_max - y_min,
                                     facecolor="#dedcd3", edgecolor="none", zorder=1))
        reached = np.isfinite(field)
        axis.scatter(positions[~reached, 0], positions[~reached, 1], s=10, color=CONTROL,
                     zorder=2, label="field never reached")
        if reached.any():
            mappable = axis.scatter(positions[reached, 0], positions[reached, 1], s=12, zorder=3,
                                    c=field[reached], cmap=FIELD_RAMP, vmin=0.0, vmax=vmax)
        axis.scatter(positions[sources, 0], positions[sources, 1], s=34, facecolors="none",
                     edgecolors=NEGATIVE, linewidths=1.0, zorder=4)
        axis.scatter(*goal, marker="*", s=220, color=NEGATIVE, zorder=5)

        # The communication radius, drawn to scale in the corner: the figure's own scale bar.
        anchor = np.array([0.10 * width + radius, 0.10 * height + radius])
        axis.add_patch(Circle(anchor, radius, facecolor="#ffffff", alpha=0.75, zorder=6))
        axis.add_patch(Circle(anchor, radius, facecolor="none", edgecolor=INK_SOFT, lw=1.0,
                              zorder=7))
        axis.plot([anchor[0], anchor[0] + radius], [anchor[1], anchor[1]], color=INK_SOFT, lw=1.0,
                  zorder=7)
        axis.annotate(f"r = {radius:.0f}", xy=(anchor[0] + radius * 0.1, anchor[1] + 2),
                      color=INK_SOFT, fontsize=8, zorder=8)

        axis.set_xlim(0, width)
        axis.set_ylim(0, height)
        axis.set_box_aspect(1)
        axis.set_title(label)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.grid(False)
        for side in axis.spines.values():
            side.set_color(AXIS)
    figure.suptitle(title, x=0.01, ha="left")
    if mappable is not None:
        bar = figure.colorbar(mappable, ax=axes, location="bottom", fraction=0.05, aspect=60,
                              pad=0.02)
        bar.set_label("distributed distance estimate (last frame)", color=INK_SOFT, fontsize=8.5)
        bar.outline.set_visible(False)
    figure.text(0.5, -0.06, "dot = agent, shaded by its distributed estimate · red ring = agent "
                            "sensing the goal · star = goal · grey = the field never arrived",
                ha="center", color=INK_SOFT, fontsize=8.5)
    return _save(figure, path)


# -- 4. adaptivity --------------------------------------------------------------------------------


def adaptivity(summary: pd.DataFrame, curves: pd.DataFrame, path: Path, *, cases: dict[str, str],
               title: str, drift_at: int) -> Path:
    """When the goal moves, who follows it? Tracking error over time, and the cost of the move."""
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), constrained_layout=True,
                                width_ratios=[1.35, 1.0])
    palette = CATEGORICAL

    drawn = []
    for index, (case, label) in enumerate(cases.items()):
        facet = curves[curves["case"] == case]
        if facet.empty:
            continue
        colour = palette[index % len(palette)]
        series = facet.groupby("step")["true_distance_mean"].mean()
        axes[0].plot(series.index, series.to_numpy(), color=colour, label=label, lw=2.0)
        drawn.append((series.iloc[-1], series.index[-1], label, colour))
    # Six curves cannot all carry a direct label without stacking; the legend names them all and
    # only the best and the worst are called out on the plot.
    for value, x_end, label, colour in (min(drawn), max(drawn)) if len(drawn) > 1 else drawn:
        label_end(axes[0], x_end, value, label, colour)
    if drift_at:
        axes[0].axvline(drift_at, color=MUTED, lw=1.0, zorder=0.5)
        axes[0].annotate("the goal starts moving", xy=(drift_at, axes[0].get_ylim()[1]),
                         xytext=(5, -10), textcoords="offset points", color=INK_SOFT, fontsize=8)
    axes[0].set_xlabel("simulation step")
    axes[0].set_ylabel("distance to the goal (ground truth, mean)")
    axes[0].set_title("Tracking a goal nobody was told about")
    strip(axes[0])

    cost = summary[summary["case"].isin(cases)].copy()
    cost["label"] = cost["case"].map(cases)
    bars = with_ci(cost, ["label"], "post_drift_distance").sort_values("mean")
    positions = np.arange(len(bars))
    # "Kept up" is a real threshold, not a ranking: within half again the best result.
    kept_up = bars["mean"].min() * 1.5
    colours = [POSITIVE if value <= kept_up else NEGATIVE for value in bars["mean"]]
    axes[1].barh(positions, bars["mean"], color=colours, height=0.62, zorder=2)
    axes[1].errorbar(bars["mean"], positions, xerr=(bars["mean"] - bars["lo"]), fmt="none",
                     ecolor=INK_SOFT, elinewidth=1.0, capsize=2.5, zorder=3)
    for y, (value, label) in enumerate(zip(bars["mean"], bars["label"], strict=True)):
        axes[1].annotate(f"{value:.1f}", xy=(value, y), xytext=(4, 0), textcoords="offset points",
                         va="center", fontsize=8.5, color=INK_SOFT)
    axes[1].set_yticks(positions, bars["label"], fontsize=8.5)
    axes[1].set_xlabel("distance after the goal moved")
    axes[1].set_title("Who kept up")
    axes[1].grid(axis="y", visible=False)
    strip(axes[1], left=False)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    figure.suptitle(title, x=0.01, ha="left")
    return _save(figure, path)


# -- 5. ablations ---------------------------------------------------------------------------------


def ablation_effects(summary: pd.DataFrame, path: Path, *, group: str, reference: str,
                     labels: dict[str, str], title: str, value: str = "near_fraction") -> Path:
    """Every condition as a signed distance from the reference cell: the campaign in one panel."""
    data = summary[summary["group"] == group].copy()
    if data.empty:
        raise ValueError(f"no runs for group {group}")
    base = data[data["case"] == reference][value].mean()
    stats_ = with_ci(data, ["case"], value).sort_values("mean")
    stats_["delta"] = stats_["mean"] - base
    stats_["label"] = stats_["case"].map(lambda case: labels.get(case, case))

    figure, axis = plt.subplots(figsize=(9.0, 0.42 * len(stats_) + 2.2), constrained_layout=True)
    positions = np.arange(len(stats_))
    colours = [POSITIVE if delta >= 0 else NEGATIVE for delta in stats_["delta"]]
    axis.barh(positions, stats_["delta"], color=colours, height=0.6, zorder=2)
    axis.errorbar(stats_["delta"], positions,
                  xerr=(stats_["mean"] - stats_["lo"]).to_numpy(), fmt="none", ecolor=INK_SOFT,
                  elinewidth=1.0, capsize=2.5, zorder=3)
    # Per-seed points: the reader sees the spread, not only the interval.
    for y, case in enumerate(stats_["case"]):
        seeds = data[data["case"] == case][value] - base
        axis.scatter(seeds, np.full(len(seeds), y), s=12, color=INK_SOFT, alpha=0.55, zorder=4)
    axis.axvline(0.0, color=AXIS, lw=1.2, zorder=1)
    axis.set_yticks(positions, stats_["label"], fontsize=9)
    axis.set_xlabel(f"change in {value.replace('_', ' ')} vs. the reference "
                    f"(reference = {base:.2f})")
    axis.grid(axis="y", visible=False)
    axis.set_title(title)
    strip(axis, left=False)
    axis.annotate("<- worse", xy=(0.02, -0.5 / len(stats_)), xycoords="axes fraction",
                  color=NEGATIVE, fontsize=9, fontweight="semibold", va="top")
    axis.annotate("better ->", xy=(0.98, -0.5 / len(stats_)), xycoords="axes fraction",
                  color=POSITIVE, fontsize=9, fontweight="semibold", va="top", ha="right")
    return _save(figure, path)


def paired_slopes(summary: pd.DataFrame, path: Path, *, groups: tuple[str, str],
                  labels: dict[str, str], names: tuple[str, str], title: str) -> Path:
    """The same conditions with a still goal and a moving one -- adaptivity as a slope."""
    figure, axis = plt.subplots(figsize=(6.4, 5.0), constrained_layout=True)
    palette = CATEGORICAL
    for index, (case, label) in enumerate(labels.items()):
        values = [summary[(summary["group"] == group) & (summary["case"] == case)]["near_fraction"]
                  for group in groups]
        if any(v.empty for v in values):
            continue
        colour = palette[index % len(palette)]
        axis.plot([0, 1], [values[0].mean(), values[1].mean()], color=colour, marker="o",
                  markersize=6, markeredgecolor="#fcfcfb", markeredgewidth=1.2)
        label_end(axis, 1, values[1].mean(), label, colour)
    axis.set_xticks([0, 1], names)
    axis.set_xlim(-0.15, 1.65)
    axis.set_ylabel("agents near the goal (fraction)")
    axis.set_title(title)
    strip(axis)
    return _save(figure, path)
