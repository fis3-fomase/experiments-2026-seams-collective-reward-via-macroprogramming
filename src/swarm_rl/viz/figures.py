"""The report's figures. One function per question the campaign asks.

Every figure is sized for the paper it goes into (``COL_W`` / ``FULL_W``) and carries no prose:
panels are tagged ``(a)``, ``(b)``, and what they mean belongs in the LaTeX caption. Series are
separated by colour *and* marker *and* dash, so a greyscale print still reads.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

from swarm_rl.viz.report import with_ci
from swarm_rl.viz.style import (
    AXIS,
    COL_W,
    CONTROL,
    FIELD_COLORS,
    INK,
    INK_SOFT,
    MARKERS,
    MUTED,
    NEGATIVE,
    POSITIVE,
    RADIUS_CONTEXT,
    RADIUS_RAMP,
    SIZE_COLORS,
    method_style,
    panel,
    save,
    strip,
)

FIELD_RAMP = LinearSegmentedColormap.from_list("field", FIELD_COLORS)
"""A ramp of its own, not the radius one: the two encode different quantities, and this one is
deliberately the quieter of the two."""

EMPHASISED_RADII = (5.0, 10.0, 15.0, 30.0)
"""Four radii carry colour; the others are drawn as grey context. Six blues are not separable."""


def _radius_style(radius: float) -> tuple[str, str, float, float]:
    """Colour, marker, linewidth and z-order for one radius: emphasised or context."""
    # float() matters: a radius read back as int would miss the tuple and silently go grey.
    if float(radius) in EMPHASISED_RADII:
        index = EMPHASISED_RADII.index(float(radius))
        return RADIUS_RAMP[index], MARKERS[index], 1.6, 3.0
    return RADIUS_CONTEXT, "", 1.0, 1.0


def _band(
    axis: Axes,
    frame: pd.DataFrame,
    metric: str,
    colour: str,
    bounds: tuple[float, float] | None = None,
) -> pd.Series:
    """Draw the 95 %% interval over seeds at every step, and return the mean to plot on top.

    A curve figure that shows only the mean is claiming a precision it did not measure: three to
    five seeds is what every cell has, and where they disagree the reader should see it.
    """
    stats_ = with_ci(frame, ["step"], metric, bounds=bounds).sort_values("step")
    axis.fill_between(
        stats_["step"], stats_["lo"], stats_["hi"], color=colour, alpha=0.15, lw=0, zorder=1.5
    )
    return stats_.set_index("step")["mean"]


# -- 1. scaling ----------------------------------------------------------------------------------


def _reach_lines(axis: Axes, data: pd.DataFrame, control: pd.DataFrame, x: str) -> None:
    """Near-goal fraction against ``x``, one line per swarm size, over the random band."""
    if not control.empty:
        level = control["near_fraction"]
        axis.axhspan(level.min(), level.max(), color=CONTROL, alpha=0.45, lw=0, zorder=0)
        axis.annotate(
            "random",
            xy=(0.02, level.max()),
            xycoords=("axes fraction", "data"),
            xytext=(0, 2),
            textcoords="offset points",
            color=INK_SOFT,
            fontsize=7.5,
        )
    for index, (size, colour) in enumerate(SIZE_COLORS.items()):
        subset = data[data["agents"] == size]
        if subset.empty:
            continue
        # Always aggregate over seeds by the *cell* (the radius that was configured); the
        # measured degree is an outcome, so it is averaged inside the cell, never grouped on.
        cell = with_ci(subset, ["communication_radius"], "near_fraction")
        cell[x] = (
            cell["communication_radius"]
            if x == "communication_radius"
            else subset.groupby("communication_radius")["final_mean_degree"]
            .mean()
            .reindex(cell["communication_radius"])
            .to_numpy()
        )
        cell = cell.sort_values(x)
        axis.fill_between(cell[x], cell["lo"], cell["hi"], color=colour, alpha=0.16, lw=0)
        axis.plot(
            cell[x],
            cell["mean"],
            color=colour,
            marker=MARKERS[index],
            markeredgecolor="white",
            label=f"{size} agents",
        )


def scaling(
    summary: pd.DataFrame,
    path: Path,
    *,
    groups: tuple[str, ...],
    control_groups: tuple[str, ...] = (),
) -> Path:
    """Does performance depend on the swarm size, or only on how many neighbours each agent has?"""
    data = summary[summary["group"].isin(groups)]
    control = summary[summary["group"].isin(control_groups)]
    figure, axes = plt.subplots(
        2, 1, figsize=(COL_W, 1.45 * 2 + 0.5), sharey=True, constrained_layout=True
    )

    for tag, axis, x, xlabel in (
        ("(a)", axes[0], "communication_radius", "communication radius (arena units)"),
        ("(b)", axes[1], "final_mean_degree", "neighbours per agent (measured)"),
    ):
        _reach_lines(axis, data, control, x)
        axis.set_xlabel(xlabel)
        axis.set_ylim(-0.03, 1.05)
        panel(axis, tag)
        strip(axis)
    axes[1].set_xscale("log")
    for axis in axes:
        axis.set_ylabel("near-goal fraction")
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=3,
        handletextpad=0.35,
        columnspacing=1.0,
    )
    return save(figure, path)


def reach_compact(
    summary: pd.DataFrame,
    path: Path,
    *,
    panels: dict[str, tuple[str, ...]],
    control_groups: tuple[str, ...] = (),
) -> Path:
    """The scaling figure in one row: one panel per world, against measured degree only.

    Degree is the axis on which the swarm sizes collapse, so it is the one worth the space; the
    configured radius is in the caption and in the full-size figure.
    """
    control = summary[summary["group"].isin(control_groups)]
    figure, axes = plt.subplots(
        1, len(panels), figsize=(COL_W, 1.85), sharey=True, constrained_layout=True
    )
    for index, (axis, (title, groups)) in enumerate(
        zip(np.atleast_1d(axes), panels.items(), strict=True)
    ):
        # The control was only run in the open arena; it is not a band for the walled one.
        _reach_lines(
            axis,
            summary[summary["group"].isin(groups)],
            control if index == 0 else control.iloc[:0],
            "final_mean_degree",
        )
        axis.set_xscale("log")
        axis.set_ylim(-0.03, 1.05)
        axis.set_xlabel("neighbours per agent")
        panel(axis, f"({'ab'[index]}) {title}")
        strip(axis)
    np.atleast_1d(axes)[0].set_ylabel("near-goal fraction")
    figure.legend(
        *np.atleast_1d(axes)[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=3,
        handletextpad=0.35,
        columnspacing=1.0,
    )
    return save(figure, path)


# -- 2. learning curves ------------------------------------------------------------------------


def learning_curves(
    curves: pd.DataFrame, path: Path, *, group: str, drift_at: int | None = None
) -> Path:
    """One facet per swarm size; inside a facet, one line per communication radius."""
    data = curves[curves["group"] == group]
    sizes = sorted(data["agents"].unique())
    # load_curves samples every 10th step, so the last one is 1990 and a plain xlim there
    # drops the 2000 tick off the end of the axis.
    step = int(np.diff(sorted(data["step"].unique())[:2])[0]) if data["step"].nunique() > 1 else 1
    last_step = data["step"].max() + step
    # Stacked, one column wide: side by side at this width each panel would get 1.75 in for a
    # 2000-step axis, which is not enough for its tick labels. Stacking gives the x axis the
    # whole column and costs height the figure would otherwise waste on a second y axis.
    figure, axes = plt.subplots(
        len(sizes),
        1,
        figsize=(COL_W, 1.55 * len(sizes) + 0.28),
        sharey=True,
        sharex=True,
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)

    for tag, axis, size in zip("abcdef", axes, sizes, strict=False):
        facet = data[data["agents"] == size]
        for radius in sorted(facet["communication_radius"].unique()):
            colour, marker, width, order = _radius_style(radius)
            cell = facet[facet["communication_radius"] == radius]
            if marker:
                series = _band(axis, cell, "near_fraction", colour, bounds=(0.0, 1.0))
            else:
                # The unemphasised radii are context; a band on them would be noise.
                series = cell.groupby("step")["near_fraction"].mean()
            offset = EMPHASISED_RADII.index(float(radius)) * 5 if marker else 0
            axis.plot(
                series.index,
                series.to_numpy(),
                color=colour,
                lw=width,
                zorder=order,
                marker=marker,
                markevery=(offset, 20),
                markeredgecolor="white",
            )
        axis.set_xlim(0, last_step)
        if drift_at:
            axis.axvline(drift_at, color=MUTED, lw=0.6, zorder=0.5)
            axis.annotate(
                "goal drifts",
                xy=(drift_at, 1.06),
                xytext=(2, 0),
                textcoords="offset points",
                color=INK_SOFT,
                fontsize=7.5,
                va="top",
            )
        panel(axis, f"({tag}) {int(size)} agents")
        axis.set_ylim(-0.03, 1.10)
        axis.set_ylabel("near-goal fraction")
        strip(axis)
    axes[-1].set_xlabel("simulation step")
    # A legend row under the panels rather than a label at each line end. At one column wide the
    # curves converge into the same few points, so the end labels had to be nudged apart and
    # given leader lines to say which was which -- and they cost 13 % of the x axis to sit in.
    present = sorted(set(data["communication_radius"]))
    shown = [r for r in EMPHASISED_RADII if r in present]
    handles = [
        Line2D(
            [],
            [],
            color=_radius_style(r)[0],
            marker=_radius_style(r)[1],
            lw=1.6,
            markeredgecolor="white",
        )
        for r in shown
    ]
    names = [f"r={r:.0f}" for r in shown]
    if any(float(r) not in EMPHASISED_RADII for r in present):
        handles.append(Line2D([], [], color=RADIUS_CONTEXT, lw=1.0))
        names.append("other")
    figure.legend(
        handles,
        names,
        loc="outside lower center",
        ncols=len(handles),
        handletextpad=0.35,
        columnspacing=1.0,
    )
    return save(figure, path)


# -- 3. the arena ---------------------------------------------------------------------------------


def arena_panels(
    runs: list[tuple[str, Path]], path: Path, *, columns: int | None = None, key: bool = True
) -> Path:
    """Where the swarm actually ended up, with the communication radius drawn to scale.

    Laid out as a near-square grid at one column wide rather than a full-width row: four panels
    in a row across 7.16 in and four in a 2x2 across 3.5 in give almost the same square, but the
    grid costs half the page and leaves the dots and labels readable instead of decorative.

    ``columns`` overrides the near-square default, which is what a three-panel variant needs:
    ``ceil(sqrt(3))`` is 2, so the default would leave a blank cell. ``key`` draws the legend;
    turn it off for the second of two arenas printed together, where it would only repeat
    itself and cost a row of height the compact variant exists to save.
    """
    columns = columns or int(np.ceil(np.sqrt(len(runs))))
    rows = int(np.ceil(len(runs) / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        sharex=True,
        sharey=True,
        constrained_layout=True,
        figsize=(COL_W, COL_W / columns * rows + 0.42),
    )
    axes = np.atleast_1d(axes).ravel()
    for spare in axes[len(runs) :]:
        spare.set_visible(False)
    # One colour scale for every panel, or the shading would mean a different thing in each.
    finite = [
        f[np.isfinite(f)]
        for f in (np.load(Path(d) / "snapshots.npz")["field"][-1] for _, d in runs)
    ]
    vmax = float(np.percentile(np.concatenate([f for f in finite if f.size]), 95)) or 1.0
    for axis, (label, run_dir) in zip(axes, runs, strict=False):
        data = np.load(Path(run_dir) / "snapshots.npz")
        positions, field = data["positions"][-1], data["field"][-1]
        sources, goal = data["sources"][-1].astype(bool), np.atleast_2d(data["goal"])[-1]
        width, height = data["environment_size"]
        config = pd.read_json(Path(run_dir) / "config.json", typ="series")["simulation"]
        radius = float(config["communication_radius"])

        for x_min, y_min, x_max, y_max in config["obstacles"]:
            axis.add_patch(
                Rectangle(
                    (x_min, y_min),
                    x_max - x_min,
                    y_max - y_min,
                    facecolor="#dedcd3",
                    edgecolor="none",
                    zorder=1,
                )
            )
        reached = np.isfinite(field)
        axis.scatter(
            positions[~reached, 0], positions[~reached, 1], s=16.0, color=CONTROL, lw=0, zorder=2
        )
        if reached.any():
            axis.scatter(
                positions[reached, 0],
                positions[reached, 1],
                s=18.0,
                lw=0,
                zorder=3,
                c=field[reached],
                cmap=FIELD_RAMP,
                vmin=0.0,
                vmax=vmax,
            )
        # Ring, not fill: it has to mark the agent without hiding the shading underneath, which
        # is the other thing the panel is for.
        axis.scatter(
            positions[sources, 0],
            positions[sources, 1],
            s=26.0,
            facecolors="none",
            edgecolors=NEGATIVE,
            linewidths=0.55,
            zorder=4,
        )
        # White edge: by r = 20 the source rings are dense enough to swallow it.
        axis.scatter(
            *goal, marker="*", s=130, color=NEGATIVE, edgecolors="white", linewidths=0.6, zorder=5
        )

        # The communication radius, drawn to scale in the corner: the figure's own scale bar.
        # Outline only: a translucent white disc would bleach whatever wall it sits on and
        # read as a second, paler obstacle.
        anchor = np.array([0.10 * width + radius, 0.10 * height + radius])
        axis.add_patch(Circle(anchor, radius, facecolor="none", edgecolor=INK, lw=0.8, zorder=7))
        axis.plot(
            [anchor[0], anchor[0] + radius], [anchor[1], anchor[1]], color=INK, lw=0.8, zorder=7
        )

        axis.set_xlim(0, width)
        axis.set_ylim(0, height)
        axis.set_box_aspect(1)
        axis.set_title(label, fontsize=9.5, loc="center", pad=2.0)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.grid(False)
        for side in axis.spines.values():
            side.set_color(AXIS)
            side.set_linewidth(0.5)
    # No colourbar. By the last frame nearly every agent that heard anything sits at the goal
    # with an estimate near zero, so the scale has almost nothing left to separate and its exact
    # numbers are not what the panel is for -- "light is near" in the caption covers it. What the
    # panel *is* for is who arrived, who never heard anything, and where the walls are.
    # Those are what the key names.
    if not key:
        return save(figure, path)
    figure.legend(
        handles=[
            Line2D([], [], ls="", marker="*", ms=11, color=NEGATIVE, label="goal"),
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=7.5,
                mfc="none",
                mec=NEGATIVE,
                mew=1.1,
                label="senses the goal",
            ),
            Line2D([], [], ls="", marker="o", ms=6, color=CONTROL, label="never reached"),
        ],
        loc="outside upper center",
        ncols=3,
        fontsize=9,
        handletextpad=0.35,
        columnspacing=0.9,
    )
    return save(figure, path)


# -- 4. adaptivity --------------------------------------------------------------------------------


def adaptivity(
    summary: pd.DataFrame, curves: pd.DataFrame, path: Path, *, cases: dict[str, str], drift_at: int
) -> Path:
    """When the goal moves, who follows it? Tracking error over time, and the cost of the move."""
    figure, axes = plt.subplots(
        2, 1, figsize=(COL_W, 3.15), constrained_layout=True, height_ratios=[1.35, 1.0]
    )

    for index, (case, label) in enumerate(cases.items()):
        facet = curves[curves["case"] == case]
        if facet.empty:
            continue
        colour, marker, dash = method_style(case)
        series = _band(axes[0], facet, "true_distance_mean", colour, bounds=(0.0, float("inf")))
        axes[0].plot(
            series.index,
            series.to_numpy(),
            color=colour,
            label=label,
            ls=dash,
            marker=marker,
            markevery=(index * 4, 24),
            markeredgecolor="white",
        )
    if drift_at:
        # Headroom first, or the annotation lands on top of whichever curve tops the panel.
        axes[0].set_ylim(top=axes[0].get_ylim()[1] * 1.10)
        axes[0].axvline(drift_at, color=MUTED, lw=0.6, zorder=0.5)
        axes[0].annotate(
            "goal moves",
            xy=(drift_at, axes[0].get_ylim()[1]),
            xytext=(2, -2),
            textcoords="offset points",
            color=INK_SOFT,
            fontsize=7.5,
            va="top",
        )
    axes[0].set_xlabel("simulation step")
    axes[0].set_ylabel("distance to the goal")
    panel(axes[0], "(a)")
    strip(axes[0])

    cost = summary[summary["case"].isin(cases)].copy()
    cost["label"] = cost["case"].map(cases)
    bars = with_ci(cost, ["label"], "post_drift_distance").sort_values("mean")
    positions = np.arange(len(bars))
    # "Kept up" is a real threshold, not a ranking: within half again the best result.
    kept_up = bars["mean"].min() * 1.5
    colours = [POSITIVE if value <= kept_up else NEGATIVE for value in bars["mean"]]
    axes[1].barh(positions, bars["mean"], color=colours, height=0.6, zorder=2)
    axes[1].errorbar(
        bars["mean"],
        positions,
        xerr=(bars["mean"] - bars["lo"]),
        fmt="none",
        ecolor=INK_SOFT,
        elinewidth=0.6,
        capsize=1.5,
        zorder=3,
    )
    # Anchored past the whisker, not at the bar end, or the widest interval prints over it.
    for y, (value, high) in enumerate(zip(bars["mean"], bars["hi"], strict=True)):
        axes[1].annotate(
            f"{value:.1f}",
            xy=(high, y),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.5,
            color=INK_SOFT,
        )
    axes[1].set_yticks(positions, bars["label"])
    axes[1].set_xlim(0, bars["hi"].max() * 1.18)
    axes[1].set_xlabel("distance after the goal moved")
    panel(axes[1], "(b)")
    axes[1].grid(axis="y", visible=False)
    strip(axes[1], left=False)
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=2,
        handletextpad=0.35,
        columnspacing=1.0,
    )
    return save(figure, path)


def adaptivity_compact(
    curves: pd.DataFrame, path: Path, *, cases: dict[str, str], drift_at: int
) -> Path:
    """Who follows a goal that moves, as one short panel of near-goal fraction over time.

    Panel (b) of ``adaptivity`` restates the last 200 steps of (a) as bars, and the ablation
    figure restates them again as deltas; one curve per condition carries all of it.
    """
    figure, axis = plt.subplots(figsize=(COL_W, 1.95), constrained_layout=True)
    for index, (case, label) in enumerate(cases.items()):
        facet = curves[curves["case"] == case]
        if facet.empty:
            continue
        colour, marker, dash = method_style(case)
        series = _band(axis, facet, "near_fraction", colour, bounds=(0.0, 1.0))
        axis.plot(
            series.index,
            series.to_numpy(),
            color=colour,
            label=label,
            ls=dash,
            marker=marker,
            markevery=(index * 4, 24),
            markeredgecolor="white",
        )
    axis.axvline(drift_at, color=MUTED, lw=0.6, zorder=0.5)
    axis.annotate(
        "goal starts drifting",
        xy=(drift_at, 1.10),
        xytext=(2, 0),
        textcoords="offset points",
        color=INK_SOFT,
        fontsize=7.5,
        va="top",
    )
    axis.set_xlim(0, curves["step"].max() + 10)
    axis.set_ylim(-0.03, 1.10)
    axis.set_xlabel("simulation step")
    axis.set_ylabel("near-goal fraction")
    strip(axis)
    # One row: short handles and tight spacing keep every condition on a single line.
    figure.legend(
        *axis.get_legend_handles_labels(),
        loc="outside lower center",
        ncols=len(cases),
        handlelength=1.6,
        handletextpad=0.3,
        columnspacing=0.7,
        fontsize=6.5,
    )
    return save(figure, path)


# -- 5. ablations ---------------------------------------------------------------------------------


def ablation_effects(
    summary: pd.DataFrame,
    path: Path,
    *,
    group: str,
    reference: str,
    labels: dict[str, str],
    cases: tuple[str, ...] = (),
    value: str = "near_fraction",
) -> Path:
    """Conditions as a signed distance from the reference cell.

    ``cases`` narrows the panel to a chosen few. The reference is always included, since the
    zero line is defined by it; the full set of conditions is a table, not a figure.
    """
    data = summary[summary["group"] == group].copy()
    if data.empty:
        raise ValueError(f"no runs for group {group}")
    base = data[data["case"] == reference][value].mean()
    if cases:
        data = data[data["case"].isin({reference, *cases})]
    stats_ = with_ci(data, ["case"], value).sort_values("mean")
    stats_["delta"] = stats_["mean"] - base
    stats_["label"] = stats_["case"].map(lambda case: labels.get(case, case))

    figure, axis = plt.subplots(
        figsize=(COL_W, 0.165 * len(stats_) + 0.62), constrained_layout=True
    )
    positions = np.arange(len(stats_))
    colours = [POSITIVE if delta >= 0 else NEGATIVE for delta in stats_["delta"]]
    axis.barh(positions, stats_["delta"], color=colours, height=0.6, zorder=2)
    axis.errorbar(
        stats_["delta"],
        positions,
        xerr=(stats_["mean"] - stats_["lo"]).to_numpy(),
        fmt="none",
        ecolor=INK_SOFT,
        elinewidth=0.6,
        capsize=1.5,
        zorder=3,
    )
    # Per-seed points: the reader sees the spread, not only the interval.
    for y, case in enumerate(stats_["case"]):
        seeds = data[data["case"] == case][value] - base
        axis.scatter(seeds, np.full(len(seeds), y), s=3, color=INK, alpha=0.55, lw=0, zorder=4)
    axis.axvline(0.0, color=AXIS, lw=0.7, zorder=1)
    axis.set_yticks(positions, stats_["label"])
    axis.set_ylim(-0.7, len(stats_) - 0.3)
    axis.set_xlabel(f"change in {value.replace('_', ' ')} (reference = {base:.2f})")
    axis.grid(axis="y", visible=False)
    strip(axis, left=False)
    return save(figure, path)


# -- 6. training regimes --------------------------------------------------------------------------


def regime_curves(
    curves: pd.DataFrame,
    path: Path,
    *,
    training: Sequence[tuple[str, str]],
    deployment: Sequence[tuple[str, str]],
    labels: dict[str, str],
    control: tuple[str, str] | None = None,
    moving_group: str = "",
) -> Path:
    """DTDE against CTDE: what each regime learns online, and what survives being frozen.

    Panel (b) is not decoration. Every graph-network condition sits at a near-goal fraction of
    zero, so (a) cannot separate them; the distance the swarm actually settles at can.
    """
    figure, axes = plt.subplots(
        3, 1, figsize=(COL_W, 1.3 * 3 + 0.55), sharex=True, constrained_layout=True
    )

    def draw(
        axis: Axes,
        group: str,
        case: str,
        metric: str,
        index: int,
        dash: object = None,
    ) -> pd.Series | None:
        facet = curves[(curves["group"] == group) & (curves["case"] == case)]
        if facet.empty:
            return None
        colour, marker, default_dash = method_style(case)
        # A distance cannot be negative: with three seeds the raw Student-t interval
        # reaches -90, which is not a claim about the world, it is the axis being
        # rescaled by an impossible number.
        bounds = (0.0, 1.0) if metric == "near_fraction" else (0.0, float("inf"))
        series = _band(axis, facet, metric, colour, bounds=bounds)
        axis.plot(
            series.index,
            series.to_numpy(),
            color=colour,
            ls=default_dash if dash is None else dash,
            marker=marker,
            markevery=(index * 4, 26),
            markeredgecolor="white",
        )
        return series

    if control is not None:
        band = curves[(curves["group"] == control[0]) & (curves["case"] == control[1])]
        for axis, metric in ((axes[0], "near_fraction"), (axes[1], "true_distance_mean")):
            if band.empty:
                continue
            level = band.groupby("step")[metric].mean()
            axis.axhspan(level.min(), level.max(), color=CONTROL, alpha=0.45, lw=0, zorder=0)
            axis.annotate(
                "random",
                xy=(0.02, level.max()),
                xycoords=("axes fraction", "data"),
                xytext=(0, 2),
                textcoords="offset points",
                color=INK_SOFT,
                fontsize=7.5,
            )

    for index, (group, case) in enumerate(training):
        draw(axes[0], group, case, "near_fraction", index)
        draw(axes[1], group, case, "true_distance_mean", index)
    for index, (group, case) in enumerate(deployment):
        draw(
            axes[2],
            group,
            case,
            "near_fraction",
            index,
            dash="--" if group == moving_group else "-",
        )

    axes[0].set_ylabel("near-goal fraction")
    axes[0].set_ylim(-0.03, 1.05)
    axes[1].set_ylabel("distance to the goal")
    axes[2].set_ylabel("near-goal fraction")
    axes[2].set_ylim(-0.03, 1.05)
    for tag, axis in zip(("(a)", "(b)", "(c)"), axes, strict=True):
        panel(axis, tag)
        strip(axis)
    axes[-1].set_xlabel("simulation step")
    # Panel (c) draws each regime twice, so the dash carries the world, not the identity.
    axes[2].legend(
        handles=[
            Line2D([], [], color=MUTED, ls="-", label="trained world"),
            Line2D([], [], color=MUTED, ls="--", label="goal drifts"),
        ],
        loc="upper right",
    )

    seen, handles, names = set(), [], []
    for group, case in [*training, *deployment]:
        if case in seen or curves[(curves["group"] == group) & (curves["case"] == case)].empty:
            continue
        seen.add(case)
        colour, marker, dash = method_style(case)
        handles.append(
            Line2D([], [], color=colour, ls=dash, marker=marker, markeredgecolor="white")
        )
        names.append(labels.get(case, case))
    figure.legend(
        handles,
        names,
        loc="outside lower center",
        ncols=min(len(handles), 3),
        handletextpad=0.35,
        columnspacing=1.0,
    )
    return save(figure, path)
