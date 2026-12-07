"""The paper's campaign figures: the arenas across radii and the adaptivity curve.

Every figure is sized for the paper it goes into (``COL_W``) and carries no prose. Series are
separated by colour *and* marker *and* dash, so a greyscale print still reads.
"""

from __future__ import annotations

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
    MUTED,
    NEGATIVE,
    method_style,
    save,
    strip,
)

FIELD_RAMP = LinearSegmentedColormap.from_list("field", FIELD_COLORS)
DRIFT_LABEL_Y = 0.68
"""Height of the drift label, left of the rule: the empty band between the converged curve and
the others, where it covers no data."""
"""A ramp of its own, deliberately quiet so it does not outshout who arrived and where the walls
are."""


def _band(
    axis: Axes,
    frame: pd.DataFrame,
    metric: str,
    colour: str,
    bounds: tuple[float, float] | None = None,
) -> pd.Series:
    """Draw the 95 % interval over seeds at every step, and return the mean to plot on top.

    A curve figure that shows only the mean is claiming a precision it did not measure: three to
    five seeds is what every cell has, and where they disagree the reader should see it.
    """
    stats_ = with_ci(frame, ["step"], metric, bounds=bounds).sort_values("step")
    axis.fill_between(
        stats_["step"], stats_["lo"], stats_["hi"], color=colour, alpha=0.15, lw=0, zorder=1.5
    )
    return stats_.set_index("step")["mean"]


def arena_panels(
    runs: list[tuple[str, Path]],
    path: Path,
    *,
    columns: int | None = None,
    key: bool = True,
    width: float = COL_W,
    text: float = 9.5,
    key_room: float = 0.0,
) -> Path:
    """Where the swarm actually ended up, with the communication radius drawn to scale.

    ``columns`` overrides the near-square default, which is what a three-panel variant needs:
    ``ceil(sqrt(3))`` is 2, so the default would leave a blank cell. ``key`` draws the legend;
    turn it off for the second of two arenas printed together, where it would only repeat
    itself and cost a row of height the compact variant exists to save.

    ``width`` (in) and ``text`` (pt) let a figure that LaTeX scales down keep legible titles;
    ``key_room`` (in) is the extra height a larger key needs, so every panel keeps the square
    that ``width / columns`` gives it and two arenas stacked in print stay aligned.
    """
    columns = columns or int(np.ceil(np.sqrt(len(runs))))
    rows = int(np.ceil(len(runs) / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        sharex=True,
        sharey=True,
        constrained_layout=True,
        figsize=(width, width / columns * rows + 0.42 + (key_room if key else 0.0)),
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
        axis.set_title(label, fontsize=text, loc="center", pad=2.0)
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
        fontsize=text - 0.5,
        handletextpad=0.35,
        columnspacing=0.9,
    )
    return save(figure, path)


def adaptivity_compact(
    curves: pd.DataFrame,
    path: Path,
    *,
    cases: dict[str, str],
    drift_at: int,
    height: float = 1.95,
) -> Path:
    """Who follows a goal that moves, as one short panel of near-goal fraction over time.

    ``height`` (in) is the printed height: the figure is drawn at its natural size, one column
    wide, so the text prints at the size the style sets rather than scaled down.
    """
    figure, axis = plt.subplots(figsize=(COL_W, height), constrained_layout=True)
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
        xy=(drift_at, DRIFT_LABEL_Y),
        xytext=(-3, 0),
        textcoords="offset points",
        color=INK_SOFT,
        fontsize=7.5,
        ha="right",
        va="center",
    )
    axis.set_xlim(0, curves["step"].max() + 10)
    axis.set_ylim(-0.03, 1.10)
    axis.set_xlabel("simulation step")
    axis.set_ylabel("$F$")
    strip(axis)
    # One row: short handles and tight spacing keep every condition on a single line.
    figure.legend(
        *axis.get_legend_handles_labels(),
        loc="outside lower center",
        ncols=len(cases),
        handlelength=1.6,
        handletextpad=0.3,
        columnspacing=0.7,
        fontsize=7,
    )
    return save(figure, path)
