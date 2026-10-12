"""Animate a run: agents coloured by the value the collective computation gave them."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from swarm_rl.viz.style import AXIS, CONTROL, INK, NEGATIVE, RADIUS_RAMP

MOTION_RAMP = LinearSegmentedColormap.from_list("field_motion", RADIUS_RAMP)
"""Green near the goal to dark purple far from it. Not the arena figures' ramp: there the
shading is a detail behind the final positions and is deliberately quiet, here the
wavefront leaving the sources *is* what there is to watch."""

WRITERS = {".gif": "pillow", ".mp4": "ffmpeg"}
"""A GIF renders inline in a GitHub README; an .mp4 in the repo only ever becomes a link. Both
are offered because the mp4 is a fraction of the size and is the one worth putting in a talk."""


def animate_run(
    run_dir: str | Path,
    output: str | Path | None = None,
    fps: int = 12,
    stride: int = 1,
    size: float = 4.8,
    dpi: int = 100,
) -> Path:
    """Render ``snapshots.npz`` to a GIF or an MP4, chosen by the output suffix."""
    run_dir = Path(run_dir)
    destination = Path(output) if output else run_dir / "swarm.gif"
    if destination.suffix not in WRITERS:
        raise ValueError(
            f"unsupported animation format {destination.suffix!r}; "
            f"expected one of {sorted(WRITERS)}"
        )

    data = np.load(run_dir / "snapshots.npz")
    frames = slice(None, None, stride)
    positions, field = data["positions"][frames], data["field"][frames]
    sources, steps = data["sources"][frames], data["steps"][frames]
    goal = np.atleast_2d(data["goal"])
    width, height = data["environment_size"]

    reached = np.isfinite(field)
    finite = field[reached]
    vmax = float(np.percentile(finite, 95)) if finite.size else 1.0

    figure, axis = plt.subplots(figsize=(size, size), dpi=dpi)
    # The walls live in the config, not in the snapshots. Without them the obstacle runs show
    # agents steering around nothing.
    config = pd.read_json(run_dir / "config.json", typ="series")["simulation"]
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
    axis.set_xlim(0, width)
    axis.set_ylim(0, height)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    for side in axis.spines.values():
        side.set_color(AXIS)

    # Agents the field never reached are not "very far", they have no information at all, so they
    # get their own grey rather than the dark end of the distance ramp.
    unreached = axis.scatter([], [], s=18, color=CONTROL, lw=0, zorder=2)
    swarm = axis.scatter(
        positions[0, :, 0],
        positions[0, :, 1],
        c=field[0],
        cmap=MOTION_RAMP,
        vmin=0.0,
        vmax=vmax,
        s=20,
        lw=0,
        zorder=3,
    )
    source_dots = axis.scatter(
        [], [], s=46, facecolors="none", edgecolors=NEGATIVE, linewidths=1.0, zorder=4
    )
    goal_dot = axis.scatter(
        [goal[0, 0]],
        [goal[0, 1]],
        marker="*",
        s=160,
        color=NEGATIVE,
        edgecolors="white",
        linewidths=0.8,
        zorder=5,
    )
    title = axis.set_title("", fontsize=11, color=INK, loc="left")

    def draw(index: int):
        seen = reached[frames][index]
        unreached.set_offsets(positions[index][~seen] if (~seen).any() else np.empty((0, 2)))
        swarm.set_offsets(positions[index][seen] if seen.any() else np.empty((0, 2)))
        swarm.set_array(field[index][seen])
        source = sources[index].astype(bool)
        source_dots.set_offsets(positions[index][source] if source.any() else np.empty((0, 2)))
        goal_dot.set_offsets(goal[min(index * stride, len(goal) - 1)][None, :])
        title.set_text(f"step {int(steps[index])}")
        return unreached, swarm, source_dots, goal_dot, title

    movie = FuncAnimation(figure, draw, frames=len(steps), blit=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if WRITERS[destination.suffix] == "ffmpeg":
        # yuv420p is what browsers and slide software will actually play back.
        writer = FFMpegWriter(fps=fps, extra_args=["-pix_fmt", "yuv420p"])
    else:
        writer = PillowWriter(fps=fps)
    movie.save(destination, writer=writer)
    plt.close(figure)
    return destination
