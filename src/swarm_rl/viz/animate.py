"""Animate a run: agents coloured by the value the collective computation gave them."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter


def animate_run(run_dir: str | Path, output: str | Path | None = None, fps: int = 12) -> Path:
    """Render ``snapshots.npz`` to a GIF."""
    run_dir = Path(run_dir)
    data = np.load(run_dir / "snapshots.npz")
    positions, field, sources = data["positions"], data["field"], data["sources"]
    steps, goal = data["steps"], data["goal"]
    width, height = data["environment_size"]

    # Unreached agents have an infinite estimate; colour them at the top of the scale.
    finite = field[np.isfinite(field)]
    vmax = float(np.percentile(finite, 95)) if finite.size else 1.0
    colours = np.where(np.isfinite(field), field, vmax)

    figure, axis = plt.subplots(figsize=(7, 7))
    axis.set_xlim(0, width)
    axis.set_ylim(0, height)
    axis.set_aspect("equal")
    scatter = axis.scatter(positions[0, :, 0], positions[0, :, 1], c=colours[0],
                           cmap="viridis_r", vmin=0, vmax=vmax, s=28, edgecolors="none")
    source_dots = axis.scatter([], [], s=60, facecolors="none", edgecolors="red", linewidths=1.4,
                               label="field source (senses the goal)")
    # One goal position per frame: with a drifting goal the star has to move with it.
    goal = np.atleast_2d(goal)
    goal_dot = axis.scatter([goal[0, 0]], [goal[0, 1]], marker="*", s=260, color="crimson",
                            label="goal", zorder=5)
    axis.legend(loc="upper left", fontsize=8)
    figure.colorbar(scatter, ax=axis, label="Phyelds distance estimate")
    title = axis.set_title("")

    def draw(frame_index: int):
        scatter.set_offsets(positions[frame_index])
        scatter.set_array(colours[frame_index])
        source_mask = sources[frame_index].astype(bool)
        source_dots.set_offsets(
            positions[frame_index][source_mask] if source_mask.any() else np.empty((0, 2))
        )
        goal_dot.set_offsets(goal[min(frame_index, len(goal) - 1)][None, :])
        title.set_text(f"step {int(steps[frame_index])}")
        return scatter, source_dots, goal_dot, title

    animation = FuncAnimation(figure, draw, frames=len(steps), blit=False)
    destination = Path(output) if output else run_dir / "swarm.gif"
    animation.save(destination, writer=PillowWriter(fps=fps))
    plt.close(figure)
    return destination
