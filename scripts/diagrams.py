#!/usr/bin/env python
"""The paper's field diagram: the reward we want, the device network, the field it computes.

    uv run python scripts/diagrams.py            # -> reports/diagrams/fields.{pdf,png}
                                                 #    and fields-{reward,network,field}.{pdf,png}

Nothing is drawn by hand: every value comes from running the program the experiments use
(``collective_reward``) on a small walled deployment, one synchronous round at a time.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import mesa
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle
from phyelds.mesa import AggregateRuntime

from swarm_rl.fields import collective_reward
from swarm_rl.fields.gradient import field_output_from
from swarm_rl.simulation.environment import Environment
from swarm_rl.viz.figures import FIELD_RAMP
from swarm_rl.viz.style import (
    AXIS,
    COL_W,
    CONTROL,
    GRID,
    INK,
    NEGATIVE,
    PDF_METADATA,
    POSITIVE,
    save,
    use_report_style,
)

SIDE, RADIUS, WALL = 30.0, 6.0, (0.0, 14.0, 21.0, 16.0)

ENV = Environment(
    width=SIDE,
    height=SIDE,
    goal=np.array([4.0, 26.0]),
    goal_sensing_radius=4.0,
    goal_region_radius=4.0,
    communication_radius=RADIUS,
    max_speed=1.0,
    dt=1.0,
    obstacles=np.array([WALL]),
    obstacle_sensing_radius=2.5,
)
MIN_DEVICE_CLEARANCE = 0.3
"""Jittered devices closer than this to the wall are dropped, so none sits inside it."""
REWARD_PANEL = 0
"""The reward panel comes first and draws no radio links; the network and field panels do."""
NETWORK_PANEL = 1
PANEL_NAMES = ("reward", "network", "field")
"""Suffixes of the per-panel files, one per subplot, written beside the combined figure."""
FRAME_WIDTH_PT = 0.5
"""Line width of each panel's frame."""
POINTS_PER_INCH = 72
PANEL_PAD_INCHES = FRAME_WIDTH_PT / POINTS_PER_INCH
"""Margin around each cropped panel: enough to keep the frame, too little to reach the title."""
REWARD_RAMP = LinearSegmentedColormap.from_list("reward", (NEGATIVE, "#eeeeee", POSITIVE))


def deployment(seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    axis = np.linspace(1.5, SIDE - 1.5, 9)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    points = grid + rng.uniform(-1.0, 1.0, grid.shape)
    return points[[ENV.clearance(p) > MIN_DEVICE_CLEARANCE for p in points]]


def links(points: np.ndarray) -> np.ndarray:
    """Same rule as ``SwarmModel.update_neighborhoods``: within radius, and not through a wall."""
    adjacency = np.linalg.norm(points[:, None] - points[None], axis=-1) <= RADIUS
    adjacency &= ~ENV.occluded_links(points)
    np.fill_diagonal(adjacency, False)
    return adjacency


def converged(points: np.ndarray, rounds: int = 60) -> np.ndarray:
    """The field after ``rounds`` synchronous rounds of ``collective_reward`` on ``points``."""
    adjacency = links(points)
    model = mesa.Model(rng=0)
    devices = [mesa.Agent(model) for _ in points]
    index = {device.unique_id: i for i, device in enumerate(devices)}

    def neighbours(device: mesa.Agent) -> list[mesa.Agent]:
        return [devices[j] for j in np.flatnonzero(adjacency[index[device.unique_id]])]

    def sensors(device: mesa.Agent) -> dict:
        point = points[index[device.unique_id]]
        return {
            "position": (float(point[0]), float(point[1])),
            "goal": ENV.senses_goal(point),
            "obstacle": ENV.senses_obstacle(point),
        }

    runtime = AggregateRuntime(collective_reward(), neighbors=neighbours, sensors=sensors)
    for _ in range(rounds):
        runtime.run_round(devices)
    return np.array([field_output_from(runtime.outputs[d.unique_id]).distance for d in devices])


def probe(points: np.ndarray, distance: np.ndarray, q: np.ndarray) -> float:
    """d at a virtual device at q: one round of Eq. (gradient) against the converged field."""
    if ENV.senses_obstacle(q):
        return float("inf")
    if ENV.senses_goal(q):
        return 0.0
    reach = np.linalg.norm(points - q, axis=1)
    visible = (reach <= RADIUS) & ~ENV.occluded_links(np.vstack([q, points]))[0, 1:]
    return float((distance[visible] + reach[visible]).min()) if visible.any() else float("inf")


def reward_field(
    points: np.ndarray, distance: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The reward sampled on a regular grid, as if a device stood on every cell.

    Per cell: the best reward a unit step can earn, clip(d(q) - d(q + u)), the heading u that
    earns it (zero where no step pays), and d(q) itself, the potential the reward climbs. It
    samples 16 headings rather than the learners' 4 moves: the figure shows the field's
    direction, not the action set.
    """
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    headings = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    centres = np.arange(0.5, SIDE, 1.0)
    gain = np.empty((len(centres), len(centres)))
    heading = np.zeros((len(centres), len(centres), 2))
    level = np.full((len(centres), len(centres)), np.inf)
    for row, y in enumerate(centres):
        for col, x in enumerate(centres):
            q = np.array([x, y])
            here = level[row, col] = probe(points, distance, q)
            if not np.isfinite(here):
                gain[row, col] = -1.0
                continue
            there = np.array([probe(points, distance, ENV.clip_position(q + u)) for u in headings])
            gains = np.clip(here - there, -1.0, 1.0)
            gain[row, col] = gains.max()
            if gains.max() > 0.0:
                heading[row, col] = headings[gains.argmax()]
    return gain, heading, level


def draw(
    points: np.ndarray, distance: np.ndarray, level: np.ndarray, heading: np.ndarray, path: Path
) -> Path:
    figure, axes = plt.subplots(1, 3, figsize=(COL_W, COL_W / 3 + 0.2), constrained_layout=True)
    sources = np.array([ENV.senses_goal(p) for p in points])
    reached = np.isfinite(distance)
    edges = np.argwhere(np.triu(links(points)))
    titles = (r"(a) reward", "(b) network", r"(c) field $d_i$")
    for index, (axis, title) in enumerate(zip(axes, titles, strict=True)):
        x_min, y_min, x_max, y_max = WALL
        axis.add_patch(
            Rectangle(
                (x_min, y_min),
                x_max - x_min,
                y_max - y_min,
                facecolor="#dedcd3",
                edgecolor="none",
                zorder=4,
            )
        )
        if index != REWARD_PANEL:
            axis.add_collection(
                LineCollection(
                    points[edges],
                    colors=AXIS if index == NETWORK_PANEL else GRID,
                    linewidths=0.4,
                    zorder=2,
                )
            )
        axis.scatter(
            *ENV.goal,
            marker="*",
            s=70,
            color=NEGATIVE,
            edgecolors="white",
            linewidths=0.5,
            zorder=6,
        )
        axis.set_xlim(0, SIDE)
        axis.set_ylim(0, SIDE)
        axis.set_box_aspect(1)
        axis.set_title(title, fontsize=8, loc="left", pad=2.0)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.grid(False)
        for side in axis.spines.values():
            side.set_color(AXIS)
            side.set_linewidth(FRAME_WIDTH_PT)
    reward, network, field = axes
    network.scatter(*points.T, s=6, color=INK, lw=0, zorder=3)
    network.scatter(
        *points[sources].T, s=16, facecolors="none", edgecolors=NEGATIVE, linewidths=0.6, zorder=5
    )
    field.scatter(*points[~reached].T, s=7, color=CONTROL, lw=0, zorder=3)
    field.scatter(
        *points[reached].T,
        s=8,
        c=distance[reached],
        cmap=FIELD_RAMP,
        vmin=0.0,
        vmax=float(distance[reached].max()),
        lw=0,
        zorder=3,
    )
    edges_1d = np.arange(0.0, SIDE + 1.0, 1.0)
    # Shade by -d: blue at the goal, fading with distance. Unreached cells take the shade of the
    # nearest reached one: the barrier drawn below covers them, so the penalty zone reads as one
    # solid band rather than as cells, with no seam where a cell outruns its rounded edge.
    reached_cells = np.isfinite(level)
    shade = 1.0 - level / level[reached_cells].max()
    cells = np.argwhere(np.ones_like(level, dtype=bool))
    known = np.argwhere(reached_cells)
    nearest = known[((cells[:, None, :] - known[None, :, :]) ** 2).sum(axis=-1).argmin(axis=1)]
    shade = shade[tuple(nearest.T)].reshape(level.shape)
    reward.pcolormesh(
        edges_1d,
        edges_1d,
        shade,
        cmap=REWARD_RAMP,
        vmin=-1.0,
        vmax=1.0,
        shading="flat",
        alpha=0.45,
        lw=0,
        zorder=1,
    )
    # The barrier: every point within sensing range of the wall, where the program branches out
    # and the reward is the -1 penalty. That set is the wall's Minkowski sum with a disc, i.e. a
    # rectangle padded, and rounded, by the sensing radius.
    x_min, y_min, x_max, y_max = WALL
    sensing = ENV.obstacle_sensing_radius
    reward.add_patch(
        FancyBboxPatch(
            (x_min, y_min),
            x_max - x_min,
            y_max - y_min,
            boxstyle=f"round,pad={sensing},rounding_size={sensing}",
            facecolor=NEGATIVE,
            edgecolor="none",
            zorder=3,
        )
    )
    grid_x, grid_y = np.meshgrid(np.arange(0.5, SIDE, 1.0), np.arange(0.5, SIDE, 1.0))
    sub = (slice(1, None, 3), slice(1, None, 3))
    moving = np.abs(heading[sub]).sum(axis=-1) > 0  # no arrow where no step pays
    reward.quiver(
        grid_x[sub][moving],
        grid_y[sub][moving],
        heading[sub][moving, 0],
        heading[sub][moving, 1],
        color=INK,
        angles="xy",
        scale_units="xy",
        scale=0.45,
        width=0.012,
        headwidth=3.5,
        headlength=3.5,
        headaxislength=3.2,
        zorder=5,
    )
    save_panels(figure, axes, path)
    return save(figure, path)


def save_panels(figure: plt.Figure, axes: np.ndarray, path: Path) -> None:
    """Crop each subplot's frame, title left out, into its own PDF and PNG.

    A standalone panel is captioned by the paper, so the crop is the axes box alone: the title
    sits above it and falls outside, while the combined figure keeps it.
    """
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for axis, name in zip(axes, PANEL_NAMES, strict=True):
        bbox = axis.get_window_extent(renderer).transformed(figure.dpi_scale_trans.inverted())
        panel = path.with_name(f"{path.stem}-{name}{path.suffix}")
        crop = bbox.padded(PANEL_PAD_INCHES)
        figure.savefig(panel.with_suffix(".pdf"), bbox_inches=crop, metadata=PDF_METADATA)
        figure.savefig(panel, bbox_inches=crop)


def main() -> None:
    use_report_style()
    points = deployment()
    distance = converged(points)
    gain, heading, level = reward_field(points, distance)
    sources = np.array([ENV.senses_goal(p) for p in points])
    at_wall = np.array([ENV.senses_obstacle(p) for p in points])
    # What the figure claims: sources anchor the field, wall-side agents branch out of it, and
    # the reward points along the geodesic -- east, to the gap, below the wall, while the goal
    # itself lies to the north-west.
    assert at_wall.any() and (distance[sources] == 0).all() and np.isinf(distance[at_wall]).all()
    centres = np.arange(0.5, SIDE, 1.0)
    below = (centres[:, None] < WALL[1] - 3) & (centres[None, :] < WALL[2] - 3)
    assert np.median(heading[below][:, 0]) > 0 and (gain[below] > 0).all()
    print(draw(points, distance, level, heading, Path("reports/diagrams/fields.png")))


if __name__ == "__main__":
    main()
