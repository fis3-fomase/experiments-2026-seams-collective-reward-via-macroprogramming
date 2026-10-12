"""Do independent learners end up with the same policy, or different ones?

Each agent owns a Q-table. With the campaign's observation that table is tiny -- two reachable
rows, five actions -- so "clustering the Q-tables" is not a dimensionality exercise: it is asking
whether 300 agents that never exchanged a parameter converged on one behaviour or on several, and
whether the several are organised in space.

scipy does the clustering; the projection is a plain SVD. No new dependency for one figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform

from swarm_rl.rl.discrete_actions import ACTION_NAMES, ACTIONS
from swarm_rl.viz.style import (
    AXIS,
    CATEGORICAL,
    COL_W,
    CONTROL,
    MARKERS,
    MUTED,
    NEGATIVE,
    SIZE_COLORS,
    panel,
    save,
    strip,
)

MAX_CLUSTERS = 3
"""Scatter marks carry at most three validated hues; anything beyond that folds into 'other'."""


def load_tables(run_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(steps, tables, visits) with the tables restricted to rows anybody ever visited."""
    with np.load(Path(run_dir) / "q_tables.npz") as data:
        steps, tables, visits = data["steps"], data["tables"], data["visits"]
    used = (visits[-1] > 0).any(axis=0)
    return steps, tables[:, :, used, :], visits[:, :, used]


def _features(tables: np.ndarray) -> np.ndarray:
    """One vector per agent: its Q rows, centred per row so only *preferences* survive.

    Without centring the clustering would mostly recover "how long has this agent been learning",
    which is a property of the visit count, not of the policy.
    """
    centred = tables - tables.mean(axis=-1, keepdims=True)
    flat = centred.reshape(len(tables), -1)
    scale = np.linalg.norm(flat, axis=1, keepdims=True)
    return flat / np.maximum(scale, 1e-9)


def cluster_at(tables: np.ndarray, n_clusters: int = MAX_CLUSTERS) -> tuple[np.ndarray, float]:
    """Hierarchical clustering of one checkpoint. Returns labels and a silhouette score."""
    features = _features(tables)
    if len(features) < n_clusters + 1 or np.allclose(features, 0.0):
        return np.zeros(len(features), dtype=int), float("nan")
    distances = pdist(features, metric="euclidean")
    labels = fcluster(linkage(distances, method="ward"), n_clusters, criterion="maxclust")
    return labels, _silhouette(squareform(distances), labels)


MIN_CLUSTERS_FOR_SILHOUETTE = 2


def _silhouette(distances: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette width. Ten lines of numpy instead of a scikit-learn dependency."""
    unique = np.unique(labels)
    if unique.size < MIN_CLUSTERS_FOR_SILHOUETTE:
        return float("nan")
    scores = np.zeros(len(labels))
    for index in range(len(labels)):
        same = labels == labels[index]
        same[index] = False
        if not same.any():
            continue
        a = distances[index, same].mean()
        b = min(
            distances[index, labels == other].mean() for other in unique if other != labels[index]
        )
        scores[index] = (b - a) / max(a, b)
    return float(scores.mean())


def divergence(tables: np.ndarray) -> float:
    """Mean pairwise distance between agents' preference vectors: 0 = one policy, 1 = unrelated."""
    features = _features(tables)
    return float(pdist(features).mean()) if len(features) > 1 else float("nan")


def figure(run_dir: str | Path, path: Path, *, quiver_step: int = 400) -> Path:
    """Three views of the same question: over time, in policy space, and in the arena.

    The arena view is drawn at ``quiver_step`` rather than at the end: once the swarm has arrived
    it is one blob and the picture says nothing. Mid-run the agents are still spread out, which is
    exactly when "does the learned heading depend on where you stand" is a question with an answer.
    """
    run_dir = Path(run_dir)
    steps, tables, _ = load_tables(run_dir)
    snapshots = np.load(run_dir / "snapshots.npz")
    frame = int(np.argmin(np.abs(steps - quiver_step)))
    shown_step = int(steps[frame])
    positions = snapshots["positions"][int(np.argmin(np.abs(snapshots["steps"] - shown_step)))]
    goal = np.atleast_2d(snapshots["goal"])[-1]

    # (a) and (b) are ordinary plots and pack into a top row; (c) is the arena and has to stay
    # square, so it takes a row of its own.
    fig, mosaic = plt.subplot_mosaic(
        [["a", "b"], ["c", "c"]],
        figsize=(COL_W, 4.3),
        constrained_layout=True,
        height_ratios=[1.0, 1.55],
    )
    axes = [mosaic["a"], mosaic["b"], mosaic["c"]]

    # (a) how much the population disagrees, over the run
    spread = [divergence(tables[index]) for index in range(len(steps))]
    scores = [cluster_at(tables[index])[1] for index in range(len(steps))]
    axes[0].plot(
        steps,
        spread,
        color=SIZE_COLORS[150],
        marker="o",
        markevery=(0, 4),
        markeredgecolor="white",
        label="mean pairwise Q distance",
    )
    axes[0].plot(
        steps,
        scores,
        color=SIZE_COLORS[300],
        marker="s",
        markevery=(2, 4),
        ls="--",
        markeredgecolor="white",
        label="silhouette of 3 clusters",
    )
    axes[0].set_xlabel("simulation step")
    axes[0].set_ylabel("policy disagreement")
    # Headroom, or "upper right" lands on the curve that runs along the top.
    axes[0].set_ylim(top=axes[0].get_ylim()[1] * 1.45)
    panel(axes[0], "(a)")
    axes[0].legend(loc="upper right", fontsize=7, handlelength=1.5)
    strip(axes[0])

    labels, score = cluster_at(tables[frame])
    features = _features(tables[frame])
    centred = features - features.mean(axis=0)
    projection = centred @ np.linalg.svd(centred, full_matrices=False)[2][:2].T
    palette = list(SIZE_COLORS.values())

    # (b) policy space
    for index, cluster in enumerate(np.unique(labels)):
        mask = labels == cluster
        colour = palette[index] if index < MAX_CLUSTERS else CONTROL
        axes[1].scatter(
            projection[mask, 0],
            projection[mask, 1],
            s=10,
            color=colour,
            marker=MARKERS[index % len(MARKERS)],
            edgecolors="white",
            linewidths=0.4,
            label=f"cluster {cluster} ({int(mask.sum())})",
        )
    # "first principal component" overruns the right edge of a column-wide figure; the
    # caption already says what the projection is.
    axes[1].set_xlabel("PC 1")
    axes[1].set_ylabel("PC 2")
    panel(axes[1], f"(b) silhouette {score:.2f}")
    strip(axes[1])

    # (c) the same agents, where they actually are, and which way their policy pushes them
    greedy = tables[frame].mean(axis=1).argmax(axis=-1)
    steer = ACTIONS[greedy]
    moving = np.linalg.norm(steer, axis=1) > 0
    width, height = snapshots["environment_size"]
    axes[2].quiver(
        positions[moving, 0],
        positions[moving, 1],
        steer[moving, 0],
        steer[moving, 1],
        color=[palette[(labels[i] - 1) % MAX_CLUSTERS] for i in np.flatnonzero(moving)],
        scale=30,
        width=0.006,
        headwidth=3.5,
        alpha=0.85,
    )
    axes[2].scatter(positions[~moving, 0], positions[~moving, 1], s=3, color=MUTED, lw=0)
    axes[2].scatter(*goal, marker="*", s=30, color=NEGATIVE, lw=0, zorder=5)
    axes[2].set_xlim(0, width)
    axes[2].set_ylim(0, height)
    axes[2].set_box_aspect(1)
    axes[2].set_xticks([])
    axes[2].set_yticks([])
    axes[2].grid(False)
    for side in axes[2].spines.values():
        side.set_color(AXIS)
        side.set_linewidth(0.5)
    # No legend here: an arrow is its own key, and a box would sit on top of the swarm.
    # What the grey dots and the star are is caption material.
    panel(axes[2], f"(c) step {shown_step}, {int((~moving).sum())} agents stay")
    # (b) and (c) colour by the same clusters, so one key at the foot serves both and
    # neither has to carry a box on top of its own data.
    fig.legend(
        *axes[1].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=MAX_CLUSTERS,
        handletextpad=0.35,
        columnspacing=1.0,
    )

    return save(fig, path)


def _recovery(run_dir: str | Path, step: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """At ``step`` (default: the last checkpoint): positions, goal, and every agent's greedy
    action in the row where it does not sense the goal -- its *recovery* move, the one that has
    to bring it back once it loses sight of the goal."""
    with np.load(Path(run_dir) / "q_tables.npz") as data:
        steps, tables, visits = data["steps"], data["tables"], data["visits"]
    snapshots = np.load(Path(run_dir) / "snapshots.npz")
    k = len(steps) - 1 if step is None else int(np.argmin(np.abs(steps - step)))
    frame = int(np.argmin(np.abs(snapshots["steps"] - steps[k])))
    # Early on almost nobody senses the goal, so the busiest row is the non-sensing one.
    row = int(visits[0].sum(axis=0).argmax())
    return (
        snapshots["positions"][frame],
        np.atleast_2d(snapshots["goal"])[-1],
        tables[k][:, row, :].argmax(axis=-1),
    )


def alignment(
    run_dir: str | Path, *, step: int | None = None, shuffles: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean cosine between each agent's recovery heading and its own direction to the goal,
    the same with headings shuffled among agents, and the permutation p-value."""
    positions, goal, greedy = _recovery(run_dir, step)
    moving = greedy != ACTION_NAMES.index("STAY")
    heading = ACTIONS[greedy[moving]]
    towards = goal - positions[moving]
    towards /= np.maximum(np.linalg.norm(towards, axis=1, keepdims=True), 1e-9)
    true = float((heading * towards).sum(axis=1).mean())
    rng = np.random.default_rng(seed)
    null = np.array(
        [
            (heading[rng.permutation(len(heading))] * towards).sum(axis=1).mean()
            for _ in range(shuffles)
        ]
    )
    return true, float(null.mean()), float((null >= true).mean())


def meso_figure(
    run_dirs: list[str | Path],
    path: Path,
    *,
    step: int | None = None,
    sensing_radius: float = 12.0,
    zoom: float = 22.0,
) -> Path:
    """The meso level at convergence: a ring around the goal, split like a compass.

    Each agent is drawn with its recovery heading. (a) zooms on the goal in one run, since by
    then the whole swarm is within a few sensing radii of it; (b) pools every run, as where each
    heading's agents sit around the goal. Four modes, each opposite its own heading, is the
    structure: nobody shared a parameter, and every side of the ring learned its way back.
    """
    names = ("NORTH", "EAST", "SOUTH", "WEST")
    colours = {ACTION_NAMES.index(name): CATEGORICAL[i] for i, name in enumerate(names)}
    fig, axes = plt.subplots(
        1, 2, figsize=(COL_W, 1.8), constrained_layout=True, width_ratios=[1.0, 1.3]
    )

    positions, goal, greedy = _recovery(run_dirs[0], step)
    width, height = np.load(Path(run_dirs[0]) / "snapshots.npz")["environment_size"]
    steer = ACTIONS[greedy]
    for action, colour in colours.items():
        mask = greedy == action
        axes[0].quiver(
            positions[mask, 0],
            positions[mask, 1],
            steer[mask, 0],
            steer[mask, 1],
            color=colour,
            scale=22,
            width=0.011,
            headwidth=3.2,
            zorder=3,
        )
    still = greedy == ACTION_NAMES.index("STAY")
    axes[0].scatter(positions[still, 0], positions[still, 1], s=3, color=CONTROL, lw=0)
    axes[0].add_patch(
        plt.Circle(goal, sensing_radius, fill=False, ls="--", lw=0.6, color=MUTED, zorder=1)
    )
    axes[0].scatter(*goal, marker="*", s=40, color=NEGATIVE, lw=0, zorder=5)
    axes[0].set_xlim(goal[0] - zoom, min(goal[0] + zoom, width))
    axes[0].set_ylim(goal[1] - zoom, min(goal[1] + zoom, height))
    axes[0].set_aspect("equal")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    axes[0].grid(False)
    for side in axes[0].spines.values():
        side.set_color(AXIS)
        side.set_linewidth(0.5)
    panel(axes[0], "(a)")

    where: dict[int, list[float]] = {action: [] for action in colours}
    for run_dir in run_dirs:
        positions, goal, greedy = _recovery(run_dir, step)
        offset = positions - goal
        angle = np.degrees(np.arctan2(offset[:, 1], offset[:, 0]))
        for action, angles in where.items():
            angles.extend(angle[greedy == action])
    bins = np.arange(-180, 181, 15)
    for action, colour in colours.items():
        axes[1].hist(
            where[action],
            bins=bins,
            histtype="step",
            lw=1.3,
            color=colour,
            label=f"heads {ACTION_NAMES[action][0]}",
            zorder=2,
        )
    axes[1].set_xticks([-180, -90, 0, 90, 180], ["W", "S", "E", "N", "W"])
    axes[1].set_xlim(-180, 180)
    axes[1].set_xlabel("position around the goal")
    axes[1].set_ylabel("agents")
    axes[1].legend(
        loc="upper center",
        ncols=4,
        fontsize=6.5,
        handlelength=1.0,
        columnspacing=0.6,
        handletextpad=0.3,
        borderaxespad=0.2,
    )
    # Headroom for the legend, and no tick up there for it to cover.
    peak = axes[1].get_ylim()[1]
    axes[1].set_yticks([t for t in axes[1].get_yticks() if 0 <= t <= peak])
    axes[1].set_ylim(0, peak * 1.3)
    panel(axes[1], "(b)")
    strip(axes[1])
    return save(fig, path)


def summary(run_dir: str | Path) -> pd.DataFrame:
    """Per-checkpoint cluster statistics, for the report table."""
    steps, tables, visits = load_tables(run_dir)
    rows = []
    for index, step in enumerate(steps):
        labels, score = cluster_at(tables[index])
        counts = np.bincount(labels)[1:] if labels.max() else np.array([len(labels)])
        rows.append(
            {
                "step": int(step),
                "divergence": divergence(tables[index]),
                "silhouette": score,
                "largest_cluster_fraction": float(counts.max() / max(1, counts.sum())),
                "actions_used": len(np.unique(tables[index].mean(axis=1).argmax(axis=-1))),
                "visited_rows": int((visits[index] > 0).any(axis=0).sum()),
            }
        )
    frame = pd.DataFrame(rows)
    frame.attrs["action_names"] = ACTION_NAMES
    return frame
