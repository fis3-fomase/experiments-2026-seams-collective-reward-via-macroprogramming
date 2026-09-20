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
from swarm_rl.viz.style import AXIS, CONTROL, MUTED, NEGATIVE, SIZE_COLORS, strip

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


def _silhouette(distances: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette width. Ten lines of numpy instead of a scikit-learn dependency."""
    unique = np.unique(labels)
    if unique.size < 2:
        return float("nan")
    scores = np.zeros(len(labels))
    for index in range(len(labels)):
        same = labels == labels[index]
        same[index] = False
        if not same.any():
            continue
        a = distances[index, same].mean()
        b = min(distances[index, labels == other].mean()
                for other in unique if other != labels[index])
        scores[index] = (b - a) / max(a, b)
    return float(scores.mean())


def divergence(tables: np.ndarray) -> float:
    """Mean pairwise distance between agents' preference vectors: 0 = one policy, 1 = unrelated."""
    features = _features(tables)
    return float(pdist(features).mean()) if len(features) > 1 else float("nan")


def figure(run_dir: str | Path, path: Path, *, title: str, quiver_step: int = 400) -> Path:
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

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), constrained_layout=True,
                             width_ratios=[1.0, 1.0, 1.1])

    # (a) how much the population disagrees, over the run
    spread = [divergence(tables[index]) for index in range(len(steps))]
    scores = [cluster_at(tables[index])[1] for index in range(len(steps))]
    axes[0].plot(steps, spread, color=SIZE_COLORS[150], label="mean pairwise Q distance")
    axes[0].plot(steps, scores, color=SIZE_COLORS[300], label="silhouette of 3 clusters")
    axes[0].set_xlabel("simulation step")
    axes[0].set_ylabel("policy disagreement")
    axes[0].set_title("Do independent learners converge on one policy?")
    axes[0].legend(loc="lower right")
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
        axes[1].scatter(projection[mask, 0], projection[mask, 1], s=22, color=colour,
                        edgecolors="#fcfcfb", linewidths=0.8,
                        label=f"cluster {cluster} ({int(mask.sum())} agents)")
    axes[1].set_xlabel("first principal component of the Q preferences")
    axes[1].set_ylabel("second")
    axes[1].set_title(f"Policy space at step {shown_step} (silhouette {score:.2f})")
    axes[1].legend(loc="best")
    strip(axes[1])

    # (c) the same agents, where they actually are, and which way their policy pushes them
    greedy = tables[frame].mean(axis=1).argmax(axis=-1)
    steer = ACTIONS[greedy]
    moving = np.linalg.norm(steer, axis=1) > 0
    width, height = snapshots["environment_size"]
    axes[2].quiver(positions[moving, 0], positions[moving, 1], steer[moving, 0], steer[moving, 1],
                   color=[palette[(labels[i] - 1) % MAX_CLUSTERS] for i in np.flatnonzero(moving)],
                   scale=28, width=0.005, headwidth=3.5, alpha=0.85)
    axes[2].scatter(positions[~moving, 0], positions[~moving, 1], s=14, color=MUTED,
                    label=f"policy says STAY ({int((~moving).sum())})")
    axes[2].scatter(*goal, marker="*", s=220, color=NEGATIVE, zorder=5, label="goal")
    axes[2].set_xlim(0, width)
    axes[2].set_ylim(0, height)
    axes[2].set_box_aspect(1)
    axes[2].set_xticks([])
    axes[2].set_yticks([])
    axes[2].grid(False)
    for side in axes[2].spines.values():
        side.set_color(AXIS)
    axes[2].set_title(f"Learned heading at step {shown_step}, drawn where the agent stands")
    axes[2].legend(loc="upper left", fontsize=8)

    fig.suptitle(title, x=0.01, ha="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def summary(run_dir: str | Path) -> pd.DataFrame:
    """Per-checkpoint cluster statistics, for the report table."""
    steps, tables, visits = load_tables(run_dir)
    rows = []
    for index, step in enumerate(steps):
        labels, score = cluster_at(tables[index])
        counts = np.bincount(labels)[1:] if labels.max() else np.array([len(labels)])
        rows.append({
            "step": int(step),
            "divergence": divergence(tables[index]),
            "silhouette": score,
            "largest_cluster_fraction": float(counts.max() / max(1, counts.sum())),
            "actions_used": len(np.unique(tables[index].mean(axis=1).argmax(axis=-1))),
            "visited_rows": int((visits[index] > 0).any(axis=0).sum()),
        })
    frame = pd.DataFrame(rows)
    frame.attrs["action_names"] = ACTION_NAMES
    return frame
