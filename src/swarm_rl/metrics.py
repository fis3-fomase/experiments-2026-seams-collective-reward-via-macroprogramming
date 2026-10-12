"""External evaluation metrics computed from ground truth simulation state."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from swarm_rl.fields.gradient import FieldOutput

NEAR_GOAL_REGION_FACTOR = 3.0
"""An agent is *near* the goal within this multiple of the goal-region radius (the paper's F)."""
BOUNDARY_TOLERANCE_UNITS = 0.5
"""Distance from a wall, in world units, under which an agent counts as pressed against it."""


def connectivity(adjacency: np.ndarray) -> tuple[int, float]:
    """Number of connected components and mean degree of the communication graph."""
    n = adjacency.shape[0]
    if n == 0:
        return 0, 0.0
    seen = np.zeros(n, dtype=bool)
    components = 0
    for start in range(n):
        if seen[start]:
            continue
        components += 1
        stack = [start]
        seen[start] = True
        while stack:
            node = stack.pop()
            for neighbour in np.flatnonzero(adjacency[node] & ~seen):
                seen[neighbour] = True
                stack.append(int(neighbour))
    return components, float(adjacency.sum(axis=1).mean())


def boundary_pinned_fraction(
    positions: np.ndarray, width: float, height: float, tolerance: float = BOUNDARY_TOLERANCE_UNITS
) -> float:
    """Fraction of agents pressed against a wall."""
    if positions.size == 0:
        return 0.0
    at_wall = (
        (positions[:, 0] <= tolerance)
        | (positions[:, 0] >= width - tolerance)
        | (positions[:, 1] <= tolerance)
        | (positions[:, 1] >= height - tolerance)
    )
    return float(at_wall.mean())


def collective_metrics(
    true_distances: np.ndarray,
    fields: Sequence[FieldOutput],
    adjacency: np.ndarray,
    goal_region_radius: float,
    *,
    positions: np.ndarray | None = None,
    environment_size: tuple[float, float] | None = None,
) -> dict[str, float]:
    """Ground-truth view of how the swarm and the field are doing."""
    estimates = np.array([f.distance for f in fields], dtype=np.float64)
    connected = np.isfinite(estimates)
    components, mean_degree = connectivity(adjacency)

    metrics = {
        "true_distance_mean": float(true_distances.mean()),
        "true_distance_median": float(np.median(true_distances)),
        "true_distance_min": float(true_distances.min()),
        "agents_in_goal_region": float((true_distances <= goal_region_radius).sum()),
        "field_coverage": float(connected.mean()),
        "n_sources": float(sum(1 for f in fields if f.is_source)),
        "agents_obstructed": float(sum(1 for f in fields if f.is_obstructed)),
        "connected_components": float(components),
        "mean_degree": mean_degree,
        "agents_near_goal": float(
            (true_distances <= NEAR_GOAL_REGION_FACTOR * goal_region_radius).sum()
        ),
    }
    if positions is not None and environment_size is not None:
        metrics["boundary_pinned"] = boundary_pinned_fraction(positions, *environment_size)
    if connected.any():
        metrics["field_estimate_mean"] = float(estimates[connected].mean())
        # How far the distributed estimate lags the truth: a property of the system, not a bug.
        metrics["field_estimate_error"] = float(
            np.abs(estimates[connected] - true_distances[connected]).mean()
        )
    else:
        metrics["field_estimate_mean"] = float("nan")
        metrics["field_estimate_error"] = float("nan")
    return metrics


def learning_metrics(
    rewards: Sequence[float], update_metrics: Mapping[str, float]
) -> dict[str, float]:
    """Reward statistics plus whatever the learners reported from their last update."""
    metrics: dict[str, float] = {}
    if rewards:
        values = np.asarray(rewards, dtype=np.float64)
        metrics["reward_mean"] = float(values.mean())
        metrics["reward_min"] = float(values.min())
        metrics["reward_max"] = float(values.max())
    metrics.update({key: float(value) for key, value in update_metrics.items()})
    return metrics
