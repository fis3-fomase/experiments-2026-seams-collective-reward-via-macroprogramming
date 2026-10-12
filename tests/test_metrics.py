"""Ground-truth evaluation metrics: the numbers the paper's tables are built from."""

from __future__ import annotations

import numpy as np

from swarm_rl.fields.gradient import FieldOutput
from swarm_rl.metrics import NEAR_GOAL_REGION_FACTOR, collective_metrics

GOAL_REGION_RADIUS = 5.0


def metrics_for(true_distances: list[float]) -> dict[str, float]:
    distances = np.asarray(true_distances, dtype=np.float64)
    fields = [FieldOutput(distance=d, delta=0.0, is_source=False) for d in distances]
    adjacency = np.zeros((len(distances), len(distances)), dtype=bool)
    return collective_metrics(distances, fields, adjacency, GOAL_REGION_RADIUS)


def test_near_goal_counts_agents_within_a_multiple_of_the_goal_region():
    near_radius = NEAR_GOAL_REGION_FACTOR * GOAL_REGION_RADIUS
    metrics = metrics_for([0.0, near_radius, np.nextafter(near_radius, np.inf)])

    assert metrics["agents_in_goal_region"] == 1.0
    assert metrics["agents_near_goal"] == 2.0
