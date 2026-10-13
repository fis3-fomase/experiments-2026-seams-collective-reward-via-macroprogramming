"""Rounds must be synchronous, stateful, and independent of agent iteration order."""

from __future__ import annotations

import math
import random

from swarm_rl.config import RewardConfig
from swarm_rl.fields import AggregateRuntime


def grid_topology(side: int, radius: float = 1.5):
    positions = {i: (float(i % side), float(i // side)) for i in range(side * side)}

    def sensors_of(node_id: int) -> dict:
        return {"position": positions[node_id], "goal": node_id == 0}

    def neighbours_of(node_id: int) -> list[int]:
        x, y = positions[node_id]
        return [
            j
            for j, (jx, jy) in positions.items()
            if j != node_id and math.dist((x, y), (jx, jy)) <= radius
        ]

    return positions, sensors_of, neighbours_of


def test_agent_order_does_not_change_the_field():
    """Double buffering: everyone in a round reads the *previous* round's messages."""
    side = 5
    ids = list(range(side * side))
    _, sensors_of, neighbours_of = grid_topology(side)

    ordered = AggregateRuntime()
    shuffled = AggregateRuntime()
    rng = random.Random(0)

    for _ in range(8):
        out_a = ordered.run_round(ids, sensors_of, neighbours_of)
        mixed = ids[:]
        rng.shuffle(mixed)
        out_b = shuffled.run_round(mixed, sensors_of, neighbours_of)

    for node_id in ids:
        assert out_a[node_id].distance == out_b[node_id].distance
        assert out_a[node_id].delta == out_b[node_id].delta


def test_state_persists_across_rounds():
    side = 4
    ids = list(range(side * side))
    _, sensors_of, neighbours_of = grid_topology(side)
    runtime = AggregateRuntime()

    runtime.run_round(ids, sensors_of, neighbours_of)
    assert runtime.state[0], "remember() should have persisted aggregate state"
    assert runtime.rounds == 1

    for _ in range(10):
        out = runtime.run_round(ids, sensors_of, neighbours_of)
    # The far corner is reachable through the grid, so the field must have arrived.
    assert out[ids[-1]].is_connected


def test_disconnected_nodes_never_receive_the_field():
    """An agent with no path to a source has no estimate -- the observation layer must handle it."""
    positions = {0: (0.0, 0.0), 1: (1.0, 0.0), 2: (50.0, 50.0)}

    def sensors_of(node_id: int) -> dict:
        return {"position": positions[node_id], "goal": node_id == 0}

    def neighbours_of(node_id: int) -> list[int]:
        return [
            j
            for j in positions
            if j != node_id and math.dist(positions[j], positions[node_id]) <= 2.0
        ]

    runtime = AggregateRuntime()
    for _ in range(20):
        out = runtime.run_round(list(positions), sensors_of, neighbours_of)

    assert out[1].is_connected
    assert not out[2].is_connected and math.isinf(out[2].distance)
    assert math.isinf(out[2].delta)
    assert out[2].reward == RewardConfig().disconnected_value
