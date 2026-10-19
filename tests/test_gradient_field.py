"""The Phyelds gradient must actually propagate hop by hop over a static topology."""

from __future__ import annotations

import math

import pytest

from swarm_rl.config import RewardConfig
from swarm_rl.fields import AggregateRuntime
from swarm_rl.fields.gradient import collective_reward


def line_topology(n: int, spacing: float = 1.0):
    """``n`` nodes on a line, each linked only to its immediate neighbours. Node 0 is the source."""
    positions = {i: (i * spacing, 0.0) for i in range(n)}

    def sensors_of(node_id: int) -> dict:
        return {"position": positions[node_id], "goal": node_id == 0}

    def neighbours_of(node_id: int) -> list[int]:
        return [j for j in (node_id - 1, node_id + 1) if 0 <= j < n]

    return positions, sensors_of, neighbours_of


def test_field_spreads_one_hop_per_round():
    n = 6
    _, sensors_of, neighbours_of = line_topology(n)
    runtime = AggregateRuntime()

    # Round 1: only the source knows anything; everyone else is still unreached.
    out = runtime.run_round(range(n), sensors_of, neighbours_of)
    assert out[0].distance == 0.0
    assert all(math.isinf(out[i].distance) for i in range(1, n))

    # Each subsequent round the wavefront advances exactly one hop.
    for expected_reach in range(1, n):
        out = runtime.run_round(range(n), sensors_of, neighbours_of)
        assert not math.isinf(out[expected_reach].distance), f"hop {expected_reach} not reached"
        if expected_reach + 1 < n:
            assert math.isinf(out[expected_reach + 1].distance), "field ran ahead of one hop/round"


def test_converges_to_true_hop_distance():
    n = 6
    _, sensors_of, neighbours_of = line_topology(n, spacing=2.0)
    runtime = AggregateRuntime()
    for _ in range(3 * n):
        out = runtime.run_round(range(n), sensors_of, neighbours_of)

    for i in range(n):
        assert out[i].distance == pytest.approx(2.0 * i), f"node {i} converged to {out[i].distance}"
    assert out[0].is_source and not out[1].is_source
    # Monotone along the line: this is what makes the field useful to a learner.
    values = [out[i].distance for i in range(n)]
    assert values == sorted(values)


def test_delta_is_computed_inside_the_aggregate_program():
    """The reward signal comes from `remember` in the field program, not from Python."""
    n = 4
    _, sensors_of, neighbours_of = line_topology(n)
    runtime = AggregateRuntime()

    runtime.run_round(range(n), sensors_of, neighbours_of)  # node 2 still inf
    out = runtime.run_round(range(n), sensors_of, neighbours_of)
    assert out[1].delta == 0.0  # inf -> 1.0 is not a finite improvement
    before = out[2].distance
    out = runtime.run_round(range(n), sensors_of, neighbours_of)
    assert math.isinf(before) and out[2].delta == 0.0

    # Once finite on both sides, delta is exactly the improvement of the estimate.
    previous = out[3].distance
    out = runtime.run_round(range(n), sensors_of, neighbours_of)
    if math.isfinite(previous) and math.isfinite(out[3].distance):
        assert out[3].delta == pytest.approx(previous - out[3].distance)


def test_neighbour_estimates_are_exchanged():
    n = 4
    _, sensors_of, neighbours_of = line_topology(n)
    runtime = AggregateRuntime()
    for _ in range(10):
        out = runtime.run_round(range(n), sensors_of, neighbours_of)

    assert set(out[1].neighbour_distances) == {0, 2}
    assert out[1].neighbour_distances[0] == pytest.approx(0.0)
    assert out[0].is_connected and out[3].is_connected


def test_capping_does_not_turn_unreached_agents_into_connected_ones():
    """``min(inf, cap)`` is finite -- unreached agents must keep an infinite estimate."""
    n = 5
    _, sensors_of, neighbours_of = line_topology(n)
    runtime = AggregateRuntime(collective_reward(max_estimate=50.0))

    out = runtime.run_round(range(n), sensors_of, neighbours_of)
    assert out[0].is_connected and not out[4].is_connected
    assert math.isinf(out[4].distance)

    for _ in range(3 * n):
        out = runtime.run_round(range(n), sensors_of, neighbours_of)
    assert all(node.is_connected for node in out.values())
    assert all(node.distance <= 50.0 for node in out.values())


def test_reward_is_computed_inside_the_aggregate_program():
    """r = -1 while unreached, 0 the round the field arrives, then the clipped improvement."""
    # A square walked as a line 0-1-2-3; closing it with the link 0-3 cuts node 3's path 6 -> 2.
    positions = {0: (0.0, 0.0), 1: (2.0, 0.0), 2: (2.0, 2.0), 3: (0.0, 2.0)}
    links = {0: [1], 1: [0, 2], 2: [1, 3], 3: [2]}

    def sensors_of(node_id: int) -> dict:
        return {"position": positions[node_id], "goal": node_id == 0}

    reward = RewardConfig(clip=1.0, disconnected_value=-1.0)
    runtime = AggregateRuntime(collective_reward(reward))
    first = runtime.run_round(positions, sensors_of, links.__getitem__)
    second = runtime.run_round(positions, sensors_of, links.__getitem__)
    assert first[0].reward == 0.0 and first[1].reward == reward.disconnected_value
    assert second[1].reward == 0.0  # the estimate arrived: no improvement to pay for yet

    for _ in range(5):
        runtime.run_round(positions, sensors_of, links.__getitem__)
    links[0].append(3)
    links[3].append(0)
    out = runtime.run_round(positions, sensors_of, links.__getitem__)
    assert out[3].delta == pytest.approx(4.0)
    assert out[3].reward == reward.clip


def test_edge_lengths_are_computed_as_in_phyelds_7_2():
    """``math.dist`` (Phyelds 8) differs in the last bit here; the paper's runs used this sum."""
    positions = {0: (0.0, 0.3), 1: (1.2, 0.0)}
    links = {0: [1], 1: [0]}

    def sensors_of(node_id: int) -> dict:
        return {"position": positions[node_id], "goal": node_id == 0}

    runtime = AggregateRuntime()
    for _ in range(3):
        out = runtime.run_round(positions, sensors_of, links.__getitem__)
    assert out[1].distance == (1.2**2 + 0.3**2) ** 0.5


def test_information_age_follows_the_neighbour_with_the_lowest_estimate():
    """Phyelds 7.2 ``broadcast``: copy the neighbour with the smallest estimate, ignoring the edge.

    Node 4 is closest to the source through 3 (three hops), but 1 holds the smaller estimate, so
    the age comes from 1's single hop. Phyelds 8 follows the shortest path and reports 3.
    """
    positions = {0: (0.0, 0.0), 1: (3.0, 0.0), 2: (1.25, 1.25), 3: (2.5, 2.5), 4: (3.0, 3.0)}
    links = {0: [1, 2], 1: [0, 4], 2: [0, 3], 3: [2, 4], 4: [1, 3]}

    def sensors_of(node_id: int) -> dict:
        return {"position": positions[node_id], "goal": node_id == 0}

    runtime = AggregateRuntime()
    for _ in range(8):
        out = runtime.run_round(positions, sensors_of, links.__getitem__)
    assert out[4].distance == pytest.approx(math.dist(positions[3], positions[4]) + 2.5 * 2**0.5)
    assert out[4].info_age == 2.0
