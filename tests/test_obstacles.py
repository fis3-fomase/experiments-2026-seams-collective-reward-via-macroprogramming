"""Obstacles: the field branches around them and bodies cannot pass through them."""

from __future__ import annotations

import math

import numpy as np
import pytest

from swarm_rl.config import Config, SimulationConfig
from swarm_rl.fields import AggregateRuntime
from swarm_rl.simulation import SwarmModel
from swarm_rl.simulation.environment import Environment


def line_topology(n: int, obstructed: set[int], spacing: float = 1.0):
    """``n`` nodes on a line, node 0 senses the goal, ``obstructed`` ones feel an obstacle."""
    positions = {i: (i * spacing, 0.0) for i in range(n)}

    def sensors_of(node_id: int) -> dict:
        return {
            "position": positions[node_id],
            "goal_detected": node_id == 0,
            "obstacle_detected": node_id in obstructed,
        }

    def neighbours_of(node_id: int) -> list[int]:
        return [j for j in (node_id - 1, node_id + 1) if 0 <= j < n]

    return sensors_of, neighbours_of


def test_an_obstructed_node_drops_out_of_the_field():
    """The branch is what blocks propagation: node 2 never relays, so 3 and 4 stay unreached."""
    n = 5
    sensors_of, neighbours_of = line_topology(n, obstructed={2})
    runtime = AggregateRuntime()
    for _ in range(3 * n):
        out = runtime.run_round(range(n), sensors_of, neighbours_of)

    assert out[2].is_obstructed and math.isinf(out[2].distance)
    assert out[0].distance == 0.0 and out[1].distance == pytest.approx(1.0)
    assert all(math.isinf(out[i].distance) for i in (2, 3, 4))
    # Unreached-because-blocked is still unreached: the reward layer must see it that way.
    assert not out[3].is_connected and not out[3].is_obstructed


def test_the_gradient_routes_around_an_obstacle():
    """Two paths from the source; the short one is blocked, so the estimate counts the detour."""
    # 0 -- 1 -- 2 (direct, node 1 obstructed)   /   0 -- 3 -- 4 -- 2 (detour, all free)
    positions = {0: (0.0, 0.0), 1: (1.0, 0.0), 2: (2.0, 0.0),
                 3: (0.0, 1.0), 4: (2.0, 1.0)}
    links = {0: [1, 3], 1: [0, 2], 2: [1, 4], 3: [0, 4], 4: [3, 2]}

    def sensors_of(node_id: int) -> dict:
        return {
            "position": positions[node_id],
            "goal_detected": node_id == 0,
            "obstacle_detected": node_id == 1,
        }

    runtime = AggregateRuntime()
    for _ in range(15):
        out = runtime.run_round(positions, sensors_of, links.__getitem__)

    detour = 1.0 + 2.0 + 1.0  # 0->3, 3->4, 4->2
    assert out[2].distance == pytest.approx(detour)
    assert out[2].distance > 2.0  # strictly worse than the blocked straight line


def _environment(**overrides) -> Environment:
    settings = {"obstacles": ((40.0, 20.0, 48.0, 100.0),), **overrides}
    return Environment.from_config(SimulationConfig(**settings))


def test_an_agent_cannot_enter_an_obstacle():
    environment = _environment()
    inside_bound = np.array([39.5, 50.0])
    position, velocity = environment.integrate(inside_bound, np.array([1.0, 0.0]))
    assert np.array_equal(position, inside_bound)
    assert np.array_equal(velocity, np.zeros(2))

    # Moving away from the wall is unaffected.
    position, velocity = environment.integrate(inside_bound, np.array([-1.0, 0.0]))
    assert position[0] < inside_bound[0]


def test_the_proximity_sensor_fires_only_near_the_wall():
    environment = _environment(obstacle_sensing_radius=4.0)
    assert environment.senses_obstacle(np.array([37.0, 50.0]))
    assert not environment.senses_obstacle(np.array([30.0, 50.0]))
    assert not _environment(obstacles=()).senses_obstacle(np.array([44.0, 50.0]))


def test_links_do_not_cross_an_obstacle():
    environment = _environment()
    # Either side of the wall, and both on the same side.
    positions = np.array([[35.0, 50.0], [52.0, 50.0], [30.0, 50.0]])
    occluded = environment.occluded_links(positions)
    assert occluded[0, 1] and occluded[1, 0]
    assert not occluded[0, 2]
    assert not environment.occluded_links(np.zeros((3, 2))).any()


def test_agents_never_spawn_on_an_obstacle():
    """Deployment keeps the sensor's reach clear: nobody starts in a wall, against one, or
    already obstructed by one."""
    config = Config.from_yaml("configs/obstacles.yaml").with_overrides(
        simulation={"agents": 200}, rl={"algorithm": "random"}
    )
    model = SwarmModel(config)
    margin = max(model.environment.obstacle_sensing_radius,
                 model.environment.max_speed * model.environment.dt)
    assert margin > 0.0
    assert all(model.environment.clearance(agent.position) > margin for agent in model.swarm)
    assert not any(model.environment.senses_obstacle(agent.position) for agent in model.swarm)
