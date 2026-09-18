"""End-to-end: the three layers run together and the pipeline stays honest."""

from __future__ import annotations

import numpy as np
import pytest

from swarm_rl.config import Config
from swarm_rl.simulation import SwarmModel


def small_config(**overrides) -> Config:
    simulation = {
        "agents": 12,
        "environment_size": (40.0, 40.0),
        "communication_radius": 15.0,
        "goal": (30.0, 30.0),
        "max_steps": 12,
    }
    simulation.update(overrides.pop("simulation", {}))
    rl = {"warmup_steps": 8, "batch_size": 8, "hidden": (16,), "update_every": 2}
    rl.update(overrides.pop("rl", {}))
    return Config().with_overrides(simulation=simulation, rl=rl, **overrides)


@pytest.mark.parametrize("algorithm", ["random", "tabular", "td3", "dqn"])
def test_full_pipeline_runs(algorithm: str):
    model = SwarmModel(small_config(rl={"algorithm": algorithm, "warmup_steps": 4,
                                        "batch_size": 4}))
    model.run(12)

    assert model.steps == 12
    assert model.runtime.rounds == 12, "the field must advance once per simulation step"
    frame = model.datacollector.get_model_vars_dataframe()
    assert len(frame) == 12
    assert np.isfinite(frame["true_distance_mean"]).all()
    for agent in model.swarm:
        assert model.environment.clip_position(agent.position) is not None
        assert np.all(agent.position >= 0)


def test_agents_stay_in_bounds_and_respect_max_speed():
    config = small_config()
    model = SwarmModel(config)
    width, height = config.simulation.environment_size
    for _ in range(15):
        previous = np.array([agent.position for agent in model.swarm])
        model.step()
        current = np.array([agent.position for agent in model.swarm])
        assert (current >= 0).all() and (current[:, 0] <= width).all()
        assert (current[:, 1] <= height).all()
        travelled = np.linalg.norm(current - previous, axis=1)
        limit = config.simulation.max_speed * config.simulation.dt * np.sqrt(2) + 1e-9
        assert (travelled <= limit).all()


def test_only_agents_near_the_goal_are_field_sources():
    model = SwarmModel(small_config())
    # The field is computed before the agents move, so compare it with the positions it saw.
    positions = {agent.unique_id: agent.position.copy() for agent in model.swarm}
    model.step()
    for agent in model.swarm:
        truly_near = (
            np.linalg.norm(positions[agent.unique_id] - model.environment.goal)
            <= model.config.simulation.goal_sensing_radius
        )
        assert agent.field.is_source == truly_near
    # The point of the exercise: most agents cannot sense the goal at all.
    sources = sum(agent.field.is_source for agent in model.swarm)
    assert sources < len(model.swarm)


def test_field_estimate_is_not_the_euclidean_distance():
    """If these matched, the field would be decorative -- the estimate is a multi-hop path."""
    model = SwarmModel(small_config(simulation={"agents": 25}))
    for _ in range(15):
        model.step()

    differences = []
    for agent in model.swarm:
        if agent.field.is_connected and not agent.field.is_source:
            differences.append(
                abs(agent.field.distance - model.environment.true_distance(agent.position))
            )
    assert differences, "no connected non-source agent to compare"
    assert max(differences) > 1e-6


def test_learners_are_one_per_agent():
    model = SwarmModel(small_config(rl={"algorithm": "td3", "warmup_steps": 4}))
    learners = [agent.learner for agent in model.swarm]
    assert len({id(learner) for learner in learners}) == len(model.swarm)
    assert len({id(learner.buffer) for learner in learners}) == len(model.swarm)


def test_boundary_pinned_metric_detects_a_wall_pile_up():
    """The metric that distinguishes 'moved toward the goal' from 'ran into the wall'."""
    import numpy as np

    from swarm_rl.metrics import boundary_pinned_fraction

    width = height = 100.0
    middle = np.array([[50.0, 50.0], [40.0, 60.0], [55.0, 45.0]])
    assert boundary_pinned_fraction(middle, width, height) == 0.0

    corner = np.array([[100.0, 100.0], [100.0, 99.9], [50.0, 50.0], [0.0, 20.0]])
    assert boundary_pinned_fraction(corner, width, height) == 0.75


def test_model_reports_boundary_pinned():
    model = SwarmModel(small_config())
    model.step()
    assert "boundary_pinned" in model.last_metrics
    assert 0.0 <= model.last_metrics["boundary_pinned"] <= 1.0


def test_metrics_dataframe_is_readable_midway_through_a_collect():
    """The live dashboard renders from another thread; a read must never raise.

    Reproduces the interleaving directly: one reporter's column has been extended while the rest
    have not, which is what `DataCollector.collect` looks like from a concurrent reader.
    """
    model = SwarmModel(small_config())
    for _ in range(3):
        model.step()

    model.datacollector.model_vars["true_distance_mean"].append(9.9)
    frame = model.datacollector.get_model_vars_dataframe()

    assert len(frame) == 3, "the in-flight row should be deferred, not crash the render"
    assert set(frame.columns) == set(model.datacollector.model_vars)
    assert frame["true_distance_mean"].notna().all()


def test_the_goal_drifts_only_after_its_start_step():
    """Adaptivity scenario: still goal, then slow drift -- and it bounces instead of sticking."""
    drift = {"goal": (2.0, 2.0), "goal_drift_after": 3, "goal_drift_velocity": (-1.0, -1.0)}
    model = SwarmModel(small_config(simulation=drift))
    start = model.environment.goal.copy()

    for _ in range(3):
        model.step()
    assert np.array_equal(model.environment.goal, start), "goal moved before its start step"

    model.step()
    assert not np.array_equal(model.environment.goal, start)
    # It walked into the wall at (0, 0): bounced back inside rather than pinning there.
    for _ in range(5):
        model.step()
    assert (model.environment.goal > 0.0).all()
    assert model.environment.goal[0] <= model.environment.width
