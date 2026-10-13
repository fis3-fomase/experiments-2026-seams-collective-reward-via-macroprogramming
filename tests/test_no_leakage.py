"""Tests ensuring ground truth cannot leak to agent observations or rewards."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from swarm_rl import observations, rewards
from swarm_rl.config import Config, ObservationConfig, PhyeldsConfig, RewardConfig, SimulationConfig
from swarm_rl.fields.gradient import FieldOutput
from swarm_rl.observations import LocalView, build_observation, feature_names
from swarm_rl.rewards import make_reward_fn

FORBIDDEN = {"model", "goal", "environment", "true_distance", "agent"}


def _public_functions(module):
    return [
        (name, obj)
        for name, obj in vars(module).items()
        if inspect.isfunction(obj) and not name.startswith("_")
    ]


def test_observation_and_reward_signatures_cannot_see_ground_truth():
    for module in (observations, rewards):
        for name, function in _public_functions(module):
            parameters = set(inspect.signature(function).parameters)
            leaked = parameters & FORBIDDEN
            assert not leaked, f"{module.__name__}.{name} accepts ground truth: {leaked}"


def _view(rng: np.random.Generator) -> LocalView:
    ids = np.array([1, 2, 3], dtype=np.int64)
    return LocalView(
        velocity=rng.uniform(-1, 1, 2),
        neighbour_ids=ids,
        neighbour_offsets=rng.uniform(-5, 5, (3, 2)),
        neighbour_velocities=rng.uniform(-1, 1, (3, 2)),
    )


def test_moving_the_goal_cannot_change_an_observation():
    """The observation is a function of field output and local sensing, nothing else."""
    rng = np.random.default_rng(0)
    view = _view(rng)
    field = FieldOutput(
        distance=12.0,
        delta=0.4,
        is_source=False,
        neighbour_distances={1: 9.0, 2: 14.0, 3: float("inf")},
    )

    near = Config().simulation
    far = SimulationConfig(goal=(5.0, 5.0))
    assert near.goal != far.goal

    first = build_observation(
        view, field, observation=ObservationConfig(), phyelds=PhyeldsConfig(), simulation=near
    )
    second = build_observation(
        view, field, observation=ObservationConfig(), phyelds=PhyeldsConfig(), simulation=far
    )
    assert np.array_equal(first, second)


def test_reward_depends_only_on_the_field():
    reward_fn = make_reward_fn(RewardConfig(kind="delta"), PhyeldsConfig())
    improving = FieldOutput(distance=10.0, delta=0.5, is_source=False, reward=0.5)
    worsening = FieldOutput(distance=10.0, delta=-0.5, is_source=False, reward=-0.5)
    # Same true position, opposite rewards computed by the aggregate program -> opposite rewards.
    assert reward_fn(improving) > 0 > reward_fn(worsening)

    unreached = FieldOutput(distance=float("inf"), delta=float("inf"), is_source=False, reward=-1.0)
    assert reward_fn(unreached) == -1.0

    negative = make_reward_fn(RewardConfig(kind="neg_distance"), PhyeldsConfig())
    assert negative(FieldOutput(distance=10.0, delta=0.0, is_source=False)) > negative(
        FieldOutput(distance=100.0, delta=0.0, is_source=False)
    )


def test_observations_are_finite_float32_even_when_unreached():
    """An unreached agent has an infinite estimate and delta; the network must never see them."""
    rng = np.random.default_rng(1)
    unreached = float("inf")
    field = FieldOutput(
        distance=unreached, delta=unreached, is_source=False, neighbour_distances={}
    )
    empty = LocalView(
        velocity=np.zeros(2),
        neighbour_ids=np.zeros(0, dtype=np.int64),
        neighbour_offsets=np.zeros((0, 2)),
        neighbour_velocities=np.zeros((0, 2)),
    )
    for view in (empty, _view(rng)):
        obs = build_observation(
            view,
            field,
            observation=ObservationConfig(),
            phyelds=PhyeldsConfig(),
            simulation=SimulationConfig(),
        )
        assert obs.dtype == np.float32
        assert np.isfinite(obs).all()
        assert (np.abs(obs) <= 1.0 + 1e-6).all()
        # No estimate means no improvement: the delta must not read as the best one.
        assert obs[feature_names(ObservationConfig()).index("field_delta")] == 0.0


def test_observation_without_the_absolute_field_value_keeps_only_relative_information():
    """``include_field_distance: false`` drops the level, not the gradient."""
    lean = ObservationConfig(include_field_distance=False)
    names = feature_names(lean)
    assert "field_distance" not in names
    assert {"field_delta", "field_local_variation", "field_neighbour_rank"} <= set(names)

    view = _view(np.random.default_rng(2))
    near = FieldOutput(
        distance=12.0,
        delta=0.4,
        is_source=False,
        neighbour_distances={1: 9.0, 2: 14.0, 3: float("inf")},
    )
    far = FieldOutput(
        distance=112.0,
        delta=0.4,
        is_source=False,
        neighbour_distances={1: 109.0, 2: 114.0, 3: float("inf")},
    )
    build = lambda field, cfg: build_observation(
        view, field, observation=cfg, phyelds=PhyeldsConfig(), simulation=SimulationConfig()
    )
    assert len(build(near, lean)) == len(names)
    # Same local shape, ten times further out: indistinguishable without the absolute value.
    assert np.array_equal(build(near, lean), build(far, lean))
    assert not np.array_equal(build(near, ObservationConfig()), build(far, ObservationConfig()))

    # The rank is ordinal: one neighbour of two finite ones is worse than us.
    rank = build(near, lean)[list(names).index("field_neighbour_rank")]
    assert rank == pytest.approx(0.5)


def test_goal_only_observation_is_the_agents_own_sensors():
    """The bandit baseline: two bits, and both come from the agent's own hardware."""
    bandit = ObservationConfig(goal_only=True)
    assert feature_names(bandit) == ("senses_goal", "senses_obstacle")

    view = _view(np.random.default_rng(3))
    field = FieldOutput(distance=12.0, delta=0.4, is_source=False, neighbour_distances={1: 9.0})
    sensing = FieldOutput(distance=0.0, delta=0.0, is_source=True, neighbour_distances={1: 9.0})
    blocked = FieldOutput(distance=float("inf"), delta=0.0, is_source=False, is_obstructed=True)
    build = lambda f: build_observation(
        view, f, observation=bandit, phyelds=PhyeldsConfig(), simulation=SimulationConfig()
    )
    assert build(field).tolist() == [0.0, 0.0]
    assert build(sensing).tolist() == [1.0, 0.0]
    assert build(blocked).tolist() == [0.0, 1.0]


def test_info_age_reaches_the_observation_and_saturates():
    """Age is gated on connectivity: unreached means maximally stale, not fresh."""
    names = feature_names(ObservationConfig())
    index = names.index("field_info_age")
    view = _view(np.random.default_rng(4))
    build = lambda f: build_observation(
        view,
        f,
        observation=ObservationConfig(),
        phyelds=PhyeldsConfig(),
        simulation=SimulationConfig(),
    )[index]
    assert build(FieldOutput(distance=12.0, delta=0.0, is_source=False, info_age=0.0)) == 0.0
    assert build(FieldOutput(distance=12.0, delta=0.0, is_source=False, info_age=10.0)) == 0.5
    assert build(FieldOutput(distance=12.0, delta=0.0, is_source=False, info_age=999.0)) == 1.0
    assert build(FieldOutput(distance=float("inf"), delta=0.0, is_source=False)) == 1.0


def test_local_goal_reward_drops_the_collective_term():
    """The ablation: 0 while our own sensor fires, -1 otherwise, whatever the field says."""
    reward_fn = make_reward_fn(RewardConfig(kind="local_goal"), PhyeldsConfig())
    sensing = FieldOutput(distance=3.0, delta=0.9, is_source=True)
    improving = FieldOutput(distance=10.0, delta=0.9, is_source=False)
    worsening = FieldOutput(distance=90.0, delta=-0.9, is_source=False)
    unreached = FieldOutput(distance=float("inf"), delta=0.0, is_source=False)

    assert reward_fn(sensing) == 0.0
    # The collective signal is *there* and says these two differ a lot; this reward ignores it.
    assert reward_fn(improving) == reward_fn(worsening) == reward_fn(unreached) == -1.0


def test_position_is_self_localisation_not_knowledge_of_the_goal():
    """``include_position`` hands over absolute coordinates -- but only the agent's own."""
    with_position = ObservationConfig(goal_only=True, include_position=True)
    assert feature_names(with_position) == ("senses_goal", "senses_obstacle", "pos_x", "pos_y")

    field = FieldOutput(distance=12.0, delta=0.4, is_source=False)
    build = lambda view, sim: build_observation(
        view, field, observation=with_position, phyelds=PhyeldsConfig(), simulation=sim
    )
    view = LocalView(
        velocity=np.zeros(2),
        neighbour_ids=np.zeros(0, dtype=np.int64),
        neighbour_offsets=np.zeros((0, 2)),
        neighbour_velocities=np.zeros((0, 2)),
        position=np.array([75.0, 25.0]),
    )

    near, far = Config().simulation, SimulationConfig(goal=(5.0, 5.0))
    assert np.array_equal(build(view, near), build(view, far)), "the goal must not move a feature"
    # Scaled to [-1, 1] by the environment size, and it does move when the *agent* does.
    assert build(view, near).tolist() == [0.0, 0.0, pytest.approx(0.5), pytest.approx(-0.5)]
    moved = LocalView(
        velocity=np.zeros(2),
        neighbour_ids=np.zeros(0, dtype=np.int64),
        neighbour_offsets=np.zeros((0, 2)),
        neighbour_velocities=np.zeros((0, 2)),
        position=np.array([10.0, 90.0]),
    )
    assert not np.array_equal(build(view, near), build(moved, near))
