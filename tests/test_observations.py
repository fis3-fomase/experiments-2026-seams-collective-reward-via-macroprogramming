"""Relative field features: what an agent can tell from its neighbours' estimates alone."""

from __future__ import annotations

import numpy as np

from swarm_rl.config import ObservationConfig, PhyeldsConfig, SimulationConfig
from swarm_rl.fields.gradient import FieldOutput
from swarm_rl.observations import NEUTRAL_RANK, LocalView, build_observation, feature_names


def observe(field: FieldOutput, view: LocalView) -> dict[str, float]:
    observation = ObservationConfig()
    vector = build_observation(
        view,
        field,
        observation=observation,
        phyelds=PhyeldsConfig(),
        simulation=SimulationConfig(),
    )
    return dict(zip(feature_names(observation), vector.tolist(), strict=True))


def view_with(offsets: list[tuple[float, float]], ids: list[int]) -> LocalView:
    return LocalView(
        velocity=np.zeros(2),
        neighbour_ids=np.asarray(ids, dtype=np.int64),
        neighbour_offsets=np.asarray(offsets, dtype=np.float64).reshape(-1, 2),
        neighbour_velocities=np.zeros((len(ids), 2)),
    )


def test_an_isolated_agent_has_a_neutral_rank_and_no_descent_hint():
    features = observe(FieldOutput(distance=10.0, delta=0.0, is_source=False), view_with([], []))

    assert features["field_neighbour_rank"] == NEUTRAL_RANK
    assert (features["descent_dx"], features["descent_dy"]) == (0.0, 0.0)


def test_a_neighbour_on_top_of_us_gives_no_descent_direction():
    field = FieldOutput(distance=10.0, delta=0.0, is_source=False, neighbour_distances={1: 5.0})
    features = observe(field, view_with([(0.0, 0.0)], [1]))

    assert (features["descent_dx"], features["descent_dy"]) == (0.0, 0.0)


def test_descent_hint_points_at_the_lowest_neighbour():
    field = FieldOutput(
        distance=10.0, delta=0.0, is_source=False, neighbour_distances={1: 5.0, 2: 12.0}
    )
    features = observe(field, view_with([(0.0, 3.0), (4.0, 0.0)], [1, 2]))

    assert (features["descent_dx"], features["descent_dy"]) == (0.0, 1.0)
    assert features["field_neighbour_rank"] == 0.5
