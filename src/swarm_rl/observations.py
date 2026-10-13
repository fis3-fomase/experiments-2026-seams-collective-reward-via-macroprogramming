"""Observation vector construction from local agent sensing and Phyelds field output."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dataclass_field  # `field` is a parameter name all over this file

import numpy as np

from swarm_rl.config import ObservationConfig, PhyeldsConfig, SimulationConfig
from swarm_rl.fields.gradient import FieldOutput

BASE_FEATURES: tuple[str, ...] = (
    "own_vx",
    "own_vy",
    "field_delta",
    "field_connected",
    "senses_goal",
    "neighbour_count",
    "neighbour_mean_dx",
    "neighbour_mean_dy",
    "neighbour_min_distance",
    "neighbour_mean_vx",
    "neighbour_mean_vy",
    "field_local_variation",
    "field_neighbour_rank",
    "field_info_age",
    "senses_obstacle",
)
GOAL_ONLY_FEATURES: tuple[str, ...] = ("senses_goal", "senses_obstacle")
DISTANCE_FEATURES: tuple[str, ...] = ("field_distance",)
HINT_FEATURES: tuple[str, ...] = ("descent_dx", "descent_dy")
POSITION_FEATURES: tuple[str, ...] = ("pos_x", "pos_y")

NEUTRAL_RANK = 0.5
"""Neighbour rank reported when there is nothing to compare with: neither closer nor farther."""
MIN_BEARING_NORM = 1e-9
"""Below this offset length a neighbour sits on top of us and gives no usable direction."""


def feature_names(observation: ObservationConfig) -> tuple[str, ...]:
    position = POSITION_FEATURES if observation.include_position else ()
    if observation.goal_only:
        return GOAL_ONLY_FEATURES + position
    return (
        BASE_FEATURES
        + (DISTANCE_FEATURES if observation.include_field_distance else ())
        + (HINT_FEATURES if observation.include_descent_hint else ())
        + position
    )


@dataclass(frozen=True, slots=True)
class LocalView:
    """Locally sensed state: own motion plus relative information about neighbours in range."""

    velocity: np.ndarray
    """Own velocity, already scaled to [-1, 1] by max speed."""
    neighbour_ids: np.ndarray
    """Ids of neighbours in communication range (used to join with the field data they sent)."""
    neighbour_offsets: np.ndarray
    """(k, 2) positions of neighbours *relative to us* -- a bearing, not a global coordinate."""
    neighbour_velocities: np.ndarray
    """(k, 2) neighbour velocities, scaled like our own."""
    position: np.ndarray = dataclass_field(default_factory=lambda: np.zeros(2))
    """Own position, in world units.

    Self-localisation; only read when ``include_position`` is on.
    """


def build_observation(
    view: LocalView,
    field: FieldOutput,
    *,
    observation: ObservationConfig,
    phyelds: PhyeldsConfig,
    simulation: SimulationConfig,
) -> np.ndarray:
    """Assemble the fixed-size observation vector. Always float32, always finite."""
    if observation.goal_only:
        # Own sensors only: "the goal is within reach" and "a wall is within reach". In a world
        # without obstacles the second bit is constantly zero, so this stays the bandit floor.
        bits = [1.0 if field.is_source else 0.0, 1.0 if field.is_obstructed else 0.0]
        if observation.include_position:
            bits.extend(_position(view, simulation))
        return np.asarray(bits, dtype=np.float32)

    radius = simulation.communication_radius
    count = len(view.neighbour_ids)

    if field.is_connected:
        normalised_distance = min(field.distance / phyelds.max_distance, 1.0)
    else:
        normalised_distance = 1.0  # "no information" reads as maximally far
    if field.is_connected:
        normalised_delta = float(np.clip(field.delta * phyelds.delta_scale, -1.0, 1.0))
    else:
        normalised_delta = 0.0  # no estimate, so no improvement to report

    if count:
        offsets = view.neighbour_offsets
        distances = np.linalg.norm(offsets, axis=1)
        mean_offset = offsets.mean(axis=0) / radius
        mean_velocity = view.neighbour_velocities.mean(axis=0)
        min_distance = float(distances.min() / radius)
    else:
        mean_offset = np.zeros(2, dtype=np.float64)
        mean_velocity = np.zeros(2, dtype=np.float64)
        min_distance = 1.0

    features = [
        float(view.velocity[0]),
        float(view.velocity[1]),
        normalised_delta,
        1.0 if field.is_connected else 0.0,
        1.0 if field.is_source else 0.0,
        min(count / observation.max_neighbors_norm, 1.0),
        float(mean_offset[0]),
        float(mean_offset[1]),
        min_distance,
        float(mean_velocity[0]),
        float(mean_velocity[1]),
        _local_variation(field, phyelds),
        _neighbour_rank(field),
        min(field.info_age / phyelds.max_age, 1.0) if field.is_connected else 1.0,
        1.0 if field.is_obstructed else 0.0,
    ]

    if observation.include_field_distance:
        features.append(normalised_distance)
    if observation.include_descent_hint:
        features.extend(_descent_hint(view, field))
    if observation.include_position:
        features.extend(_position(view, simulation))

    return np.asarray(features, dtype=np.float32)


def _position(view: LocalView, simulation: SimulationConfig) -> tuple[float, float]:
    """Own position scaled to [-1, 1]."""
    size = np.asarray(simulation.environment_size, dtype=np.float64)
    scaled = np.clip(2.0 * np.asarray(view.position, dtype=np.float64) / size - 1.0, -1.0, 1.0)
    return float(scaled[0]), float(scaled[1])


def _local_variation(field: FieldOutput, phyelds: PhyeldsConfig) -> float:
    """How our estimate compares with the neighbours' -- gradient steepness, sign included."""
    finite = [value for value in field.neighbour_distances.values() if np.isfinite(value)]
    if not finite or not field.is_connected:
        return 0.0
    difference = (float(np.mean(finite)) - field.distance) / phyelds.max_distance
    return float(np.clip(difference, -1.0, 1.0))


def _neighbour_rank(field: FieldOutput) -> float:
    """Fraction of the neighbours we are closer to the goal than -- ordinal, no absolute scale."""
    finite = [value for value in field.neighbour_distances.values() if np.isfinite(value)]
    if not finite or not field.is_connected:
        return NEUTRAL_RANK
    return float(np.mean([value > field.distance for value in finite]))


def _descent_hint(view: LocalView, field: FieldOutput) -> tuple[float, float]:
    """Unit vector toward the neighbour reporting the lowest field value."""
    best_id, best_value = None, np.inf
    for neighbour_id, value in field.neighbour_distances.items():
        if np.isfinite(value) and value < best_value:
            best_id, best_value = neighbour_id, value
    if best_id is None or best_value >= field.distance:
        return 0.0, 0.0

    matches = np.flatnonzero(view.neighbour_ids == best_id)
    if matches.size == 0:
        return 0.0, 0.0
    offset = view.neighbour_offsets[matches[0]]
    norm = float(np.linalg.norm(offset))
    if norm < MIN_BEARING_NORM:
        return 0.0, 0.0
    return float(offset[0] / norm), float(offset[1] / norm)
