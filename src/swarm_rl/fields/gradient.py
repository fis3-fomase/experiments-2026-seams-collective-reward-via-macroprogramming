"""The macroprogrammed collective reward: a distance-to-goal potential and its improvement."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite

from phyelds.calculus import aggregate, align, neighbors, remember
from phyelds.data import NeighborhoodField
from phyelds.libraries.device import local_position, sense, store
from phyelds.libraries.spreading import distance_to
from phyelds.libraries.time import counter

from swarm_rl.config import RewardConfig
from swarm_rl.fields.pieces import (
    UNREACHED,
    blocked_by,
    clip,
    exchanged,
    stored,
    temporal_delta,
    unreached_as,
)


@dataclass(frozen=True, slots=True)
class FieldOutput:
    """What one agent knows after a round of the collective computation.

    This is the *entire* interface between the coordination layer and the learning layer.
    """

    distance: float
    """Distributed estimate of the distance to the goal. ``inf`` until the field reaches us."""
    delta: float
    """``distance(t-1) - distance(t)``, computed inside the aggregate program via ``remember``.

    ``inf`` while ``distance`` is, and ``0`` the round the field arrives.
    """
    is_source: bool
    """Whether this agent could sense the goal directly this round."""
    is_obstructed: bool = False
    """Whether this agent sensed an obstacle and therefore branched out of the field."""
    neighbour_distances: dict[int, float] = field(default_factory=dict)
    """Estimates received from neighbours this round, keyed by their id."""
    info_age: float = 0.0
    """Rounds since the information behind our estimate left a source."""
    reward: float = 0.0
    """The collective reward the aggregate program computed for this agent: ``delta``, clipped,
    or the disconnection value while the field has not reached us."""

    @property
    def is_connected(self) -> bool:
        """True once the field has actually propagated this far."""
        return isfinite(self.distance)


GOAL_SENSOR = "goal"
OBSTACLE_SENSOR = "obstacle"


def collective_reward(
    reward: RewardConfig | None = None, max_estimate: float = UNREACHED
) -> Callable[[], None]:
    """The swarm program: a distance-to-goal potential, and the reward computed from it.

    The reward is the improvement of the potential since the previous round, bounded by
    ``reward.clip``; an agent the potential has not reached gets ``reward.disconnected_value``.
    Estimates above ``max_estimate`` are clamped to it. A sensor a scenario does not provide reads
    as not firing, so obstacle-free worlds need no obstacle sensor.
    """
    if reward is None:
        reward = RewardConfig()

    @stored("reward")
    @unreached_as(reward.disconnected_value)
    @clip(-reward.clip, reward.clip)
    @stored("delta")
    @temporal_delta
    @exchanged("neighbour_distances")
    @stored("distance")
    @clip(0.0, max_estimate)
    @blocked_by(OBSTACLE_SENSOR)
    @aggregate
    def collective_goal() -> float:
        return float(distance_to(bool(sense(GOAL_SENSOR)), neighbors_distances()))

    def program() -> None:
        with align("collective_reward"):
            is_source = bool(sense(GOAL_SENSOR))
            store("is_source", is_source)
            store("is_obstructed", bool(sense(OBSTACLE_SENSOR)))
            collective_goal()
            store("info_age", _information_age(is_source))

    return program


# Phyelds 8 changed both primitives below (``math.dist``, a Bellman-Ford ``broadcast``). The
# paper's runs used the 7.2 versions, kept here so every result stays regenerable bit for bit.


@aggregate
def neighbors_distances() -> NeighborhoodField[float]:
    """Euclidean distance to each neighbour, summed exactly as Phyelds 7.2 did."""
    x, y = local_position()
    return neighbors(local_position()).map(lambda v: ((v[0] - x) ** 2 + (v[1] - y) ** 2) ** 0.5)


@aggregate
def broadcast(source: bool, data: float, distances: NeighborhoodField[float]) -> float:
    """Phyelds 7.2 ``broadcast``: copy the value of the neighbour with the smallest estimate.

    The edge to that neighbour is ignored, so the value need not come along the shortest path.
    """
    set_cast, cast = remember(data)
    potential = distance_to(source, distances)
    _, nearest = min(zip(neighbors(potential), neighbors(cast), strict=True), key=lambda x: x[0])
    set_cast(data if source else nearest)
    return cast


def _information_age(is_source: bool) -> float:
    """Rounds since the information behind this node's estimate left a source."""
    round_index = float(counter())
    source_round = float(broadcast(is_source, round_index, neighbors_distances()))
    return max(0.0, round_index - source_round)


def field_output_from(outputs: dict[str, object]) -> FieldOutput:
    """Adapt the aggregate program's stored outputs into the typed record above."""
    return FieldOutput(
        distance=float(outputs["distance"]),  # type: ignore[arg-type]
        delta=float(outputs["delta"]),  # type: ignore[arg-type]
        is_source=bool(outputs["is_source"]),
        is_obstructed=bool(outputs["is_obstructed"]),
        neighbour_distances={
            int(k): float(v)
            for k, v in dict(outputs.get("neighbour_distances", {})).items()  # type: ignore[arg-type]
        },
        info_age=float(outputs["info_age"]),  # type: ignore[arg-type]
        reward=float(outputs["reward"]),  # type: ignore[arg-type]
    )
