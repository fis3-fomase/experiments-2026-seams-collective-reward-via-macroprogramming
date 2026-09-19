"""Distributed gradient field computation toward a goal via local neighbourhood exchanges.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

from phyelds.calculus import aggregate, neighbors, remember
from phyelds.libraries.device import sense, store
from phyelds.libraries.distances import neighbors_distances
from phyelds.libraries.spreading import broadcast, distance_to
from phyelds.libraries.time import counter


@dataclass(frozen=True, slots=True)
class FieldOutput:
    """What one agent knows after a round of the collective computation.

    This is the *entire* interface between the coordination layer and the learning layer.
    """

    distance: float
    """Distributed estimate of the distance to the goal. ``inf`` until the field reaches us."""
    delta: float
    """``distance(t-1) - distance(t)``, computed inside the aggregate program via ``remember``."""
    is_source: bool
    """Whether this agent could sense the goal directly this round."""
    is_obstructed: bool = False
    """Whether this agent sensed an obstacle and therefore branched out of the field."""
    neighbour_distances: dict[int, float] = field(default_factory=dict)
    """Estimates received from neighbours this round, keyed by their id."""
    info_age: float = 0.0
    """Rounds since the information behind our estimate left a source."""

    @property
    def is_connected(self) -> bool:
        """True once the field has actually propagated this far."""
        return isfinite(self.distance)


@aggregate
def goal_gradient(max_estimate: float = float("inf")) -> float:
    """Distributed distance-to-goal, plus the temporal delta the reward is built from.
    """
    distances = neighbors_distances()
    is_source = bool(sense("goal_detected"))
    # `sense` returns None for a sensor a scenario does not provide, so obstacle-free worlds and
    # the existing tests keep working unchanged.
    is_obstructed = bool(sense("obstacle_detected"))

    if is_obstructed:
        estimate = float("inf")
    else:
        raw_estimate = float(distance_to(is_source, distances))
        estimate = min(raw_estimate, max_estimate) if isfinite(raw_estimate) else raw_estimate

    set_previous, previous = remember(estimate)
    previous_value = float(previous)
    both_finite = isfinite(previous_value) and isfinite(estimate)
    delta = (previous_value - estimate) if both_finite else 0.0
    set_previous(estimate)

    neighbour_estimates = dict(neighbors(estimate).exclude_self())

    round_index = float(counter())
    source_round = float(broadcast(is_source, round_index, distances))
    info_age = max(0.0, round_index - source_round)

    store("distance", estimate)
    store("delta", delta)
    store("is_source", is_source)
    store("is_obstructed", is_obstructed)
    store("neighbour_distances", neighbour_estimates)
    store("info_age", info_age)
    return estimate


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
    )
