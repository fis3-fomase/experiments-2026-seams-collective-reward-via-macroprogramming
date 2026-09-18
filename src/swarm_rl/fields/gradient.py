"""Distributed gradient field computation toward a goal via local neighbourhood exchanges.

Agents only sense boolean ``goal_detected``; gradient distances propagate hop-by-hop.
Aggregate functions must remain module-level and use conditional expressions instead of ``if`` statements.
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
    It deliberately contains no simulator state.
    """

    distance: float
    """Distributed estimate of the distance to the goal. ``inf`` until the field reaches us."""
    delta: float
    """``distance(t-1) - distance(t)``, computed inside the aggregate program via ``remember``."""
    is_source: bool
    """Whether this agent could sense the goal directly this round."""
    neighbour_distances: dict[int, float] = field(default_factory=dict)
    """Estimates received from neighbours this round, keyed by their id."""
    info_age: float = 0.0
    """Rounds since the information behind our estimate left a source.

    Nothing an agent can sense: the source's round counter is *broadcast* back down the same
    gradient, so this is the collective computation telling each agent how old its own belief is.
    With a stable source it settles at the hop count to the nearest one; when every source moves
    out of range it grows without bound, which is exactly the rising-value failure made visible.
    """

    @property
    def is_connected(self) -> bool:
        """True once the field has actually propagated this far."""
        return isfinite(self.distance)


@aggregate
def goal_gradient(max_estimate: float = float("inf")) -> float:
    """Distributed distance-to-goal, plus the temporal delta the reward is built from.

    ``distance_to`` is Phyelds' own gradient: each device keeps the minimum over
    ``neighbour estimate + distance to that neighbour``, so information about the goal spreads
    one hop per round starting from the source agents.

    ``max_estimate`` caps the *reported* value. When every source moves out of sensing range the
    gradient has nothing to anchor it and the estimates inflate without bound (the classic
    rising-value problem). Capping keeps the reported value -- and therefore the reward -- bounded
    while the swarm waits for a source to reappear. The propagated state is left untouched.

    An *unreached* agent keeps its infinite estimate: "the field never got here" is a different
    state from "the field says it is very far", and both the observation and the reward treat
    them differently. Capping that infinity would silently mark every agent as connected.
    """
    distances = neighbors_distances()
    is_source = bool(sense("goal_detected"))
    raw_estimate = float(distance_to(is_source, distances))
    estimate = min(raw_estimate, max_estimate) if isfinite(raw_estimate) else raw_estimate

    # `remember` is the field-calculus state operator: `previous` is what we stored last round.
    # Computing the delta here (rather than in Python) keeps the reward an output of the
    # collective computation itself.
    set_previous, previous = remember(estimate)
    previous_value = float(previous)
    both_finite = isfinite(previous_value) and isfinite(estimate)
    delta = (previous_value - estimate) if both_finite else 0.0
    set_previous(estimate)

    # What the neighbours transmitted this round. This is field data, not simulator data:
    # it is exactly what arrived over the (radius-limited) links.
    neighbour_estimates = dict(neighbors(estimate).exclude_self())

    # Broadcast the source's round counter back down the gradient: the age of the belief, which
    # no local sensor could ever provide. Unreached devices start their own counter, so the
    # value is only meaningful where the field arrived -- the observation layer gates on that.
    round_index = float(counter())
    source_round = float(broadcast(is_source, round_index, distances))
    info_age = max(0.0, round_index - source_round)

    store("distance", estimate)
    store("delta", delta)
    store("is_source", is_source)
    store("neighbour_distances", neighbour_estimates)
    store("info_age", info_age)
    return estimate


def field_output_from(outputs: dict[str, object]) -> FieldOutput:
    """Adapt the aggregate program's stored outputs into the typed record above."""
    return FieldOutput(
        distance=float(outputs["distance"]),  # type: ignore[arg-type]
        delta=float(outputs["delta"]),  # type: ignore[arg-type]
        is_source=bool(outputs["is_source"]),
        neighbour_distances={
            int(k): float(v)
            for k, v in dict(outputs.get("neighbour_distances", {})).items()  # type: ignore[arg-type]
        },
        info_age=float(outputs["info_age"]),  # type: ignore[arg-type]
    )
