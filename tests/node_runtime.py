"""Run aggregate programs on plain node ids: a field test needs a topology, not a swarm."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import mesa
from phyelds.mesa import AggregateRuntime

from swarm_rl.fields.gradient import FieldOutput, collective_reward, field_output_from

SensorsOf = Callable[[int], dict[str, Any]]
NeighboursOf = Callable[[int], Iterable[int]]


class NodeRuntime:
    """``phyelds.mesa.AggregateRuntime`` on bare Mesa agents, one per node id.

    Each agent's ``unique_id`` is overwritten with its node id, so whatever the program keys by
    neighbour (``neighbour_distances``, ``exchanged``) stays keyed by the ids the test chose.
    """

    def __init__(self, program: Callable[[], Any] | None = None) -> None:
        self._model = mesa.Model(rng=0)
        self._nodes: dict[int, mesa.Agent] = {}
        self._sensors_of: SensorsOf = dict
        self._neighbours_of: NeighboursOf = list
        self.runtime = AggregateRuntime(
            collective_reward() if program is None else program,
            neighbors=lambda agent: [self._node(j) for j in self._neighbours_of(agent.unique_id)],
            sensors=lambda agent: self._sensors_of(agent.unique_id),
        )

    def _node(self, node_id: int) -> mesa.Agent:
        if node_id not in self._nodes:
            agent = mesa.Agent(self._model)
            agent.unique_id = node_id
            self._nodes[node_id] = agent
        return self._nodes[node_id]

    def run_round_outputs(
        self, node_ids: Iterable[int], sensors_of: SensorsOf, neighbours_of: NeighboursOf
    ) -> dict[int, dict[str, Any]]:
        """One synchronous round; what each node's program stored, untyped."""
        self._sensors_of, self._neighbours_of = sensors_of, neighbours_of
        self.runtime.run_round([self._node(node_id) for node_id in node_ids])
        return self.runtime.outputs

    def run_round(
        self, node_ids: Iterable[int], sensors_of: SensorsOf, neighbours_of: NeighboursOf
    ) -> dict[int, FieldOutput]:
        """One synchronous round of ``collective_reward``-like programs, typed."""
        outputs = self.run_round_outputs(node_ids, sensors_of, neighbours_of)
        return {node_id: field_output_from(stored) for node_id, stored in outputs.items()}
