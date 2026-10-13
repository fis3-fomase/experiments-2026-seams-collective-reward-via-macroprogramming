"""Mesa <-> Phyelds bridge driving synchronous per-round aggregate computation."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from phyelds import engine
from phyelds.vm import NodeContext
from phyelds.vm.internal import MutableEngine

from swarm_rl.fields.gradient import FieldOutput, collective_reward, field_output_from


class MesaNodeContext(NodeContext):
    """A Phyelds node context backed by a Mesa agent's locally sensed values."""

    def __init__(self, node_id: int, sensors: dict[str, Any]) -> None:
        super().__init__(node_id, dict(sensors), {})


class AggregateRuntime:
    """Runs one round of an aggregate program for every node, keeping per-node field state."""

    def __init__(self, program: Callable[[], Any] | None = None) -> None:
        """``program`` defaults to an uncapped ``collective_reward``."""
        self.program = collective_reward() if program is None else program
        self._state: dict[int, dict[str, Any]] = {}
        self._outbox: dict[int, dict[str, Any]] = {}
        self.rounds = 0

    def reset(self) -> None:
        self._state.clear()
        self._outbox.clear()
        self.rounds = 0

    def run_round(
        self,
        node_ids: Iterable[int],
        sensors_of: Callable[[int], dict[str, Any]],
        neighbours_of: Callable[[int], Iterable[int]],
    ) -> dict[int, FieldOutput]:
        """Execute one synchronous round and return each node's field output."""
        outputs = self.run_round_outputs(node_ids, sensors_of, neighbours_of)
        return {node_id: field_output_from(stored) for node_id, stored in outputs.items()}

    def run_round_outputs(
        self,
        node_ids: Iterable[int],
        sensors_of: Callable[[int], dict[str, Any]],
        neighbours_of: Callable[[int], Iterable[int]],
    ) -> dict[int, dict[str, Any]]:
        """Execute one synchronous round and return what each node's program stored, untyped.

        Any program can run through here, not only one storing every ``FieldOutput`` key.
        """
        previous_outbox = self._outbox  # snapshot => order-independent round
        new_outbox: dict[int, dict[str, Any]] = {}
        results: dict[int, dict[str, Any]] = {}

        for node_id in node_ids:
            inbox = {
                neighbour_id: previous_outbox[neighbour_id]
                for neighbour_id in neighbours_of(node_id)
                if neighbour_id in previous_outbox
            }
            node_engine = MutableEngine()
            engine.set(node_engine)
            context = MesaNodeContext(node_id, sensors_of(node_id))
            node_engine.setup(context, inbox, self._state.get(node_id, {}))

            self.program()

            new_outbox[node_id] = node_engine.cooldown()
            self._state[node_id] = node_engine.state_trace()
            results[node_id] = dict(context.outputs)

        self._outbox = new_outbox
        self.rounds += 1
        return results

    @property
    def state(self) -> Mapping[int, dict[str, Any]]:
        """Per-node aggregate state (read-only view, for tests and debugging)."""
        return self._state
