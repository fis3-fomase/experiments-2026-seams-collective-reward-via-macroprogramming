"""Each field piece behaves on its own, and the pieces compose as plain decorators."""

from __future__ import annotations

import math

import pytest
from phyelds.calculus import aggregate
from phyelds.libraries.device import sense

from swarm_rl.fields import AggregateRuntime
from swarm_rl.fields.pieces import (
    blocked_by,
    clip,
    exchanged,
    stored,
    temporal_delta,
    unreached_as,
)

INF = float("inf")


def readings(program, values, blocked=None):
    """Run ``program`` on one isolated node; round ``t`` senses ``values[t]`` as ``"reading"``."""
    runtime = AggregateRuntime(program)
    blocked = blocked or [False] * len(values)
    outputs = []
    for value, is_blocked in zip(values, blocked, strict=True):
        sensors = {"reading": value, "blocked": is_blocked}
        outputs.append(runtime.run_round_outputs([0], lambda _, s=sensors: s, lambda _: [])[0])
    return outputs


def reading() -> float:
    return float(sense("reading"))


def test_temporal_delta_is_the_improvement_between_consecutive_rounds():
    program = stored("out")(temporal_delta(reading))
    out = [o["out"] for o in readings(program, [5.0, 3.0, 4.0, 1.0])]
    assert out == [0.0, 2.0, -1.0, 3.0]


def test_temporal_delta_is_unreached_with_the_field_and_zero_the_round_it_arrives():
    program = stored("out")(temporal_delta(reading))
    out = [o["out"] for o in readings(program, [INF, 3.0, INF, 2.0, 1.0])]
    assert out == [INF, 0.0, INF, 0.0, 1.0]


def test_clip_bounds_finite_values_but_keeps_unreached_ones_unreached():
    program = stored("out")(clip(-1.0, 10.0)(reading))
    out = [o["out"] for o in readings(program, [3.0, 30.0, -5.0, INF])]
    assert out == [3.0, 10.0, -1.0, INF]


def test_clip_rejects_an_empty_interval():
    with pytest.raises(ValueError, match="low"):
        clip(1.0, -1.0)


def test_unreached_as_gives_a_value_to_the_nodes_the_field_has_not_reached():
    program = stored("out")(unreached_as(-1.0)(reading))
    out = [o["out"] for o in readings(program, [3.0, INF, 0.0])]
    assert out == [3.0, -1.0, 0.0]


def test_blocked_by_branches_out_of_the_field_while_the_sensor_fires():
    program = stored("out")(blocked_by("blocked")(reading))
    out = [o["out"] for o in readings(program, [3.0, 3.0, 3.0], blocked=[False, True, False])]
    assert out[0] == 3.0 and math.isinf(out[1]) and out[2] == 3.0


def test_blocked_by_does_not_evaluate_the_field_it_guards():
    def exploding() -> float:
        raise AssertionError("a blocked node must not run the guarded field")

    program = stored("out")(blocked_by("blocked")(exploding))
    assert math.isinf(readings(program, [0.0], blocked=[True])[0]["out"])


def test_a_blocked_node_meets_its_neighbours_again_after_the_branch():
    """Only clear nodes exchange inside the field, yet every node is in step on the next call."""

    @exchanged("after")
    @blocked_by("blocked")
    @exchanged("inside")
    def field() -> float:
        return reading()

    links = {0: [1], 1: [0, 2], 2: [1]}
    sensors = {i: {"reading": float(i), "blocked": i == 1} for i in links}
    runtime = AggregateRuntime(field)
    for _ in range(2):
        out = runtime.run_round_outputs(links, sensors.__getitem__, links.__getitem__)
    assert out[0]["inside"] == {} and "inside" not in out[1]
    assert out[0]["after"] == {1: INF}
    assert out[1]["after"] == {0: 0.0, 2: 2.0}


def test_stored_passes_the_value_through_unchanged():
    program = stored("outer")(temporal_delta(stored("inner")(reading)))
    second = readings(program, [5.0, 3.0])[1]
    assert second == {"inner": 3.0, "outer": 2.0}


def test_exchanged_records_what_the_neighbours_computed_at_the_same_piece():
    program = exchanged("seen")(reading)
    runtime = AggregateRuntime(program)
    values = {0: 1.0, 1: 2.0, 2: 3.0}
    links = {0: [1], 1: [0, 2], 2: [1]}
    for _ in range(2):
        out = runtime.run_round_outputs(values, lambda i: {"reading": values[i]}, links.__getitem__)
    assert out[1]["seen"] == {0: 1.0, 2: 3.0}
    assert out[0]["seen"] == {1: 2.0}


def test_pieces_stack_as_decorators():
    @stored("reward")
    @unreached_as(-1.0)
    @clip(-1.0, 1.0)
    @stored("delta")
    @temporal_delta
    @stored("distance")
    @clip(0.0, 10.0)
    @blocked_by("blocked")
    def distance() -> float:
        return reading()

    rounds = readings(distance, [12.0, 6.0, 6.0, 4.0], blocked=[False, False, True, False])
    assert [r["distance"] for r in rounds] == [10.0, 6.0, INF, 4.0]
    assert [r["delta"] for r in rounds] == [0.0, 4.0, INF, 0.0]
    assert [r["reward"] for r in rounds] == [0.0, 1.0, -1.0, 0.0]


@pytest.mark.parametrize(
    "piece", [clip(0.0, 1.0), unreached_as(0.0), blocked_by("blocked"), temporal_delta]
)
def test_pieces_keep_the_name_of_the_field_they_wrap(piece):
    assert piece(reading).__name__ == "reading"


@stored("delta")
@temporal_delta
@aggregate
def branching_reading() -> float:
    if sense("blocked"):
        return INF
    return reading()


def test_pieces_stack_over_an_aggregate_field_once():
    """An ``@aggregate`` field may branch; the pieces above it must still apply exactly once."""
    rounds = readings(branching_reading, [5.0, 3.0, 3.0], blocked=[False, False, True])
    assert [r["delta"] for r in rounds] == [0.0, 2.0, INF]
