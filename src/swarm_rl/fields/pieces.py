"""Composable pieces of an aggregate program, written as ordinary Python decorators.

A *field* here is a zero-argument callable run once per node per round inside an aggregate
program, returning that node's value (``inf`` meaning "the field has not reached me"). Every
piece takes a field and returns a field, so a program reads bottom-up as a stack of decorators::

    @unreached_as(-1.0)
    @clip(-1.0, 1.0)
    @temporal_delta
    @blocked_by("obstacle")
    def collective_goal() -> float:
        return distance_to(sense("goal"), neighbors_distances())

or, equivalently, as plain calls: ``clip(-1.0, 1.0)(temporal_delta(blocked_by("obstacle")(f)))``.

Each piece runs the field it wraps inside its own aligned frame. Phyelds matches the state and
the messages of a call by its position in the call stack, so this is what keeps the pieces
independent of one another and lets nodes on different branches keep talking to each other on
the calls that follow. The wrapped field may be a plain function or an ``@aggregate`` one (needed
when it branches); ``@aggregate`` must then be its innermost decorator, as Phyelds (>= 7.1.2)
only drops the decorators written above it when it re-executes the function's source.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from math import isfinite

from phyelds.calculus import aggregate, align, neighbors, remember
from phyelds.libraries.device import sense, store

Field = Callable[[], float]
"""One node's value of a field for the current round."""

Piece = Callable[[Field], Field]

UNREACHED = float("inf")
"""The value of a field at a node it has not reached (yet, or because the node branched out)."""


def clip(low: float, high: float) -> Piece:
    """Bound the field to ``[low, high]`` -- but never turn an unreached node into a reached one."""
    if low > high:
        raise ValueError(f"clip needs low <= high, got [{low}, {high}]")

    def piece(field: Field) -> Field:
        @wraps(field)
        def clipped_field() -> float:
            with align("clip"):
                value = float(field())
            return min(max(value, low), high) if isfinite(value) else value

        return clipped_field

    return piece


def unreached_as(value: float) -> Piece:
    """Give ``value`` to the nodes the field has not reached, so that every node has a number.

    This is where a reward decides what an agent without an estimate is paid: it has no
    improvement to measure, and leaving the field must not pay better than a worsening estimate.
    """

    def piece(field: Field) -> Field:
        @wraps(field)
        def total_field() -> float:
            with align("unreached_as"):
                result = float(field())
            return result if isfinite(result) else value

        return total_field

    return piece


def blocked_by(sensor: str) -> Piece:
    """Branch out of the field while ``sensor`` fires: the node neither computes nor relays it.

    A blocked node evaluates nothing of the wrapped field, so it sends no messages for it and its
    neighbours route around it. A sensor the node does not have counts as not firing. The branch
    is a conditional expression, whose sides ``@aggregate`` aligns separately (Phyelds >= 7.2.0):
    the nodes on each side exchange values only with each other, and all of them are back in step
    on the calls that follow.
    """

    def piece(field: Field) -> Field:
        @wraps(field)
        @aggregate
        def guarded_field() -> float:
            return UNREACHED if sense(sensor) else float(field())

        return guarded_field

    return piece


def temporal_delta(field: Field) -> Field:
    """``f(t-1) - f(t)``: how much the field improved since the previous round.

    The improvement is unreached wherever the field is, since there is nothing to compare, and
    ``0`` the round the field arrives: an estimate appearing out of nowhere is not an improvement.
    """

    @wraps(field)
    def delta() -> float:
        with align("temporal_delta"):
            current = float(field())
            set_previous, previous = remember(current)
            previous_value = float(previous)
            set_previous(current)
        if not isfinite(current):
            return UNREACHED
        if not isfinite(previous_value):
            return 0.0
        return previous_value - current

    return delta


def stored(key: str) -> Piece:
    """Expose the field's value as the program output ``key``, passing it through unchanged."""

    def piece(field: Field) -> Field:
        @wraps(field)
        def stored_field() -> float:
            value = float(field())
            store(key, value)
            return value

        return stored_field

    return piece


def exchanged(key: str) -> Piece:
    """Expose what each neighbour computed for this same field, keyed by neighbour id."""

    def piece(field: Field) -> Field:
        @wraps(field)
        def exchanged_field() -> float:
            with align("exchanged"):
                value = float(field())
                store(key, dict(neighbors(value).exclude_self()))
            return value

        return exchanged_field

    return piece
