"""The mobile agent: a body in Mesa's continuous space plus its own independent learner."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from mesa.experimental.continuous_space import ContinuousSpaceAgent

from swarm_rl.fields.gradient import FieldOutput
from swarm_rl.rl.base import ActionSample, AgentLearner

if TYPE_CHECKING:  # pragma: no cover
    from swarm_rl.simulation.model import SwarmModel


class SwarmAgent(ContinuousSpaceAgent):
    """One swarm member.

    It holds three things that must not be confused: its body (position/velocity, owned by Mesa),
    its participation in the collective computation (``field``), and its private learner.
    """

    def __init__(self, model: SwarmModel, space, position: np.ndarray, learner: AgentLearner):
        super().__init__(space, model)
        self.position = np.asarray(position, dtype=np.float64)
        self.velocity = np.zeros(2, dtype=np.float64)
        self.learner = learner
        self.field: FieldOutput | None = None
        self.pending: tuple[np.ndarray, ActionSample] | None = None
        """The (observation, action) awaiting the reward that the next field round will reveal."""

    @property
    def normalised_velocity(self) -> np.ndarray:
        """Own velocity in [-1, 1], which is how the learner sees it."""
        max_speed = self.model.environment.max_speed
        if max_speed <= 0:
            return np.zeros(2, dtype=np.float64)
        return self.velocity / max_speed

    def senses_goal(self) -> bool:
        """Local sensor: only agents physically near the goal can detect it."""
        return self.model.environment.senses_goal(self.position)

    def senses_obstacle(self) -> bool:
        """Local sensor: is there an obstacle within proximity range?"""
        return self.model.environment.senses_obstacle(self.position)

    def apply(self, action: ActionSample) -> None:
        """Move according to the chosen action."""
        self.position, self.velocity = self.model.environment.integrate(self.position, action.env)
