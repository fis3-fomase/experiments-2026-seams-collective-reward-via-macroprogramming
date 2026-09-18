"""A non-learning control baseline.

Running the identical world, identical field and identical metrics with this policy is what makes
any improvement attributable to learning rather than to the geometry of the field.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from swarm_rl.config import RLConfig
from swarm_rl.rl.base import ActionSample, AgentLearner


class RandomLearner(AgentLearner):
    """Uniform random velocity commands; stores nothing, learns nothing."""

    def __init__(
        self, agent_id: int, features: Sequence[str], config: RLConfig, seed: int
    ) -> None:
        self.agent_id = agent_id
        self.obs_dim = len(features)
        self.config = config
        self._rng = np.random.default_rng(seed + agent_id)

    def act(self, observation: np.ndarray, *, deterministic: bool = False) -> ActionSample:
        action = self._rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        return ActionSample(env=action, raw=action)

    def observe_transition(self, observation, action, reward, next_observation, terminated) -> None:
        return None

    def update(self, *, collect_metrics: bool = False) -> dict[str, float]:
        return {}

    @property
    def learns(self) -> bool:
        return False
