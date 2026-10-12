"""A non-learning control baseline."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from swarm_rl.config import RLConfig
from swarm_rl.rl.base import ActionSample, AgentLearner


class RandomLearner(AgentLearner):
    """Uniform random velocity commands; stores nothing, learns nothing."""

    def __init__(self, agent_id: int, features: Sequence[str], config: RLConfig, seed: int) -> None:
        self.agent_id = agent_id
        self.obs_dim = len(features)
        self.config = config
        self._rng = np.random.default_rng(seed + agent_id)

    def act(self, observation: np.ndarray, *, deterministic: bool = False) -> ActionSample:
        action = self._rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        return ActionSample(env=action, raw=action)

    def observe_transition(
        self,
        observation: np.ndarray,
        action: ActionSample,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
    ) -> None:
        return None

    def update(self, *, collect_metrics: bool = False) -> dict[str, float]:
        return {}

    @property
    def learns(self) -> bool:
        return False
