"""Independent online tabular Q-learning over discretised continuous observations."""


from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from swarm_rl.config import RLConfig
from swarm_rl.rl.base import ActionSample, AgentLearner
from swarm_rl.rl.discrete_actions import ACTIONS, N_ACTIONS

PREFERRED_FEATURES: tuple[str, ...] = (
    "field_distance",
    "field_delta",
    "field_local_variation",
    "descent_dx",
    "descent_dy",
)
"""Discretised dimensions, in priority order. All of them come from the Phyelds field."""


class TabularQLearner(AgentLearner):
    """Epsilon-greedy Q-learning over a discretised view of the field signal."""

    def __init__(
        self, agent_id: int, features: Sequence[str], config: RLConfig, seed: int
    ) -> None:
        self.agent_id = agent_id
        self.obs_dim = len(features)
        self.config = config
        self._rng = np.random.default_rng(seed + agent_id)

        self.feature_indices = np.array(
            [features.index(name) for name in PREFERRED_FEATURES if name in features],
            dtype=np.int64,
        )
        if self.feature_indices.size == 0:
            # Layouts without field features (e.g. ``goal_only``) discretise whatever they have.
            self.feature_indices = np.arange(len(features), dtype=np.int64)

        self.bins = max(2, int(config.tabular_bins))
        self.q_table = np.zeros((self.bins**self.feature_indices.size, N_ACTIONS), dtype=np.float64)
        self.visits = np.zeros(self.q_table.shape[0], dtype=np.int32)
        """How often each row was actually experienced -- the clustering only trusts visited rows."""
        self._eps = float(config.eps_init)
        self._updates = 0

    # -- discretisation ------------------------------------------------------------------------

    def _state_index(self, observation: np.ndarray) -> int:
        """Map the selected features (all in [-1, 1]) onto a single table row."""
        values = np.asarray(observation, dtype=np.float64)[self.feature_indices]
        scaled = (np.clip(values, -1.0, 1.0) + 1.0) / 2.0
        bins = np.minimum((scaled * self.bins).astype(np.int64), self.bins - 1)
        index = 0
        for bin_index in bins:
            index = index * self.bins + int(bin_index)
        return index

    # -- the learner contract ------------------------------------------------------------------

    def act(self, observation: np.ndarray, *, deterministic: bool = False) -> ActionSample:
        if not deterministic and self._rng.random() < self._eps:
            action_index = int(self._rng.integers(N_ACTIONS))
        else:
            row = self.q_table[self._state_index(observation)]
            best = np.flatnonzero(row == row.max())
            action_index = int(self._rng.choice(best))  # break ties at random, not by index
        return ActionSample(env=ACTIONS[action_index].copy(), raw=np.int64(action_index))

    def observe_transition(
        self,
        observation: np.ndarray,
        action: ActionSample,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
    ) -> None:
        """Q-learning updates from the transition itself -- there is nothing to store."""
        if self.config.frozen:  # deploy mode: act on what was learned, learn nothing new
            return
        state = self._state_index(observation)
        next_state = self._state_index(next_observation)
        action_index = int(action.raw)
        bootstrap = 0.0 if terminated else self.config.gamma * self.q_table[next_state].max()
        target = reward + bootstrap
        error = target - self.q_table[state, action_index]
        self.q_table[state, action_index] += self.config.tabular_lr * error
        self.visits[state] += 1
        self._updates += 1
        self._last_error = abs(float(error))

    def update(self, *, collect_metrics: bool = False) -> dict[str, float]:
        """Learning already happened in ``observe_transition``; report progress only."""
        if self._updates == 0:
            return {}
        if not collect_metrics:
            return {}
        return {
            "loss_q": getattr(self, "_last_error", 0.0),
            "exploration": self._eps,
        }

    def exploration_step(self) -> None:
        span = max(1, self.config.annealing_num_steps)
        decrement = (self.config.eps_init - self.config.eps_end) / span
        self._eps = max(self.config.eps_end, self._eps - decrement)

    def state_dict(self) -> dict[str, Any]:
        return {
            "q_table": self.q_table.copy(),
            "visits": self.visits.copy(),
            "eps": self._eps,
            "updates": self._updates,
        }

    def load_state_dict(self, state) -> None:
        """Restore a table. Writes *into* the existing array so parameter sharing survives."""
        self.q_table[:] = np.asarray(state["q_table"], dtype=np.float64)
        if "visits" in state:
            self.visits[:] = np.asarray(state["visits"], dtype=np.int32)
        self._eps = float(state.get("eps", self.config.eps_init))
        self._updates = int(state.get("updates", 0))
