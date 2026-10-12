"""Learner interfaces and scheduling pool for independent per-agent RL algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from swarm_rl.config import RLConfig


@dataclass(frozen=True, slots=True)
class ActionSample:
    """What the environment applies, and what the replay buffer stores."""

    env: np.ndarray
    """(2,) float32 velocity command in [-1, 1]^2."""
    raw: np.ndarray
    """What goes into the buffer: (2,) float32 for TD3, (1,) int64 for the discrete learners."""


class AgentLearner(ABC):
    """One autonomous online learner. Constructed once per agent, never shared."""

    agent_id: int
    obs_dim: int

    @abstractmethod
    def act(self, observation: np.ndarray, *, deterministic: bool = False) -> ActionSample:
        """Choose an action for the current observation."""

    @abstractmethod
    def observe_transition(
        self,
        observation: np.ndarray,
        action: ActionSample,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
    ) -> None:
        """Record one step of experience."""

    @abstractmethod
    def update(self, *, collect_metrics: bool = False) -> dict[str, float]:
        """Perform an online learning update. Returns ``{}`` while still warming up."""

    def exploration_step(self) -> None:  # noqa: B027 -- optional hook, a no-op by default
        """Advance the exploration schedule. Called once per simulation step, never per update."""

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        return None

    @property
    def learns(self) -> bool:
        """False for fixed policies such as the random baseline."""
        return True


class LearnerPool(Protocol):
    """How the simulation drives a population of learners."""

    def act_all(
        self, observations: Mapping[int, np.ndarray], *, deterministic: bool = False
    ) -> dict[int, ActionSample]: ...

    def observe_all(
        self, transitions: Sequence[tuple[int, np.ndarray, ActionSample, float, np.ndarray, bool]]
    ) -> None: ...

    def update_all(self, step: int, *, collect_metrics: bool = False) -> dict[str, float]: ...

    def exploration_step(self) -> None: ...


class RoundRobinPool:
    """Independent learners with staggered updates.

    Every learner updates exactly once every ``update_every`` steps, on a cohort fixed by agent id
    (``agent_id % update_every``).
    """

    def __init__(self, learners: Mapping[int, AgentLearner], update_every: int = 1) -> None:
        self.learners: dict[int, AgentLearner] = dict(learners)
        self.update_every = max(1, int(update_every))
        self._cohort = {
            agent_id: index % self.update_every
            for index, agent_id in enumerate(sorted(self.learners))
        }

    def act_all(
        self, observations: Mapping[int, np.ndarray], *, deterministic: bool = False
    ) -> dict[int, ActionSample]:
        return {
            agent_id: self.learners[agent_id].act(observation, deterministic=deterministic)
            for agent_id, observation in observations.items()
        }

    def observe_all(
        self, transitions: Sequence[tuple[int, np.ndarray, ActionSample, float, np.ndarray, bool]]
    ) -> None:
        for agent_id, obs, action, reward, next_obs, terminated in transitions:
            self.learners[agent_id].observe_transition(obs, action, reward, next_obs, terminated)

    def update_all(self, step: int, *, collect_metrics: bool = False) -> dict[str, float]:
        due = step % self.update_every
        totals: dict[str, float] = {}
        counts: dict[str, int] = {}
        for agent_id, learner in self.learners.items():
            if self._cohort[agent_id] != due:
                continue
            metrics = learner.update(collect_metrics=collect_metrics)
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + value
                counts[key] = counts.get(key, 0) + 1
        return {key: totals[key] / counts[key] for key in totals}

    def exploration_step(self) -> None:
        for learner in self.learners.values():
            learner.exploration_step()

    def scheduled_at(self, step: int) -> Iterable[int]:
        """Agent ids whose learners update at ``step`` (used by tests)."""
        due = step % self.update_every
        return (agent_id for agent_id, cohort in self._cohort.items() if cohort == due)


def linear_epsilon_step(eps: float, config: RLConfig) -> float:
    """One step of the linear epsilon schedule, from ``eps_init`` to ``eps_end`` over
    ``annealing_num_steps`` simulation steps, then flat."""
    decrement = (config.eps_init - config.eps_end) / config.annealing_num_steps
    return max(config.eps_end, eps - decrement)


def make_pool(model: Any, config: RLConfig) -> LearnerPool:
    """Pick how the population is driven: one learner per agent, or one shared network.

    ``RoundRobinPool`` keeps the independent-learner setup the repo is built around. ``gnn_dqn``
    is the opposite regime -- a single set of parameters, fed the whole communication graph -- and
    it is the reason ``LearnerPool`` is a protocol rather than a concrete class.
    """
    if config.algorithm == "gnn_dqn":
        from swarm_rl.rl.gnn_dqn import GraphDQNPool

        return GraphDQNPool(model, config)
    return RoundRobinPool(
        {agent.unique_id: agent.learner for agent in model.swarm},
        update_every=config.update_every,
    )


def make_learner(
    agent_id: int, features: Sequence[str], config: RLConfig, seed: int
) -> AgentLearner:
    """Construct one independent learner.

    ``features`` is the observation layout (see ``observations.feature_names``); learners that
    need to interpret individual dimensions, such as the tabular one, select them by name.
    Torch is imported lazily so the random and tabular baselines stay fast to start.
    """
    if config.algorithm == "random":
        from swarm_rl.rl.random_policy import RandomLearner

        return RandomLearner(agent_id, features, config, seed)
    if config.algorithm == "tabular":
        from swarm_rl.rl.q_learning import TabularQLearner

        return TabularQLearner(agent_id, features, config, seed)
    if config.algorithm == "td3":
        from swarm_rl.rl.td3 import TD3Learner

        return TD3Learner(agent_id, features, config, seed)
    if config.algorithm == "dqn":
        from swarm_rl.rl.dqn import DQNLearner

        return DQNLearner(agent_id, features, config, seed)
    if config.algorithm == "gnn_dqn":
        from swarm_rl.rl.gnn_dqn import SharedPolicyStub

        return SharedPolicyStub(agent_id, features)
    raise ValueError(f"unknown rl algorithm: {config.algorithm}")
