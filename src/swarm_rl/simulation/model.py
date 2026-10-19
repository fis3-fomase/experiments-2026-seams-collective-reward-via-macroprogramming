"""Mesa simulation model orchestrating physical motion, Phyelds field rounds, and RL updates.

One simulation step co-evolves the physical swarm, the distributed field and the online learners.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from mesa import Model
from mesa.experimental.continuous_space import ContinuousSpace
from phyelds.mesa import AggregateRuntime

from swarm_rl.config import Config
from swarm_rl.fields.gradient import (
    GOAL_SENSOR,
    OBSTACLE_SENSOR,
    collective_reward,
    field_output_from,
)
from swarm_rl.metrics import collective_metrics, learning_metrics
from swarm_rl.observations import LocalView, build_observation, feature_names
from swarm_rl.rewards import make_reward_fn
from swarm_rl.rl.base import make_learner, make_pool
from swarm_rl.simulation.agent import SwarmAgent
from swarm_rl.simulation.collector import StepSafeDataCollector
from swarm_rl.simulation.environment import Environment

MAX_SPAWN_ATTEMPTS = 100
"""Redraws allowed for agents spawned inside an obstacle before the layout is declared unusable."""


class SwarmModel(Model):
    """mobile agents, one Phyelds field, one independent online learner each."""

    def __init__(self, config: Config, *, collect_snapshots: bool | None = None):
        # Mesa seeds both `self.random` and `self.rng` from an integer `rng` argument.
        super().__init__(rng=config.seed)
        self.config = config
        self.environment = Environment.from_config(config.simulation)
        self.runtime = AggregateRuntime(
            collective_reward(config.reward, config.phyelds.max_distance),
            neighbors=self._neighbours_of,
            sensors=self._sensors_of,
        )
        self.reward_fn = make_reward_fn(config.reward, config.phyelds)
        self.features = feature_names(config.observation)
        self.obs_dim = len(self.features)

        self.space = ContinuousSpace(
            self.environment.bounds,
            torus=False,
            random=self.random,
            n_agents=config.simulation.agents,
        )

        rng = np.random.default_rng(config.seed)
        self.swarm: list[SwarmAgent] = []
        for index, position in enumerate(self._spawn_positions(rng)):
            learner = make_learner(index, self.features, config.rl, config.seed)
            self.swarm.append(SwarmAgent(self, self.space, position, learner))

        # Phyelds node ids are the agents' own ids, so field data joins with neighbourhood data.
        self.ids: list[int] = [agent.unique_id for agent in self.swarm]
        self._index_of: dict[int, int] = {aid: i for i, aid in enumerate(self.ids)}
        for agent, agent_id in zip(self.swarm, self.ids, strict=True):
            agent.learner.agent_id = agent_id

        self._share_parameters()
        self._load_initial_policy()
        self.pool = make_pool(self, config.rl)

        self._goal_velocity = np.asarray(config.simulation.goal_drift_velocity, dtype=np.float64)
        self._positions = np.zeros((len(self.swarm), 2))
        self._adjacency = np.zeros((len(self.swarm), len(self.swarm)), dtype=bool)
        self.last_metrics: dict[str, float] = {}
        self.snapshots: list[dict[str, Any]] = []
        self.q_snapshots: list[dict[str, Any]] = []
        self.collect_snapshots = (
            collect_snapshots
            if collect_snapshots is not None
            else config.logging.snapshot_every > 0
        )

        self.datacollector = StepSafeDataCollector(
            model_reporters={
                name: (lambda model, key=name: model.last_metrics.get(key, float("nan")))
                for name in self._metric_names()
            }
        )

    # -- setup ---------------------------------------------------------------------------------

    def _share_parameters(self) -> None:
        """Parameter sharing: every tabular learner writes into the *same* table.

        Centralised training, decentralised execution -- the experience of the whole swarm lands in
        one table while each agent still acts on its own observation and its own epsilon draw.
        Assigning the arrays (rather than copying them) is what makes the sharing real: the
        in-place update in ``observe_transition`` is then visible to everybody.
        """
        if not self.config.rl.parameter_sharing:
            return
        learners = [agent.learner for agent in self.swarm]
        if not hasattr(learners[0], "q_table"):
            return  # gnn_dqn shares by construction; nothing to wire up here
        table, visits = learners[0].q_table, learners[0].visits
        for learner in learners[1:]:
            learner.q_table, learner.visits = table, visits

    def _load_initial_policy(self) -> None:
        """Deploy phase of CTDE: start from a table trained in an earlier run."""
        path = self.config.rl.init_q
        if not path:
            return
        with np.load(path) as data:
            tables, visits = data["tables"][-1], data["visits"][-1]
        for index, agent in enumerate(self.swarm):
            # One trained table broadcast to everybody (parameter sharing), or one table each.
            source = 0 if len(tables) == 1 else index % len(tables)
            agent.learner.load_state_dict({"q_table": tables[source], "visits": visits[source]})

    def _spawn_positions(self, rng: np.random.Generator) -> np.ndarray:
        region = self.config.simulation.spawn_region
        if region is None:
            low = np.zeros(2)
            high = np.array([self.environment.width, self.environment.height])
        else:
            low = np.array(region[:2], dtype=np.float64)
            high = np.array(region[2:], dtype=np.float64)
        positions = rng.uniform(low, high, size=(self.config.simulation.agents, 2))

        margin = max(
            self.environment.obstacle_sensing_radius,
            self.environment.max_speed * self.environment.dt,
        )
        for _ in range(MAX_SPAWN_ATTEMPTS):
            blocked = np.array([self.environment.clearance(p) <= margin for p in positions])
            if not blocked.any():
                return positions
            positions[blocked] = rng.uniform(low, high, size=(int(blocked.sum()), 2))
        raise ValueError("spawn_region is (almost) entirely covered by obstacles")

    @staticmethod
    def _metric_names() -> tuple[str, ...]:
        return (
            "true_distance_mean",
            "true_distance_median",
            "true_distance_min",
            "agents_in_goal_region",
            "agents_near_goal",
            "boundary_pinned",
            "field_estimate_mean",
            "field_estimate_error",
            "field_coverage",
            "n_sources",
            "agents_obstructed",
            "goal_x",
            "goal_y",
            "connected_components",
            "mean_degree",
            "reward_mean",
            "reward_min",
            "reward_max",
            "loss_actor",
            "loss_qvalue",
            "loss_q",
            "exploration",
        )

    # -- the physical layer --------------------------------------------------------------------

    def update_neighborhoods(self) -> np.ndarray:
        """Recompute the communication graph. Symmetric by construction."""
        positions = np.array([agent.position for agent in self.swarm], dtype=np.float64)
        deltas = positions[:, None, :] - positions[None, :, :]
        distances = np.linalg.norm(deltas, axis=-1)
        adjacency = distances <= self.environment.communication_radius
        # A wall stops the radio as well as the bodies, which is what bends the field around it.
        adjacency &= ~self.environment.occluded_links(positions)
        np.fill_diagonal(adjacency, False)
        self._positions, self._adjacency = positions, adjacency
        return adjacency

    def _neighbours_of(self, agent: SwarmAgent) -> list[SwarmAgent]:
        row = self._adjacency[self._index_of[agent.unique_id]]
        return [self.swarm[j] for j in np.flatnonzero(row)]

    def _sensors_of(self, agent: SwarmAgent) -> dict[str, Any]:
        """What a Phyelds node senses besides its position (which the runtime adds itself).

        Both flags are local sensors, not world state.
        """
        return {
            GOAL_SENSOR: agent.senses_goal(),
            OBSTACLE_SENSOR: agent.senses_obstacle(),
        }

    def _local_view(self, agent: SwarmAgent) -> LocalView:
        index = self._index_of[agent.unique_id]
        neighbour_indices = np.flatnonzero(self._adjacency[index])
        if neighbour_indices.size:
            offsets = self._positions[neighbour_indices] - self._positions[index]
            velocities = np.array(
                [self.swarm[j].normalised_velocity for j in neighbour_indices], dtype=np.float64
            )
            ids = np.array([self.ids[j] for j in neighbour_indices], dtype=np.int64)
        else:
            offsets = np.zeros((0, 2))
            velocities = np.zeros((0, 2))
            ids = np.zeros(0, dtype=np.int64)
        return LocalView(
            velocity=agent.normalised_velocity,
            position=agent.position,
            neighbour_ids=ids,
            neighbour_offsets=offsets,
            neighbour_velocities=velocities,
        )

    # -- the step ------------------------------------------------------------------------------

    def step(self) -> None:
        """Execute one simulation step across neighbourhoods, field round, and learner updates."""
        config = self.config
        drift_after = config.simulation.goal_drift_after
        # Mesa bumps ``self.steps`` before this body runs, so ">" is what keeps the goal still
        # for exactly ``goal_drift_after`` steps.
        if drift_after and self.steps > drift_after:
            self._goal_velocity = self.environment.drift_goal(self._goal_velocity)
        self.update_neighborhoods()

        self.runtime.run_round(self.swarm)
        fields = {aid: field_output_from(out) for aid, out in self.runtime.outputs.items()}
        for agent in self.swarm:
            agent.field = fields[agent.unique_id]

        observations = {
            agent.unique_id: build_observation(
                self._local_view(agent),
                fields[agent.unique_id],
                observation=config.observation,
                phyelds=config.phyelds,
                simulation=config.simulation,
            )
            for agent in self.swarm
        }

        transitions = []
        rewards: list[float] = []
        for agent in self.swarm:
            reward = self.reward_fn(fields[agent.unique_id])
            rewards.append(reward)
            if agent.pending is not None:
                previous_obs, previous_action = agent.pending
                transitions.append(
                    (
                        agent.unique_id,
                        previous_obs,
                        previous_action,
                        reward,
                        observations[agent.unique_id],
                        False,  # never terminated: this is a continuing task
                    )
                )
        self.pool.observe_all(transitions)

        actions = self.pool.act_all(observations)
        for agent in self.swarm:
            action = actions[agent.unique_id]
            agent.pending = (observations[agent.unique_id], action)
            agent.apply(action)

        collect = self.steps % config.logging.log_every == 0
        update_metrics = self.pool.update_all(self.steps, collect_metrics=collect)
        self.pool.exploration_step()

        self._record(rewards, update_metrics)

    # -- evaluation ----------------------------------------------------------------------------

    def _record(self, rewards: list[float], update_metrics: dict[str, float]) -> None:
        true_distances = np.array(
            [self.environment.true_distance(agent.position) for agent in self.swarm]
        )
        metrics = collective_metrics(
            true_distances,
            [agent.field for agent in self.swarm],
            self._adjacency,
            self.environment.goal_region_radius,
            positions=self._positions,
            environment_size=self.config.simulation.environment_size,
        )
        metrics.update(learning_metrics(rewards, update_metrics))
        metrics["goal_x"], metrics["goal_y"] = (float(v) for v in self.environment.goal)
        metrics["step"] = float(self.steps)
        self.last_metrics = metrics
        self.datacollector.collect(self)

        q_every = self.config.logging.q_snapshot_every
        if q_every and self.steps % q_every == 0 and hasattr(self.swarm[0].learner, "q_table"):
            # Shared tables are the same object for every agent, so store one row in that case.
            learners = (
                [self.swarm[0].learner]
                if self.config.rl.parameter_sharing
                else [agent.learner for agent in self.swarm]
            )
            self.q_snapshots.append(
                {
                    "step": self.steps,
                    "tables": np.stack([learner.q_table for learner in learners]).astype(
                        np.float32
                    ),
                    "visits": np.stack([learner.visits for learner in learners]),
                }
            )

        snapshot_every = self.config.logging.snapshot_every
        if self.collect_snapshots and snapshot_every and self.steps % snapshot_every == 0:
            self.snapshots.append(
                {
                    "step": self.steps,
                    "positions": self._positions.copy(),
                    "field": np.array([agent.field.distance for agent in self.swarm]),
                    "sources": np.array([agent.field.is_source for agent in self.swarm]),
                    "goal": self.environment.goal.copy(),
                }
            )

    def run(self, steps: int | None = None) -> None:
        for _ in range(steps if steps is not None else self.config.simulation.max_steps):
            self.step()
