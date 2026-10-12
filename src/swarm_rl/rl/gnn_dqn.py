"""The learned-communication baseline: one shared graph network over the communication graph."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from torch import nn

from swarm_rl.config import RLConfig
from swarm_rl.rl._torch_env import torch
from swarm_rl.rl.base import ActionSample, AgentLearner
from swarm_rl.rl.discrete_actions import ACTIONS, N_ACTIONS

DIRECTION_CHANNELS = 4
"""How many independently-gated bearing aggregates each layer computes (the learned 'hint')."""
SPATIAL_DIMS = 2
NODE_STREAMS = 3
"""What a layer mixes per node besides the bearings: own state, neighbour mean, their difference."""
DEFAULT_HIDDEN = 64
"""Width used when ``rl.hidden`` is empty."""
DEFAULT_LAYERS = 2
"""Message-passing rounds (hops) used when ``rl.hidden`` is empty."""

AGENT_TRANSITIONS_PER_STORED_GRAPH = 64
"""``rl.buffer_size`` counts agent transitions; one stored graph is worth this many of them."""
MIN_REPLAY_GRAPHS = 32
MIN_GRAPHS_TO_TRAIN = 8
"""Graph transitions the buffer must hold before the first update."""
MAX_AGENT_TRANSITIONS_PER_BATCH = 2048
"""A batch of B graphs is B * n agent transitions; this keeps the product tractable on CPU."""
MIN_GRAPHS_PER_BATCH = 2
MAX_GRAD_NORM = 10.0


class SharedPolicyStub(AgentLearner):
    """Placeholder learner so every ``SwarmAgent`` still owns one. The pool does all the work."""

    def __init__(self, agent_id: int, features: Sequence[str]) -> None:
        self.agent_id = agent_id
        self.obs_dim = len(features)

    def _unreachable(self, *_: Any, **__: Any):
        raise RuntimeError("gnn_dqn acts and learns through GraphDQNPool, not per agent")

    act = observe_transition = update = _unreachable


class GraphQNet(nn.Module):
    """Two rounds of message passing over the communication graph, then per-agent Q values."""

    def __init__(self, obs_dim: int, hidden: int, layers: int = DEFAULT_LAYERS) -> None:
        super().__init__()
        self.encode = nn.Linear(obs_dim, hidden)
        self.gate = nn.ModuleList(nn.Linear(hidden, DIRECTION_CHANNELS) for _ in range(layers))
        self.mix = nn.ModuleList(
            nn.Linear(NODE_STREAMS * hidden + SPATIAL_DIMS * DIRECTION_CHANNELS, hidden)
            for _ in range(layers)
        )
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(hidden, N_ACTIONS))

    def forward(
        self, obs: torch.Tensor, weights: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """``obs`` (B, n, d), ``weights`` (B, n, n) row-normalised adjacency, ``positions`` (B, n, 2)
        already scaled by the communication radius. Returns (B, n, n_actions)."""
        h = torch.relu(self.encode(obs))
        for gate, mix in zip(self.gate, self.mix, strict=True):
            neighbour_mean = weights @ h
            g = torch.tanh(gate(h))  # (B, n, k)
            moments = weights @ torch.cat([g, _outer(g, positions)], dim=-1)
            bearings = moments[..., DIRECTION_CHANNELS:].unflatten(
                -1, (DIRECTION_CHANNELS, SPATIAL_DIMS)
            )
            bearings = bearings - moments[..., :DIRECTION_CHANNELS].unsqueeze(-1) * (
                positions.unsqueeze(-2)
            )
            h = torch.relu(
                mix(
                    torch.cat([h, neighbour_mean, neighbour_mean - h, bearings.flatten(-2)], dim=-1)
                )
            )
        return self.head(h)


def _outer(gates: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """(B, n, k) x (B, n, 2) -> (B, n, 2k): every gate channel times the node's own position."""
    return (gates.unsqueeze(-1) * positions.unsqueeze(-2)).flatten(-2)


class GraphDQNPool:
    """A ``LearnerPool`` backed by one shared ``GraphQNet``: CTDE with parameter sharing."""

    def __init__(self, model: Any, config: RLConfig) -> None:
        self.model = model
        self.config = config
        self.ids: list[int] = list(model.ids)
        self.radius = float(model.config.simulation.communication_radius)
        torch.manual_seed(model.config.seed)

        # `hidden` doubles as the depth: each entry is one message-passing layer, and a layer is one hop
        hidden = int(config.hidden[0]) if config.hidden else DEFAULT_HIDDEN
        layers = max(1, len(config.hidden) or DEFAULT_LAYERS)
        self.net = GraphQNet(model.obs_dim, hidden, layers)
        self.target = GraphQNet(model.obs_dim, hidden, layers)
        self.target.load_state_dict(self.net.state_dict())
        self.optimiser = torch.optim.Adam(self.net.parameters(), lr=config.lr)
        if config.init_policy:
            self.load(config.init_policy)

        self.buffer: deque[dict[str, np.ndarray]] = deque(
            maxlen=max(MIN_REPLAY_GRAPHS, config.buffer_size // AGENT_TRANSITIONS_PER_STORED_GRAPH)
        )
        self._rng = np.random.default_rng(model.config.seed)
        self._eps = config.eps_end if config.frozen else float(config.eps_init)
        self._pending: dict[str, np.ndarray] | None = None
        self._last_loss = float("nan")
        self._updates_done = 0

    # -- the pool contract -----------------------------------------------------------------------

    def act_all(
        self, observations: Mapping[int, np.ndarray], *, deterministic: bool = False
    ) -> dict[int, ActionSample]:
        obs = np.stack([observations[agent_id] for agent_id in self.ids]).astype(np.float32)
        with torch.no_grad():
            values = self.net(
                torch.from_numpy(obs).unsqueeze(0),
                self._weights(self.model._adjacency).unsqueeze(0),
                self._positions().unsqueeze(0),
            )[0]
        actions = values.argmax(dim=-1).numpy()
        if not deterministic and self._eps > 0.0:
            explore = self._rng.random(len(actions)) < self._eps
            actions = np.where(explore, self._rng.integers(N_ACTIONS, size=len(actions)), actions)
        # Kept for the transition we will assemble on the next step, once the rewards are in.
        self._pending = {
            "obs": obs,
            "adjacency": self.model._adjacency.copy(),
            "positions": self.model._positions.astype(np.float32).copy(),
            "actions": actions.astype(np.int64),
        }
        return {
            agent_id: ActionSample(env=ACTIONS[action].copy(), raw=np.int64(action))
            for agent_id, action in zip(self.ids, actions, strict=True)
        }

    def observe_all(
        self, transitions: Sequence[tuple[int, np.ndarray, ActionSample, float, np.ndarray, bool]]
    ) -> None:
        """Close the pending step: the rewards that just arrived belong to the last actions."""
        if self._pending is None or not transitions or self.config.frozen:
            return
        rewards = {agent_id: reward for agent_id, _, _, reward, _, _ in transitions}
        next_obs = {agent_id: obs for agent_id, _, _, _, obs, _ in transitions}
        if len(rewards) != len(self.ids):
            return  # a partial step is not a usable graph transition
        self.buffer.append(
            self._pending
            | {
                "rewards": np.array([rewards[i] for i in self.ids], dtype=np.float32),
                "next_obs": np.stack([next_obs[i] for i in self.ids]).astype(np.float32),
                "next_adjacency": self.model._adjacency.copy(),
                "next_positions": self.model._positions.astype(np.float32).copy(),
            }
        )

    def update_all(self, step: int, *, collect_metrics: bool = False) -> dict[str, float]:
        ready = (
            not self.config.frozen
            and len(self.buffer) >= MIN_GRAPHS_TO_TRAIN
            and step >= self.config.warmup_steps
            and step % max(1, self.config.update_every) == 0
        )
        if ready:
            batch = [
                self.buffer[i] for i in self._rng.integers(len(self.buffer), size=self._batch())
            ]
            loss = self._loss(batch)
            self.optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), MAX_GRAD_NORM)
            self.optimiser.step()
            self._soft_update()
            self._last_loss = float(loss.detach())
            self._updates_done += 1
        if not collect_metrics or self._updates_done == 0:
            return {}
        return {"loss_q": self._last_loss, "exploration": self._eps}

    def exploration_step(self) -> None:
        if self.config.frozen:
            return
        span = max(1, self.config.annealing_num_steps)
        decrement = (self.config.eps_init - self.config.eps_end) / span
        self._eps = max(self.config.eps_end, self._eps - decrement)

    # -- training --------------------------------------------------------------------------------

    def _batch(self) -> int:
        bounded = MAX_AGENT_TRANSITIONS_PER_BATCH // max(1, len(self.ids))
        return max(MIN_GRAPHS_PER_BATCH, min(self.config.batch_size, bounded))

    def _loss(self, batch: Sequence[dict[str, np.ndarray]]) -> torch.Tensor:
        stack = lambda key: torch.from_numpy(np.stack([entry[key] for entry in batch]))
        obs, next_obs = stack("obs"), stack("next_obs")
        actions, rewards = stack("actions"), stack("rewards")
        weights = torch.stack([self._weights(entry["adjacency"]) for entry in batch])
        next_weights = torch.stack([self._weights(entry["next_adjacency"]) for entry in batch])
        positions = stack("positions") / self.radius
        next_positions = stack("next_positions") / self.radius

        values = self.net(obs, weights, positions).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            next_values = self.target(next_obs, next_weights, next_positions)
            if self.config.double_dqn:
                best = self.net(next_obs, next_weights, next_positions).argmax(dim=-1, keepdim=True)
                bootstrap = next_values.gather(-1, best).squeeze(-1)
            else:
                bootstrap = next_values.max(dim=-1).values
            target = rewards + self.config.gamma * bootstrap  # continuing task: never terminated
        return nn.functional.smooth_l1_loss(values, target)

    def _soft_update(self) -> None:
        tau = self.config.tau
        with torch.no_grad():
            for online, target in zip(self.net.parameters(), self.target.parameters(), strict=True):
                target.mul_(1.0 - tau).add_(online, alpha=tau)

    # -- graph plumbing --------------------------------------------------------------------------

    def _weights(self, adjacency: np.ndarray) -> torch.Tensor:
        """Row-normalised adjacency: a message is the *mean* of what the neighbours sent."""
        weights = adjacency.astype(np.float32)
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1.0)
        return torch.from_numpy(weights)

    def _positions(self) -> torch.Tensor:
        """Positions enter only as differences (see ``GraphQNet``), scaled by the radius."""
        return torch.from_numpy(self.model._positions.astype(np.float32) / self.radius)

    # -- CTDE: train once, deploy many times -----------------------------------------------------

    def save(self, path: str | Path) -> None:
        torch.save(self.net.state_dict(), Path(path))

    def load(self, path: str | Path) -> None:
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
        self.net.load_state_dict(state)
        self.target.load_state_dict(state)
