"""Independent online TD3 implementation for swarm agents using TorchRL."""


from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from tensordict import TensorDict
from tensordict.nn import TensorDictSequential
from torch import nn
from torchrl.data import Bounded, LazyTensorStorage, ReplayBuffer
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import MLP, Actor, AdditiveGaussianModule, ValueOperator
from torchrl.objectives import SoftUpdate, TD3Loss

from swarm_rl.config import RLConfig
from swarm_rl.rl._torch_env import torch
from swarm_rl.rl.base import ActionSample, AgentLearner

ACTION_DIM = 2


class QNetwork(nn.Module):
    """Critic taking observation and action as two positional tensors, as ValueOperator calls it."""

    def __init__(self, obs_dim: int, action_dim: int, hidden: tuple[int, ...]):
        super().__init__()
        self.net = MLP(
            in_features=obs_dim + action_dim,
            out_features=1,
            num_cells=list(hidden),
            activation_class=nn.ReLU,
        )

    def forward(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([observation, action], dim=-1))


class TD3Learner(AgentLearner):
    """One agent's private actor, twin critics, optimisers, buffer and exploration schedule."""

    def __init__(
        self, agent_id: int, features: Sequence[str], config: RLConfig, seed: int
    ) -> None:
        self.agent_id = agent_id
        self.obs_dim = len(features)
        self.config = config
        self._generator = torch.Generator().manual_seed(seed + agent_id)
        torch.manual_seed(seed + agent_id)

        self.action_spec = Bounded(
            low=-1.0, high=1.0, shape=torch.Size([ACTION_DIM]), dtype=torch.float32
        )

        actor_net = nn.Sequential(
            MLP(
                in_features=self.obs_dim,
                out_features=ACTION_DIM,
                num_cells=list(config.hidden),
                activation_class=nn.ReLU,
            ),
            nn.Tanh(),
        )
        self.actor = Actor(
            module=actor_net,
            spec=self.action_spec,
            in_keys=["observation"],
            out_keys=["action"],
        )
        self.critic = ValueOperator(
            module=QNetwork(self.obs_dim, ACTION_DIM, config.hidden),
            in_keys=["observation", "action"],
            out_keys=["state_action_value"],
        )

        self.loss = TD3Loss(
            actor_network=self.actor,
            qvalue_network=self.critic,
            action_spec=self.action_spec,
            num_qvalue_nets=2,
            policy_noise=config.policy_noise,
            noise_clip=config.noise_clip,
            loss_function="smooth_l1",
            delay_actor=True,
            delay_qvalue=True,
            deactivate_vmap=True,
        )
        self.loss.make_value_estimator(gamma=config.gamma)
        self.target_updater = SoftUpdate(self.loss, tau=config.tau)

        self.actor_optimizer = torch.optim.Adam(
            list(self.loss.actor_network_params.flatten_keys().values()),
            lr=config.lr_actor,
            foreach=True,
        )
        self.critic_optimizer = torch.optim.Adam(
            list(self.loss.qvalue_network_params.flatten_keys().values()),
            lr=config.lr_critic,
            foreach=True,
        )

        self.exploration = AdditiveGaussianModule(
            spec=self.action_spec,
            sigma_init=config.sigma_init,
            sigma_end=config.sigma_end,
            annealing_num_steps=config.annealing_num_steps,
        )
        self.explorative_policy = TensorDictSequential(self.actor, self.exploration)

        self.buffer = ReplayBuffer(
            storage=LazyTensorStorage(config.buffer_size, device=torch.device("cpu")),
            batch_size=config.batch_size,
        )
        self._updates = 0
        self._stored = 0

    # -- acting --------------------------------------------------------------------------------

    def act(self, observation: np.ndarray, *, deterministic: bool = False) -> ActionSample:
        observation_tensor = torch.as_tensor(np.asarray(observation, dtype=np.float32))
        with torch.no_grad():
            td = TensorDict({"observation": observation_tensor}, batch_size=[])
            if deterministic:
                with set_exploration_type(ExplorationType.DETERMINISTIC):
                    td = self.actor(td)
            else:
                with set_exploration_type(ExplorationType.RANDOM):
                    td = self.explorative_policy(td)
            action = td["action"].clamp(-1.0, 1.0).numpy().astype(np.float32).copy()
        return ActionSample(env=action, raw=action)

    def exploration_step(self) -> None:
        self.exploration.step(1)

    # -- experience ----------------------------------------------------------------------------

    def observe_transition(
        self,
        observation: np.ndarray,
        action: ActionSample,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
    ) -> None:
        # batch_size=[] with `add` (never [1] with `add`): a phantom leading dim here would be
        # silently trained on. reward/done/terminated carry a trailing singleton dim to line up
        # with the critic's [B, 1] output.
        transition = TensorDict(
            {
                "observation": _as_float32(observation),
                "action": _as_float32(action.raw),
                "next": TensorDict(
                    {
                        "observation": _as_float32(next_observation),
                        "reward": torch.tensor([reward], dtype=torch.float32),
                        "done": torch.tensor([terminated], dtype=torch.bool),
                        "terminated": torch.tensor([terminated], dtype=torch.bool),
                    },
                    batch_size=[],
                ),
            },
            batch_size=[],
        )
        self.buffer.add(transition)
        self._stored += 1

    # -- learning ------------------------------------------------------------------------------

    @property
    def ready(self) -> bool:
        return len(self.buffer) >= max(self.config.batch_size, self.config.warmup_steps)

    def update(self, *, collect_metrics: bool = False) -> dict[str, float]:
        if not self.ready:
            return {}
        metrics: dict[str, float] = {}
        for _ in range(self.config.updates_per_call):
            batch = self.buffer.sample()
            losses = self.loss(batch)
            critic_loss = losses["loss_qvalue"]
            self._updates += 1
            update_actor = self._updates % self.config.policy_delay == 0

            # Both backward passes run before either optimiser step: the actor loss is a function
            # of the critic parameters, so stepping the critic first would invalidate its graph.
            if update_actor:
                actor_loss = losses["loss_actor"]
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward(retain_graph=True)
            # The actor backward also leaves gradients on the critic parameters; clear them.
            self.critic_optimizer.zero_grad(set_to_none=True)
            critic_loss.backward()
            self.critic_optimizer.step()

            if update_actor:
                self.actor_optimizer.step()
                # Target networks follow the delayed policy update, as in the TD3 paper.
                self.target_updater.step()
                if collect_metrics:
                    metrics["loss_actor"] = float(actor_loss.detach())

            if collect_metrics:
                metrics["loss_qvalue"] = float(critic_loss.detach())
                metrics["exploration"] = float(self.exploration.sigma)
        return metrics

    def state_dict(self) -> dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "updates": self._updates,
        }

    def load_state_dict(self, state) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self._updates = int(state.get("updates", 0))


def _as_float32(value) -> torch.Tensor:
    """numpy defaults to float64 and LazyTensorStorage freezes dtypes on the first add."""
    return torch.as_tensor(np.asarray(value, dtype=np.float32))
