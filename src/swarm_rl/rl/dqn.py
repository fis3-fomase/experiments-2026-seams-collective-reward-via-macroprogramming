"""Independent online DQN over discrete actions using TorchRL."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from tensordict import TensorDict
from tensordict.nn import TensorDictSequential
from torch import nn
from torchrl.data import Categorical, LazyTensorStorage, ReplayBuffer
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import MLP, EGreedyModule, QValueActor
from torchrl.objectives import DQNLoss, SoftUpdate

from swarm_rl.config import RLConfig
from swarm_rl.rl._torch_env import torch
from swarm_rl.rl.base import ActionSample, AgentLearner
from swarm_rl.rl.discrete_actions import ACTIONS, N_ACTIONS


class DQNLearner(AgentLearner):
    """One agent's private Q-network, target network, buffer and epsilon schedule."""

    def __init__(self, agent_id: int, features: Sequence[str], config: RLConfig, seed: int) -> None:
        self.agent_id = agent_id
        self.obs_dim = len(features)
        self.config = config
        torch.manual_seed(seed + agent_id)

        self.action_spec = Categorical(N_ACTIONS)
        network = MLP(
            in_features=self.obs_dim,
            out_features=N_ACTIONS,
            num_cells=list(config.hidden),
            activation_class=nn.ReLU,
        )
        self.q_actor = QValueActor(
            module=network,
            spec=self.action_spec,
            in_keys=["observation"],
            action_space="categorical",
        )
        self.loss = DQNLoss(
            value_network=self.q_actor,
            loss_function="l2",
            delay_value=True,
            double_dqn=config.double_dqn,
        )
        self.loss.make_value_estimator(gamma=config.gamma)
        self.target_updater = SoftUpdate(self.loss, tau=config.tau)
        self.optimizer = torch.optim.Adam(self.loss.parameters(), lr=config.lr, foreach=True)

        self.exploration = EGreedyModule(
            spec=self.action_spec,
            eps_init=config.eps_init,
            eps_end=config.eps_end,
            annealing_num_steps=config.annealing_num_steps,
        )
        self.explorative_policy = TensorDictSequential(self.q_actor, self.exploration)

        self.buffer = ReplayBuffer(
            storage=LazyTensorStorage(config.buffer_size, device=torch.device("cpu")),
            batch_size=config.batch_size,
        )
        self._updates = 0

    def act(self, observation: np.ndarray, *, deterministic: bool = False) -> ActionSample:
        observation_tensor = torch.as_tensor(np.asarray(observation, dtype=np.float32))
        with torch.no_grad():
            td = TensorDict({"observation": observation_tensor}, batch_size=[])
            if deterministic:
                with set_exploration_type(ExplorationType.DETERMINISTIC):
                    td = self.q_actor(td)
            else:
                with set_exploration_type(ExplorationType.RANDOM):
                    td = self.explorative_policy(td)
            index = int(td["action"].item())
        return ActionSample(env=ACTIONS[index].copy(), raw=np.int64(index))

    def exploration_step(self) -> None:
        self.exploration.step(1)

    def observe_transition(
        self,
        observation: np.ndarray,
        action: ActionSample,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
    ) -> None:
        transition = TensorDict(
            {
                "observation": torch.as_tensor(np.asarray(observation, dtype=np.float32)),
                # 0-d int64: categorical DQN samples actions as [B], not [B, 1].
                "action": torch.tensor(int(action.raw), dtype=torch.int64),
                "next": TensorDict(
                    {
                        "observation": torch.as_tensor(
                            np.asarray(next_observation, dtype=np.float32)
                        ),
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

    @property
    def ready(self) -> bool:
        return len(self.buffer) >= max(self.config.batch_size, self.config.warmup_steps)

    def update(self, *, collect_metrics: bool = False) -> dict[str, float]:
        if not self.ready:
            return {}
        metrics: dict[str, float] = {}
        for _ in range(self.config.updates_per_call):
            batch = self.buffer.sample()
            loss_value = self.loss(batch)["loss"]
            self.optimizer.zero_grad(set_to_none=True)
            loss_value.backward()
            self.optimizer.step()
            self.target_updater.step()
            self._updates += 1
            if collect_metrics:
                metrics["loss_q"] = float(loss_value.detach())
                metrics["exploration"] = float(self.exploration.eps)
        return metrics

    def state_dict(self) -> dict[str, Any]:
        return {"q": self.q_actor.state_dict(), "updates": self._updates}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.q_actor.load_state_dict(state["q"])
        self._updates = int(state.get("updates", 0))
