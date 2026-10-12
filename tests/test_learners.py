"""Every learner honours the same contract, and actually learns from what it is told."""

from __future__ import annotations

import numpy as np
import pytest

from swarm_rl.config import ObservationConfig, RLConfig
from swarm_rl.observations import feature_names
from swarm_rl.rl import ActionSample, RoundRobinPool, make_learner

ALGORITHMS = ["random", "tabular", "td3", "dqn"]
FEATURES = feature_names(ObservationConfig())


def _config(algorithm: str, **overrides) -> RLConfig:
    defaults = {"algorithm": algorithm, "warmup_steps": 16, "batch_size": 8, "hidden": (32,)}
    defaults.update(overrides)
    return RLConfig(**defaults)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("include_hint", [True, False])
def test_contract(algorithm: str, include_hint: bool):
    features = feature_names(ObservationConfig(include_descent_hint=include_hint))
    learner = make_learner(3, features, _config(algorithm), seed=0)
    assert learner.agent_id == 3
    assert learner.obs_dim == len(features)

    rng = np.random.default_rng(0)
    observation = rng.uniform(-1, 1, len(features)).astype(np.float32)
    action = learner.act(observation)
    assert isinstance(action, ActionSample)
    assert action.env.shape == (2,)
    assert np.all(np.abs(action.env) <= 1.0)

    if learner.learns and algorithm != "tabular":
        assert learner.update() == {}, "should not update before the warmup threshold"

    for _ in range(40):
        learner.observe_transition(observation, action, 0.1, observation, False)
        learner.exploration_step()

    metrics = learner.update(collect_metrics=True)
    if learner.learns:
        assert metrics, f"{algorithm} reported no metrics after warmup"
        assert all(np.isfinite(value) for value in metrics.values())
    else:
        assert metrics == {}


@pytest.mark.parametrize("algorithm", ["td3", "dqn", "tabular"])
def test_learners_improve_on_a_separable_task(algorithm: str):
    """A learner that cannot beat a trivially separable reward has a silent shape bug.

    Two observations, opposite best moves: 'go east' or 'go west'. Anything that trains correctly
    separates these within a few hundred online steps.
    """
    features = feature_names(ObservationConfig())
    config = _config(
        algorithm,
        warmup_steps=32,
        batch_size=32,
        annealing_num_steps=200,
        lr=5e-3,
        lr_actor=3e-3,
        lr_critic=3e-3,
        tabular_lr=0.3,
        gamma=0.0,
    )
    learner = make_learner(0, features, config, seed=0)

    east = np.zeros(len(features), dtype=np.float32)
    east[features.index("descent_dx")] = 1.0
    west = np.zeros(len(features), dtype=np.float32)
    west[features.index("descent_dx")] = -1.0

    rng = np.random.default_rng(0)
    for step in range(1500):
        observation = east if rng.random() < 0.5 else west
        action = learner.act(observation)
        target = 1.0 if observation is east else -1.0
        reward = float(-abs(action.env[0] - target))
        learner.observe_transition(observation, action, reward, observation, False)
        learner.exploration_step()
        if step % 2 == 0:
            learner.update()

    east_action = learner.act(east, deterministic=True).env[0]
    west_action = learner.act(west, deterministic=True).env[0]
    assert east_action > west_action, (
        f"{algorithm} did not separate the two states (east={east_action}, west={west_action})"
    )


def test_learners_are_independent():
    """No shared parameters, no shared buffers: that is the whole point of the setup."""
    config = _config("td3")
    learners = [make_learner(i, FEATURES, config, seed=0) for i in range(3)]

    parameter_ids = [{id(p) for p in learner.loss.parameters()} for learner in learners]
    assert parameter_ids[0].isdisjoint(parameter_ids[1])
    assert parameter_ids[0].isdisjoint(parameter_ids[2])
    assert len({id(learner.buffer) for learner in learners}) == 3

    # Training one learner must leave the others untouched.
    observation = np.ones(len(FEATURES), dtype=np.float32)
    snapshot = [p.detach().clone() for p in learners[1].loss.parameters()]
    action = learners[0].act(observation)
    for _ in range(40):
        learners[0].observe_transition(observation, action, 1.0, observation, False)
    learners[0].update()
    for before, after in zip(snapshot, learners[1].loss.parameters(), strict=True):
        assert np.array_equal(before.numpy(), after.detach().numpy())


def test_round_robin_pool_gives_every_learner_the_same_number_of_updates():
    config = _config("random")
    learners = {i: make_learner(i, FEATURES, config, seed=0) for i in range(8)}
    pool = RoundRobinPool(learners, update_every=4)
    counts = {agent_id: 0 for agent_id in learners}
    for step in range(40):
        for agent_id in pool.scheduled_at(step):
            counts[agent_id] += 1
    assert set(counts.values()) == {10}


def _tabular_model(**rl_overrides):
    from swarm_rl.config import Config
    from swarm_rl.simulation import SwarmModel

    config = Config.from_yaml("configs/campaign_base.yaml").with_overrides(
        simulation={"agents": 8, "max_steps": 20},
        rl={"algorithm": "tabular"} | rl_overrides,
        logging={"snapshot_every": 0, "q_snapshot_every": 0},
    )
    return SwarmModel(config)


def test_parameter_sharing_makes_one_table_for_the_whole_swarm():
    """CTDE by parameter sharing: everybody's experience lands in the same table."""
    model = _tabular_model(parameter_sharing=True)
    tables = [agent.learner.q_table for agent in model.swarm]
    assert all(table is tables[0] for table in tables), "sharing must be by reference, not by copy"

    learner = model.swarm[0].learner
    observation = np.zeros(model.obs_dim, dtype=np.float32)
    learner.observe_transition(observation, learner.act(observation), 1.0, observation, False)
    assert model.swarm[-1].learner.q_table.any(), "an update by one agent is seen by all of them"

    independent = _tabular_model()
    assert independent.swarm[0].learner.q_table is not independent.swarm[1].learner.q_table


def test_frozen_learners_act_but_never_learn():
    """The deploy half of CTDE: the table that comes out is the table that went in."""
    model = _tabular_model(frozen=True)
    learner = model.swarm[0].learner
    learner.q_table[:] = 0.5
    for _ in range(10):
        model.step()
    assert np.array_equal(learner.q_table, np.full_like(learner.q_table, 0.5))
    assert learner.visits.sum() == 0

    learning = _tabular_model()
    for _ in range(10):
        learning.step()
    assert learning.swarm[0].learner.visits.sum() > 0


def test_epsilon_decays_linearly_to_its_floor_and_stays_there():
    from swarm_rl.rl.base import linear_epsilon_step

    config = RLConfig(eps_init=1.0, eps_end=0.2, annealing_num_steps=4)
    eps = config.eps_init
    trajectory = []
    for _ in range(6):
        eps = linear_epsilon_step(eps, config)
        trajectory.append(eps)

    np.testing.assert_allclose(trajectory, [0.8, 0.6, 0.4, 0.2, 0.2, 0.2])
