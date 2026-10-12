"""The learned-communication baseline: one shared network driven through the pool seam."""

from __future__ import annotations

import numpy as np

from swarm_rl.config import Config
from swarm_rl.rl._torch_env import torch
from swarm_rl.rl.base import ActionSample
from swarm_rl.simulation import SwarmModel


def _model(**overrides) -> SwarmModel:
    rl = {
        "algorithm": "gnn_dqn",
        "hidden": (32,),
        "warmup_steps": 2,
        "update_every": 2,
        "batch_size": 8,
        "annealing_num_steps": 50,
    }
    config = Config.from_yaml("configs/campaign_base.yaml").with_overrides(
        simulation={"agents": 24, "max_steps": 40},
        rl=rl | overrides.pop("rl", {}),
        logging={"snapshot_every": 0, "q_snapshot_every": 0},
        **overrides,
    )
    return SwarmModel(config)


def test_pool_contract():
    model = _model()
    for _ in range(12):
        model.step()
    actions = model.pool.act_all({i: np.zeros(model.obs_dim, np.float32) for i in model.ids})
    assert set(actions) == set(model.ids)
    assert all(isinstance(a, ActionSample) and a.env.shape == (2,) for a in actions.values())
    assert all(np.all(np.abs(a.env) <= 1.0) for a in actions.values())

    metrics = model.pool.update_all(model.steps, collect_metrics=True)
    assert metrics and all(np.isfinite(v) for v in metrics.values())
    assert len(model.pool.buffer) > 0, "one graph transition per step should be stored"


def test_the_whole_swarm_shares_one_set_of_parameters():
    """The point of the baseline: n agents, one network. That is what makes it scalable."""
    model = _model()
    assert sum(p.numel() for p in model.pool.net.parameters()) > 0
    # There is exactly one network and one optimiser for 24 agents, and no per-agent learner state.
    assert not hasattr(model.swarm[0].learner, "q_table")
    assert model.pool.net is not model.pool.target
    before = [p.detach().clone() for p in model.pool.net.parameters()]
    for _ in range(12):
        model.step()
    assert any(
        not torch.equal(a, b) for a, b in zip(before, model.pool.net.parameters(), strict=True)
    )


def test_positions_enter_only_as_relative_bearings():
    """The network may use *where neighbours are*, never where it is in the arena."""
    model = _model()
    model.step()
    obs = torch.rand(1, len(model.ids), model.obs_dim)
    weights = model.pool._weights(model._adjacency).unsqueeze(0)
    positions = model.pool._positions().unsqueeze(0)
    with torch.no_grad():
        here = model.pool.net(obs, weights, positions)
        translated = model.pool.net(obs, weights, positions + 17.0)
    assert torch.allclose(here, translated, atol=1e-4)


def test_frozen_deploys_without_learning():
    model = _model(rl={"frozen": True})
    before = [p.detach().clone() for p in model.pool.net.parameters()]
    for _ in range(12):
        model.step()
    assert all(torch.equal(a, b) for a, b in zip(before, model.pool.net.parameters(), strict=True))
    assert not model.pool.buffer, "a frozen pool has nothing to remember"


def test_a_training_batch_keeps_the_agent_transitions_bounded():
    from swarm_rl.rl.gnn_dqn import MAX_AGENT_TRANSITIONS_PER_BATCH, MIN_GRAPHS_PER_BATCH

    small = _model(rl={"batch_size": 8}).pool
    assert small._batch() == 8, "a small swarm uses the configured batch size"

    large = _model(rl={"batch_size": 512}).pool
    graphs = large._batch()
    assert graphs * len(large.ids) <= MAX_AGENT_TRANSITIONS_PER_BATCH
    assert graphs >= MIN_GRAPHS_PER_BATCH


def test_the_graph_buffer_is_sized_in_graphs_not_agent_transitions():
    from swarm_rl.rl.gnn_dqn import AGENT_TRANSITIONS_PER_STORED_GRAPH, MIN_REPLAY_GRAPHS

    tiny = _model(rl={"buffer_size": 1}).pool
    assert tiny.buffer.maxlen == MIN_REPLAY_GRAPHS

    buffer_size = 100 * AGENT_TRANSITIONS_PER_STORED_GRAPH
    sized = _model(rl={"buffer_size": buffer_size}).pool
    assert sized.buffer.maxlen == buffer_size // AGENT_TRANSITIONS_PER_STORED_GRAPH
