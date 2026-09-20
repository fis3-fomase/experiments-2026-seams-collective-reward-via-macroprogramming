"""The report's arithmetic: intervals, recovery times and the clustering statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swarm_rl.viz import qclusters
from swarm_rl.viz.report import _adaptivity, with_ci


def test_confidence_interval_is_over_seeds_and_collapses_for_one():
    frame = pd.DataFrame({"cell": ["a"] * 5 + ["b"], "value": [0.1, 0.2, 0.3, 0.4, 0.5, 0.9]})
    stats = with_ci(frame, ["cell"], "value").set_index("cell")
    assert stats.loc["a", "mean"] == pytest.approx(0.3)
    assert stats.loc["a", "lo"] < 0.3 < stats.loc["a", "hi"]
    # A single seed has no interval to report; widening it to infinity would be worse than nothing.
    assert stats.loc["b", "lo"] == stats.loc["b", "hi"] == pytest.approx(0.9)


def _drifting_run(tmp_path, errors: list[float], drift_at: int = 3):
    (tmp_path / "config.json").write_text(
        f'{{"simulation": {{"goal_drift_after": {drift_at}}}}}')
    frame = pd.DataFrame({"step": np.arange(1, len(errors) + 1), "true_distance_mean": errors})
    return frame, {"dir": str(tmp_path), "drifting": 1}


def test_recovery_time_is_measured_from_the_pre_drift_band(tmp_path):
    """The goal moves, the error spikes, the swarm catches up -- that last part is the measurement."""
    frame, record = _drifting_run(tmp_path, [10, 10, 10, 30, 25, 11, 10, 10])
    result = _adaptivity(frame, record)
    assert result["pre_drift_distance"] == pytest.approx(10.0)
    assert result["drift_cost"] == pytest.approx(20.0)
    assert result["recovery_steps"] == 3.0  # the third post-drift step is back inside 10 % of 10


def test_a_swarm_that_never_catches_up_has_no_recovery_time(tmp_path):
    frame, record = _drifting_run(tmp_path, [10, 10, 10, 30, 40, 50, 60, 70])
    assert np.isnan(_adaptivity(frame, record)["recovery_steps"])


def test_clustering_separates_two_opposite_policies():
    """Half the swarm prefers EAST, half prefers WEST: the clustering must find exactly that."""
    east = np.tile(np.array([[0.0, 0.0, 1.0, -1.0, 0.0]]), (10, 1))
    west = np.tile(np.array([[0.0, 0.0, -1.0, 1.0, 0.0]]), (10, 1))
    tables = np.concatenate([east, west])[:, None, :]  # (agents, states, actions)
    labels, score = qclusters.cluster_at(tables, n_clusters=2)
    assert len(np.unique(labels)) == 2
    assert set(labels[:10]) != set(labels[10:])
    assert score > 0.9, "two identical, opposite groups should be a near-perfect clustering"
    assert qclusters.divergence(tables) > 0.0

    identical = np.tile(east[:1], (20, 1))[:, None, :]
    assert qclusters.divergence(identical) == pytest.approx(0.0, abs=1e-9)
