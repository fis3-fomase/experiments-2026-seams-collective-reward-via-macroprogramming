"""Same seed, same numbers: every result in the paper must be regenerable bit for bit.

The golden files pin the metrics of short runs as they were when the campaign was produced, so a
refactor that silently changes the dynamics (an RNG draw moved, a constant mistyped) fails here.
After an *intentional* change of behaviour, regenerate them with

    SWARM_RL_UPDATE_GOLDEN=1 uv run pytest tests/test_reproducibility.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from swarm_rl.config import Config
from swarm_rl.simulation import SwarmModel

GOLDEN_DIR = Path(__file__).parent / "golden"
UPDATE_GOLDEN = os.environ.get("SWARM_RL_UPDATE_GOLDEN") == "1"
STEPS = 12
ALGORITHMS = ("random", "tabular", "td3", "dqn", "gnn_dqn")


def small_config(algorithm: str) -> Config:
    """A tiny world exercising obstacles and a drifting goal, so every code path is pinned."""
    return Config().with_overrides(
        seed=7,
        simulation={
            "agents": 12,
            "environment_size": (40.0, 40.0),
            "communication_radius": 15.0,
            "goal": (30.0, 30.0),
            "max_steps": STEPS,
            "goal_drift_after": STEPS // 2,
            "obstacles": ((18.0, 0.0, 20.0, 14.0),),
        },
        rl={
            "algorithm": algorithm,
            "warmup_steps": 4,
            "batch_size": 4,
            "hidden": (16,),
            "update_every": 2,
        },
        logging={"log_every": 1, "q_snapshot_every": 0, "snapshot_every": 0},
    )


def run_metrics(algorithm: str) -> pd.DataFrame:
    model = SwarmModel(small_config(algorithm))
    model.run(STEPS)
    return model.datacollector.get_model_vars_dataframe()


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_same_seed_gives_identical_metrics(algorithm: str):
    pd.testing.assert_frame_equal(run_metrics(algorithm), run_metrics(algorithm))


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_metrics_match_the_golden_run(algorithm: str):
    frame = run_metrics(algorithm)
    path = GOLDEN_DIR / f"{algorithm}.json"
    if UPDATE_GOLDEN:
        GOLDEN_DIR.mkdir(exist_ok=True)
        path.write_text(json.dumps(frame.to_dict(orient="list"), indent=1) + "\n")
    expected = pd.DataFrame(json.loads(path.read_text()))

    assert list(frame.columns) == list(expected.columns)
    for column in expected.columns:
        np.testing.assert_array_equal(
            frame[column].to_numpy(dtype=np.float64),
            expected[column].to_numpy(dtype=np.float64),
            err_msg=f"{algorithm}: metric {column!r} drifted from the golden run",
        )
