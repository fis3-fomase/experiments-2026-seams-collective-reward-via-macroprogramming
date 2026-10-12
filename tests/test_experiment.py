"""A run directory must carry everything needed to trace and regenerate its numbers."""

from __future__ import annotations

import json
from pathlib import Path

from swarm_rl.config import Config
from swarm_rl.experiment import is_complete, run_experiment

STEPS = 3


def tiny_config() -> Config:
    return Config().with_overrides(
        seed=3,
        simulation={"agents": 4, "max_steps": STEPS},
        rl={"algorithm": "random"},
        logging={"snapshot_every": 0},
    )


def test_a_run_writes_its_resolved_config_and_is_complete(tmp_path: Path):
    config = tiny_config()
    run_experiment(config, tmp_path)

    assert is_complete(tmp_path, STEPS)
    assert Config.model_validate(json.loads((tmp_path / "config.json").read_text())) == config


def test_a_run_records_the_code_and_library_versions_behind_it(tmp_path: Path):
    run_experiment(tiny_config(), tmp_path)

    provenance = json.loads((tmp_path / "provenance.json").read_text())
    assert provenance["seed"] == 3
    assert set(provenance["git"]) == {"commit", "dirty"}
    assert provenance["python"]
    for package in ("phyelds", "mesa", "numpy", "torch", "torchrl"):
        assert provenance["packages"][package], package
