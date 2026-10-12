"""Configuration is the full description of a run, so a bad value must fail loudly, up front."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from swarm_rl import campaign
from swarm_rl.config import Config, LoggingConfig, RLConfig, SimulationConfig

CONFIGS = sorted(Path("configs").glob("*.yaml"))
CAMPAIGNS = ("configs/campaign.yaml",)


@pytest.mark.parametrize("path", [p for p in CONFIGS if str(p) not in CAMPAIGNS], ids=str)
def test_every_shipped_config_is_valid(path: Path):
    Config.from_yaml(path)


@pytest.mark.parametrize("path", CAMPAIGNS)
def test_every_campaign_run_is_valid(path: str):
    specs = campaign.expand(campaign.load(path), Path("runs/validation"))
    assert specs
    for spec in specs:
        spec.config()


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        (SimulationConfig, "agents", 0),
        (SimulationConfig, "max_steps", 0),
        (SimulationConfig, "communication_radius", 0.0),
        (SimulationConfig, "dt", 0.0),
        (SimulationConfig, "max_speed", -1.0),
        (RLConfig, "gamma", 1.5),
        (RLConfig, "tau", 0.0),
        (RLConfig, "batch_size", 0),
        (RLConfig, "buffer_size", 0),
        (RLConfig, "update_every", 0),
        (RLConfig, "policy_delay", 0),
        (RLConfig, "annealing_num_steps", 0),
        (RLConfig, "tabular_bins", 1),
        (LoggingConfig, "log_every", 0),
        (LoggingConfig, "snapshot_every", -1),
    ],
)
def test_out_of_range_values_are_rejected(section: type, field: str, value: object):
    with pytest.raises(ValidationError):
        section(**{field: value})
