"""The campaign expansion is a pure function, so it is worth pinning down exactly."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from swarm_rl.campaign import build_config, estimate_minutes, expand

CAMPAIGN = yaml.safe_load("""
defaults:
  base: configs/campaign_base.yaml
  seeds: [1, 2]
groups:
  sweep:
    grid:
      simulation.communication_radius: [10, 20]
      simulation.agents: [150]
  ablate:
    seeds: [7]
    set: {simulation.agents: 50}
    cases:
      reference: {}
      local: {reward.kind: local_goal}
  deploy:
    seeds: [7]
    cases:
      frozen: {rl.frozen: true, rl.init_q: "{root}/ablate/reference/seed{seed}/q_tables.npz"}
""")


def test_grid_is_a_product_over_axes_and_seeds():
    specs = expand(CAMPAIGN, Path("runs/x"), only=["sweep"])
    assert len(specs) == 2 * 1 * 2  # radii x sizes x seeds
    assert {spec.seed for spec in specs} == {1, 2}
    assert {spec.overrides["simulation.communication_radius"] for spec in specs} == {10, 20}
    # The directory has to encode the whole coordinate, or two cells overwrite each other.
    assert len({spec.out_dir for spec in specs}) == len(specs)
    assert specs[0].out_dir == Path("runs/x/sweep/communication_radius=10_agents=150/seed1")


def test_cases_inherit_the_group_set_and_override_it():
    specs = {spec.case: spec for spec in expand(CAMPAIGN, Path("runs/x"), only=["ablate"])}
    assert set(specs) == {"reference", "local"}
    assert specs["local"].overrides["simulation.agents"] == 50
    assert specs["local"].config().reward.kind == "local_goal"
    assert specs["reference"].config().reward.kind == "delta"


def test_templates_point_a_deploy_run_at_its_training_run():
    spec = expand(CAMPAIGN, Path("runs/x"), only=["deploy"])[0]
    assert spec.overrides["rl.init_q"] == "runs/x/ablate/reference/seed7/q_tables.npz"
    assert spec.config().rl.frozen is True


def test_overrides_must_name_real_config_fields():
    """A typo in a dotted path is an experiment that silently did not test what it claimed."""
    with pytest.raises(KeyError):
        build_config("configs/campaign_base.yaml", {"simulation.raduis": 10}, seed=0)


def test_seed_and_step_overrides_win_over_the_file():
    specs = expand(CAMPAIGN, Path("runs/x"), only=["sweep"], seeds=[99], steps=7)
    assert {spec.seed for spec in specs} == {99}
    config = specs[0].config()
    assert config.seed == 99 and config.simulation.max_steps == 7


def test_cost_estimate_grows_with_size_and_radius():
    cheap = build_config(
        "configs/campaign_base.yaml",
        {"simulation.agents": 150, "simulation.communication_radius": 5},
        seed=0,
    )
    dear = build_config(
        "configs/campaign_base.yaml",
        {"simulation.agents": 600, "simulation.communication_radius": 30},
        seed=0,
    )
    assert 0 < estimate_minutes(cheap) < estimate_minutes(dear)
