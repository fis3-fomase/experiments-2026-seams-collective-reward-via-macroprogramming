"""Expand a campaign file into run specifications. Pure functions; no side effects, no torch.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from swarm_rl.config import Config


_MILLISECONDS_PER_MINUTE = 60_000
_BASE_STEP_MILLISECONDS_PER_AGENT = 0.171
_STEP_MILLISECONDS_PER_AGENT_NEIGHBOR = 0.0034
_OBSTACLE_STEP_COST_MULTIPLIER = 1.2
_WALL_TIME_CALIBRATION_MULTIPLIER = 1.8


@dataclass(frozen=True)
class RunSpec:
    """One run: where it goes, what it changes, and enough metadata for the report to group it."""

    group: str
    case: str
    seed: int
    overrides: dict[str, Any]
    out_dir: Path
    base: str
    axes: dict[str, Any] = field(default_factory=dict)
    """Just the grid coordinates, the columns the report plots against."""

    @property
    def name(self) -> str:
        return f"{self.group}/{self.case}/seed{self.seed}" if self.case else str(self.out_dir)

    def config(self) -> Config:
        return build_config(self.base, self.overrides, self.seed)


def build_config(base: str | Path, overrides: dict[str, Any], seed: int) -> Config:
    """Apply dotted-path overrides onto a base YAML and validate the result."""
    data = Config.from_yaml(base).model_dump()
    data["seed"] = seed
    for path, value in overrides.items():
        node = data
        *parents, leaf = path.split(".")
        for key in parents:
            node = node[key]
        if leaf not in node:
            raise KeyError(f"unknown config path: {path}")
        node[leaf] = value
    return Config.model_validate(data)


def expand(campaign: dict[str, Any], root: Path, only: list[str] | None = None,
           seeds: list[int] | None = None, steps: int | None = None) -> list[RunSpec]:
    """Turn the campaign document into a flat, ordered list of runs.
    """
    defaults = campaign.get("defaults", {})
    specs: list[RunSpec] = []
    for group, body in campaign["groups"].items():
        if only and group not in only:
            continue
        base = body.get("base", defaults["base"])
        group_seeds = seeds or body.get("seeds") or defaults.get("seeds", [42])
        fixed = dict(body.get("set", {}))
        cases: dict[str, dict[str, Any]] = body.get("cases") or {"": {}}
        axes = body.get("grid", {})
        combinations = [
            dict(zip(axes, values, strict=True))
            for values in itertools.product(*axes.values())
        ] or [{}]

        for case_name, case in cases.items():
            for point in combinations:
                for seed in group_seeds:
                    overrides = {**fixed, **case, **point}
                    if steps is not None:
                        overrides["simulation.max_steps"] = steps
                    slug = _slug(case_name, point)
                    out_dir = root / group / slug / f"seed{seed}"
                    specs.append(
                        RunSpec(
                            group=group,
                            case=case_name or slug,
                            seed=seed,
                            overrides=_resolve(overrides, root, seed),
                            out_dir=out_dir,
                            base=base,
                            axes=dict(point),
                        )
                    )
    return specs


def _slug(case_name: str, point: dict[str, Any]) -> str:
    parts = [case_name] if case_name else []
    parts += [f"{path.rsplit('.', 1)[-1]}={value}" for path, value in point.items()]
    return "_".join(parts) or "default"


def _resolve(overrides: dict[str, Any], root: Path, seed: int) -> dict[str, Any]:
    """Fill {root} / {campaign} / {seed} in string values -- how a deploy run finds its weights."""
    return {
        path: (
            value.format(root=root, campaign=root.name, seed=seed)
            if isinstance(value, str) and "{" in value
            else value
        )
        for path, value in overrides.items()
    }


def estimate_minutes(config: Config) -> float:
    """Rough wall-clock estimate for the dry run. Fitted to measurements, not a promise.
    """
    n = config.simulation.agents
    width, height = config.simulation.environment_size
    radius = config.simulation.communication_radius
    degree = min(n - 1, math.pi * radius**2 * n / (width * height))
    estimated_step_milliseconds = (
        _BASE_STEP_MILLISECONDS_PER_AGENT * n
        + _STEP_MILLISECONDS_PER_AGENT_NEIGHBOR * n * degree
    )
    if config.simulation.obstacles:
        estimated_step_milliseconds *= _OBSTACLE_STEP_COST_MULTIPLIER
    return (
        _WALL_TIME_CALIBRATION_MULTIPLIER
        * estimated_step_milliseconds
        * config.simulation.max_steps
        / _MILLISECONDS_PER_MINUTE
    )


def load(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)
