#!/usr/bin/env python
"""Run one experiment: a swarm learning online from a distributed Phyelds field.

uv run python scripts/run.py --config configs/default.yaml
uv run python scripts/run.py --config configs/random_baseline.yaml --steps 500
"""

from __future__ import annotations

import os

# Must happen before torch is imported anywhere: see swarm_rl/rl/_torch_env.py.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import logging
from datetime import UTC, datetime
from pathlib import Path

from swarm_rl.config import Config
from swarm_rl.experiment import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config to load")
    parser.add_argument("--steps", type=int, default=None, help="override max_steps")
    parser.add_argument("--agents", type=int, default=None, help="override the swarm size")
    parser.add_argument("--seed", type=int, default=None, help="override the seed")
    parser.add_argument(
        "--algorithm",
        default=None,
        choices=["td3", "dqn", "tabular", "random", "gnn_dqn"],
        help="override rl.algorithm",
    )
    parser.add_argument("--out", default=None, help="output directory (default: <out_dir>/<name>)")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    config = Config.from_yaml(args.config)
    simulation: dict = {}
    if args.steps is not None:
        simulation["max_steps"] = args.steps
    if args.agents is not None:
        simulation["agents"] = args.agents
    overrides: dict = {}
    if simulation:
        overrides["simulation"] = simulation
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.algorithm is not None:
        overrides["rl"] = {"algorithm": args.algorithm}
    return config.with_overrides(**overrides) if overrides else config


def main() -> None:
    args = parse_args()
    logging.basicConfig(format="%(message)s")
    logging.getLogger("swarm_rl").setLevel(logging.INFO)
    config = build_config(args)

    stamp = datetime.now(tz=UTC).strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}-{config.rl.algorithm}-seed{config.seed}"
    out_dir = Path(args.out) if args.out else Path(config.logging.out_dir) / name

    if not args.quiet:
        from swarm_rl.observations import feature_names

        print(
            f"{config.simulation.agents} agents | {config.rl.algorithm} "
            f"| {config.simulation.max_steps} steps "
            f"| obs dim {len(feature_names(config.observation))} -> {out_dir}"
        )
    summary = run_experiment(
        config, out_dir, progress_every=0 if args.quiet else config.logging.log_every
    )
    if not args.quiet:
        print(
            f"done in {summary['seconds']:.1f}s ({summary['ms_per_step']:.1f} ms/step) -> {out_dir}"
        )


if __name__ == "__main__":
    main()
