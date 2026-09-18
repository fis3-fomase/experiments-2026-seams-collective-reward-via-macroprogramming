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
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from swarm_rl.config import Config
from swarm_rl.simulation import SwarmModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config to load")
    parser.add_argument("--steps", type=int, default=None, help="override max_steps")
    parser.add_argument("--agents", type=int, default=None, help="override the swarm size")
    parser.add_argument("--seed", type=int, default=None, help="override the seed")
    parser.add_argument(
        "--algorithm",
        default=None,
        choices=["td3", "dqn", "tabular", "random"],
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
    config = build_config(args)

    stamp = datetime.now(tz=UTC).strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}-{config.rl.algorithm}-seed{config.seed}"
    out_dir = Path(args.out) if args.out else Path(config.logging.out_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    model = SwarmModel(config)
    total = config.simulation.max_steps
    if not args.quiet:
        print(
            f"{config.simulation.agents} agents | {config.rl.algorithm} | {total} steps "
            f"| obs dim {model.obs_dim} -> {out_dir}"
        )

    started = time.perf_counter()
    for step in range(1, total + 1):
        model.step()
        if not args.quiet and (step % config.logging.log_every == 0 or step == total):
            metrics = model.last_metrics
            elapsed = time.perf_counter() - started
            print(
                f"step {step:>5}/{total} "
                f"| true dist {metrics['true_distance_mean']:7.2f} "
                f"| field {metrics['field_estimate_mean']:7.2f} "
                f"| at goal {metrics['agents_in_goal_region']:4.0f} "
                f"| reward {metrics.get('reward_mean', float('nan')):+.4f} "
                f"| {1000 * elapsed / step:5.1f} ms/step",
                flush=True,
            )
    elapsed = time.perf_counter() - started

    frame = model.datacollector.get_model_vars_dataframe()
    frame.index.name = "step"
    frame.to_csv(out_dir / "metrics.csv")
    frame.to_json(out_dir / "metrics.jsonl", orient="records", lines=True)
    (out_dir / "config.json").write_text(json.dumps(config.model_dump(), indent=2, default=str))
    if model.snapshots:
        np.savez_compressed(
            out_dir / "snapshots.npz",
            steps=np.array([s["step"] for s in model.snapshots]),
            positions=np.stack([s["positions"] for s in model.snapshots]),
            field=np.stack([s["field"] for s in model.snapshots]),
            sources=np.stack([s["sources"] for s in model.snapshots]),
            goal=np.stack([s["goal"] for s in model.snapshots]),
            environment_size=np.asarray(config.simulation.environment_size, dtype=float),
        )

    if not args.quiet:
        print(f"done in {elapsed:.1f}s ({1000 * elapsed / total:.1f} ms/step) -> {out_dir}")


if __name__ == "__main__":
    main()
