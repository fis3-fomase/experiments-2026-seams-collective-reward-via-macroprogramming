"""Run one experiment and write its directory. The single writer of a run's artefacts.

``scripts/run.py`` (one experiment, with progress on stdout) and ``scripts/campaign.py`` (a few
hundred of them, quiet, in a process pool) both go through here, so a run directory has the same
shape whoever produced it.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from swarm_rl.config import Config
from swarm_rl.provenance import collect as collect_provenance
from swarm_rl.simulation import SwarmModel

ARTEFACTS = ("metrics.csv", "config.json")
MILLISECONDS_PER_SECOND = 1000

logger = logging.getLogger(__name__)


def is_complete(out_dir: str | Path, steps: int | None = None) -> bool:
    """Whether this directory already holds a finished run -- what makes a campaign resumable."""
    out_dir = Path(out_dir)
    if not all((out_dir / name).exists() for name in ARTEFACTS):
        return False
    if steps is None:
        return True
    with open(out_dir / "metrics.csv", encoding="utf-8") as handle:
        return sum(1 for _ in handle) >= steps + 1  # header + one row per step


def run_experiment(
    config: Config, out_dir: str | Path, *, progress_every: int = 0
) -> dict[str, Any]:
    """Run to ``max_steps`` and write the artefacts. Returns a small summary for the caller."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = SwarmModel(config)
    total = config.simulation.max_steps
    started = time.perf_counter()
    for step in range(1, total + 1):
        model.step()
        if progress_every and (step % progress_every == 0 or step == total):
            metrics = model.last_metrics
            elapsed = time.perf_counter() - started
            logger.info(
                "step %5d/%d | true dist %7.2f | field %7.2f | at goal %4.0f "
                "| reward %+.4f | %5.1f ms/step",
                step,
                total,
                metrics["true_distance_mean"],
                metrics["field_estimate_mean"],
                metrics["agents_in_goal_region"],
                metrics.get("reward_mean", float("nan")),
                MILLISECONDS_PER_SECOND * elapsed / step,
            )
    elapsed = time.perf_counter() - started

    frame = model.datacollector.get_model_vars_dataframe()
    frame.index.name = "step"
    frame.to_csv(out_dir / "metrics.csv")
    frame.to_json(out_dir / "metrics.jsonl", orient="records", lines=True)
    (out_dir / "config.json").write_text(json.dumps(config.model_dump(), indent=2, default=str))
    (out_dir / "provenance.json").write_text(json.dumps(collect_provenance(config.seed), indent=2))
    _write_snapshots(model, config, out_dir)
    _write_q_tables(model, out_dir)
    if hasattr(model.pool, "save"):  # gnn_dqn: the weights a CTDE deploy run starts from
        model.pool.save(out_dir / "policy.pt")

    return {
        "seconds": elapsed,
        "ms_per_step": MILLISECONDS_PER_SECOND * elapsed / total,
        **{key: float(value) for key, value in model.last_metrics.items()},
    }


def _write_snapshots(model: SwarmModel, config: Config, out_dir: Path) -> None:
    if not model.snapshots:
        return
    np.savez_compressed(
        out_dir / "snapshots.npz",
        steps=np.array([s["step"] for s in model.snapshots]),
        positions=np.stack([s["positions"] for s in model.snapshots]),
        field=np.stack([s["field"] for s in model.snapshots]),
        sources=np.stack([s["sources"] for s in model.snapshots]),
        goal=np.stack([s["goal"] for s in model.snapshots]),
        environment_size=np.asarray(config.simulation.environment_size, dtype=float),
    )


def _write_q_tables(model: SwarmModel, out_dir: Path) -> None:
    """Q-tables over time, for the clustering analysis.

    Stored dense in float32 and compressed: rows nobody ever visited are exactly zero, so they cost
    almost nothing on disk and the analysis gets a plain array back.
    """
    if not model.q_snapshots:
        return
    np.savez_compressed(
        out_dir / "q_tables.npz",
        steps=np.array([s["step"] for s in model.q_snapshots]),
        tables=np.stack([s["tables"] for s in model.q_snapshots]),
        visits=np.stack([s["visits"] for s in model.q_snapshots]),
    )
