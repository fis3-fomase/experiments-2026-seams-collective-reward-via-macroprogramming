#!/usr/bin/env python
"""Run a whole campaign: a grid of experiments, in parallel, resumable.

    uv run python scripts/campaign.py --dry-run
    uv run python scripts/campaign.py --only radius_sweep --seeds 42 --steps 300 --jobs 10
    uv run python scripts/campaign.py --jobs 8

Groups run in declaration order (a CTDE deploy group reads the weights its training group wrote)
and in separate processes: `phyelds.engine` is a process-global that the runtime swaps per node,
so two models stepping concurrently inside one process would corrupt each other's rounds.
"""

from __future__ import annotations

import os

# Must happen before torch is imported anywhere: see swarm_rl/rl/_torch_env.py.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import multiprocessing as mp
import time
import traceback
from itertools import groupby
from pathlib import Path

from swarm_rl.campaign import RunSpec, estimate_minutes, expand, load
from swarm_rl.experiment import is_complete, run_experiment

MANIFEST_FIELDS = (
    "group",
    "case",
    "seed",
    "dir",
    "status",
    "seconds",
    "ms_per_step",
    "agents",
    "communication_radius",
    "algorithm",
    "reward_kind",
    "drifting",
    "resumed",
    "agents_near_goal",
    "agents_in_goal_region",
    "true_distance_mean",
    "field_coverage",
    "mean_degree",
    "connected_components",
    "boundary_pinned",
    "reward_mean",
    "agents_obstructed",
    "error",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", default="configs/campaign.yaml")
    parser.add_argument("--root", default=None, help="output root (default: runs/<campaign stem>)")
    parser.add_argument("--only", nargs="*", default=None, help="run only these groups")
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="override the seeds")
    parser.add_argument("--steps", type=int, default=None, help="override max_steps")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="re-run completed directories")
    return parser.parse_args()


def describe(spec: RunSpec) -> dict:
    """The manifest's metadata for one run -- the same whether it just ran or ran last week."""
    config = spec.config()
    return {
        "group": spec.group,
        "case": spec.case,
        "seed": spec.seed,
        "dir": str(spec.out_dir),
        "agents": config.simulation.agents,
        "communication_radius": config.simulation.communication_radius,
        "algorithm": config.rl.algorithm,
        "reward_kind": config.reward.kind,
        "drifting": int(bool(config.simulation.goal_drift_after)),
    }


def run_one(spec: RunSpec) -> dict:
    """One run in one process. Failures are recorded, never fatal: a grid should survive a cell."""
    row = {"group": spec.group, "case": spec.case, "seed": spec.seed, "dir": str(spec.out_dir)}
    try:
        row = describe(spec)
        config = spec.config()
        if is_complete(spec.out_dir, config.simulation.max_steps):
            # Finished after this campaign started its list -- another process, or an earlier one
            # that is still going. Re-running it would only overwrite identical output.
            return row | {"status": "ok", "resumed": 1}
        summary = run_experiment(config, spec.out_dir)
        row |= {"status": "ok"} | {k: v for k, v in summary.items() if k in MANIFEST_FIELDS}
    except Exception as error:  # noqa: BLE001 - one bad cell must not kill the campaign
        row |= {"status": "failed", "error": f"{type(error).__name__}: {error}"}
        traceback.print_exc()
    return row


def dependent(specs: list[RunSpec], root: Path) -> list[RunSpec]:
    """Runs that read another run's output -- a CTDE deploy reading the weights its training wrote.

    They are recognised by an override that points inside the campaign's own output directory,
    which is exactly what the ``{root}`` template produces.
    """
    return [
        spec
        for spec in specs
        if any(isinstance(value, str) and str(root) in value for value in spec.overrides.values())
    ]


def independent(specs: list[RunSpec], root: Path) -> list[RunSpec]:
    waiting = {id(spec) for spec in dependent(specs, root)}
    return [spec for spec in specs if id(spec) not in waiting]


def write_manifest(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    campaign = load(args.campaign)
    root = Path(args.root) if args.root else Path("runs") / Path(args.campaign).stem
    specs = expand(campaign, root, only=args.only, seeds=args.seeds, steps=args.steps)

    if args.dry_run:
        total = 0.0
        for group, items in groupby(specs, key=lambda spec: spec.group):
            items = list(items)
            minutes = sum(estimate_minutes(spec.config()) for spec in items)
            total += minutes
            print(f"{group:24s} {len(items):4d} runs  ~{minutes / 60:5.1f} core-h")
        print(
            f"\n{len(specs)} runs, ~{total / 60:.1f} core-h "
            f"(~{total / 60 / args.jobs:.1f} h at {args.jobs} jobs) -> {root}"
        )
        return

    # Resume on the run's *own* step count, so a short smoke run is not mistaken for a full one.
    pending = [
        spec
        for spec in specs
        if args.force or not is_complete(spec.out_dir, spec.config().simulation.max_steps)
    ]
    print(
        f"{len(specs)} runs, {len(specs) - len(pending)} already done, "
        f"{len(pending)} to run on {args.jobs} workers -> {root}"
    )
    root.mkdir(parents=True, exist_ok=True)

    # Runs finished by an earlier invocation still belong in the manifest: the report reads that
    # file, and a resumed campaign is not a smaller campaign.
    todo = {str(spec.out_dir) for spec in pending}
    rows: list[dict] = [
        describe(spec) | {"status": "ok", "resumed": 1}
        for spec in specs
        if str(spec.out_dir) not in todo
    ]
    write_manifest(root / "manifest.csv", rows)  # a resume with nothing to do still writes one
    started = time.perf_counter()
    # Two phases, not one pool per group. A pool per group means every group ends with idle workers
    # waiting on its slowest run, and a group with three runs left cannot use fourteen of them.
    # The only ordering that actually matters is that a run reading another run's output waits for
    # it, so those runs -- and only those -- go in a second phase.
    for phase in (independent(pending, root), dependent(pending, root)):
        if not phase:
            continue
        # Longest job first, handed out one at a time: keeps the tail of a phase short.
        phase = sorted(phase, key=lambda spec: -estimate_minutes(spec.config()))
        with mp.Pool(args.jobs) as pool:
            for row in pool.imap_unordered(run_one, phase, chunksize=1):
                rows.append(row)
                elapsed = (time.perf_counter() - started) / 60
                print(
                    f"[{len(rows):4d}/{len(specs)}] {elapsed:6.1f} min  {row['status']:6s} "
                    f"{row['group']}/{row['case']}/seed{row['seed']}"
                    f"  near={row.get('agents_near_goal', float('nan'))}",
                    flush=True,
                )
                write_manifest(root / "manifest.csv", rows)

    failed = [row for row in rows if row["status"] != "ok"]
    print(f"\ndone in {(time.perf_counter() - started) / 60:.1f} min, {len(failed)} failed")
    for row in failed:
        print(f"  {row['dir']}: {row.get('error')}")


if __name__ == "__main__":
    main()
