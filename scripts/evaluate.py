#!/usr/bin/env python
"""Plot and summarise finished runs.

    uv run python scripts/evaluate.py runs/td3-main
    uv run python scripts/evaluate.py runs/td3-main runs/random-main --compare runs/compare.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from swarm_rl.viz.plots import compare_runs, plot_run, summarise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="run directories produced by scripts/run.py")
    parser.add_argument("--compare", default=None, help="write an overlay figure to this path")
    args = parser.parse_args()

    for run in args.runs:
        run_dir = Path(run)
        figure = plot_run(run_dir)
        summary = summarise(run_dir)
        print(f"\n{run_dir.name}  ->  {figure}")
        for key, value in summary.items():
            print(f"  {key:<26} {value:>10.3f}")

    if args.compare and len(args.runs) > 1:
        path = compare_runs({Path(r).name: r for r in args.runs}, args.compare)
        print(f"\ncomparison -> {path}")


if __name__ == "__main__":
    main()
