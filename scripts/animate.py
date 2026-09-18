#!/usr/bin/env python
"""Render a run's snapshots as a GIF.

    uv run python scripts/animate.py runs/td3-main
"""

from __future__ import annotations

import argparse

from swarm_rl.viz.animate import animate_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="a run directory containing snapshots.npz")
    parser.add_argument("--out", default=None, help="output GIF path")
    parser.add_argument("--fps", type=int, default=12)
    args = parser.parse_args()
    print(animate_run(args.run, args.out, fps=args.fps))


if __name__ == "__main__":
    main()
