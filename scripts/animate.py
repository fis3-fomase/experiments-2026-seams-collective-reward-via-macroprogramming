#!/usr/bin/env python
"""Render a run's snapshots as a GIF or an MP4.

    uv run python scripts/animate.py runs/td3-main
    uv run python scripts/animate.py runs/td3-main --out clip.mp4
    uv run python scripts/animate.py --readme                # the four clips the README embeds

The format follows the output suffix. A GIF is what renders inline in a GitHub README; the MP4 is
a third of the size and is the one worth putting in a talk, but in a repo it only becomes a link.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from swarm_rl.viz.animate import animate_run

README_CLIPS = {
    "swarm-arrives": (
        "radius_sweep/communication_radius=15_agents=150",
        "150 agents, radius 15: the field percolates and the swarm arrives",
    ),
    "swarm-stranded": (
        "radius_sweep/communication_radius=5_agents=150",
        "the same swarm at radius 5: the field never arrives, so neither does it",
    ),
    "moving-goal": (
        "moving_goal/communication_radius=15_agents=300",
        "300 agents tracking a goal that starts drifting at step 1000",
    ),
    "obstacles": (
        "obstacles/communication_radius=20_agents=300",
        "300 agents in the S-corridor, where the estimate becomes a geodesic",
    ),
}
"""The four clips the README embeds: it works, it fails, it follows, it goes around."""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", help="a run directory containing snapshots.npz")
    parser.add_argument("--out", default=None, help="output path; .gif or .mp4")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument(
        "--readme",
        action="store_true",
        help="render the README clips from runs/campaign into docs/media/",
    )
    parser.add_argument("--campaign", default="runs/campaign")
    parser.add_argument("--media", default="docs/media")
    args = parser.parse_args()

    if args.readme:
        root, media = Path(args.campaign), Path(args.media)
        for name, (run, _) in README_CLIPS.items():
            run_dir = root / run / "seed42"
            if not (run_dir / "snapshots.npz").exists():
                print(f"skipped {name}: no snapshots in {run_dir}")
                continue
            for suffix in (".gif", ".mp4"):
                out = animate_run(run_dir, media / f"{name}{suffix}", fps=args.fps)
                print(f"{out}  ({out.stat().st_size // 1024} KB)")
        return

    if not args.run:
        parser.error("give a run directory, or --readme")
    print(animate_run(args.run, args.out, fps=args.fps))


if __name__ == "__main__":
    main()
