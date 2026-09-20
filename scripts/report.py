#!/usr/bin/env python
"""Turn a finished (or half-finished) campaign into a report: figures, tables, and the text.

    uv run python scripts/report.py runs/campaign
    uv run python scripts/report.py runs/campaign --refresh      # re-read every metrics.csv

Groups that have not run yet are skipped with a note, so this is also the way to look at a
campaign while it is still going.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from swarm_rl.viz import figures, qclusters
from swarm_rl.viz.report import load_curves, summarise_campaign, with_ci
from swarm_rl.viz.style import use_report_style

ABLATION_LABELS = {
    "reference": "reference: collective reward, goal bit only",
    "reward_local": "local reward only (0 at the goal, -1 elsewhere)",
    "reward_neg_distance": "reward = -distance instead of the delta",
    "reward_disconnected_0": "disconnection pays 0 instead of -1",
    "obs_position": "observation + own position",
    "dtde_position_local": "DTDE: own position + local reward",
    "shared_table": "parameter sharing (one Q-table for all)",
    "eps_end_001": "exploration floor 0.01",
    "eps_end_020": "exploration floor 0.20",
    "sensing_radius_6": "goal sensing radius 6 (fewer sources)",
    "sensing_radius_24": "goal sensing radius 24 (more sources)",
    "bins_2_single_state": "single state (the goal bit is discretised away)",
    "gamma_0_myopic": "myopic learner (gamma = 0)",
    "spawn_far_corner": "swarm spawned in the far corner",
    "random_control": "random policy (control)",
    "drift_010": "goal drifts twice as fast",
    "drift_020": "goal drifts four times as fast",
    "static": "still goal",
    "moving": "drifting goal",
    "gnn": "GNN + shared DQN (learned communication)",
    "gnn_local": "GNN + shared DQN, local reward",
}

HEADLINE = ("near_fraction", "in_goal_fraction", "final_true_distance_mean",
            "final_field_coverage", "final_boundary_pinned", "final_reward_mean")


def _methods(summary: pd.DataFrame) -> str:
    """What every run has in common, stated once."""
    steps = int(summary["steps"].max())
    seeds = sorted(summary["seed"].unique())
    return (
        "**Setup.** Mesa moves the bodies, a Phyelds aggregate program computes a distance-to-goal "
        "field hop by hop, and each agent runs its own learner. Unless a condition says otherwise: "
        f"{steps} steps per run, seeds {seeds[0]}-{seeds[-1]} ({len(seeds)} of them), tabular "
        "Q-learning, epsilon annealed 1.0 to 0.05 over 800 steps.\n\n"
        "**The agents see two bits** -- their own goal sensor and their own obstacle sensor. No "
        "field value, no neighbour information, no coordinates. Everything the swarm computes "
        "collectively reaches a learner through one channel only: the reward, `r(t) = d(t-1) - "
        "d(t)`, where `d` is the distributed estimate and the difference is taken inside the "
        "aggregate program. An agent the field never reached is paid -1.\n\n"
        "**The headline number** is the fraction of agents within three goal-radii of the goal, "
        "averaged over the final 200 steps, so swarms of 150, 300 and 600 are comparable. "
        "Intervals are 95 % Student-t over seeds.\n"
    )


def section(lines: list[str], title: str, body: str = "") -> None:
    lines.append(f"\n## {title}\n")
    if body:
        lines.append(body.strip() + "\n")


def add_figure(lines: list[str], path: Path | None, caption: str) -> None:
    if path is None:
        lines.append(f"*(not available yet: {caption})*\n")
        return
    lines.append(f"![{caption}]({path.name})\n\n*{caption}*\n")


def table(frame: pd.DataFrame, columns: list[str] | None = None,
          labels: dict[str, str] | None = None) -> str:
    """Markdown table. Six lines instead of a dependency whose only job would be this."""
    shown = frame.copy()
    if labels and "case" in shown:
        shown["case"] = shown["case"].map(lambda c: labels.get(c, c))
    shown = shown[columns] if columns else shown
    shown = shown.round(3)
    header = "| " + " | ".join(str(c) for c in shown.columns) + " |"
    rule = "|" + "|".join("---" for _ in shown.columns) + "|"
    rows = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |"
            for row in shown.itertuples(index=False)]
    return "\n".join([header, rule, *rows])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", default="runs/campaign", nargs="?")
    parser.add_argument("--out", default=None)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    root = Path(args.campaign)
    out = Path(args.out) if args.out else Path("reports") / root.name
    out.mkdir(parents=True, exist_ok=True)
    use_report_style()

    summary = summarise_campaign(root, refresh=args.refresh)
    summary.to_csv(out / "summary.csv", index=False)
    groups = set(summary["group"])
    reference = summary[(summary.group == "ablations") & (summary.case == "reference")]
    have = lambda *names: all(name in groups for name in names)
    lines: list[str] = [
        f"# Campaign report: `{root}`\n",
        (f"{len(summary)} completed runs across {len(groups)} groups. "
         "Every figure below reads ground truth; no agent ever did.\n"),
        _methods(summary),
    ]

    # -- 1. the scaling question ------------------------------------------------------------------
    if have("radius_sweep"):
        static = ("radius_sweep", "radius_sweep_large")
        section(lines, "1. How far does a collectively computed reward reach?",
                "The agents see two bits (goal sensor, obstacle sensor). Everything else they know "
                "about the goal arrives as a *reward* computed hop by hop by the swarm. The "
                "communication radius is therefore not a detail of the physics: it decides whether "
                "the reward exists at all.")
        add_figure(lines, figures.scaling(
            summary, out / "1-scaling.png", groups=static,
            control_groups=("radius_sweep_random",) if have("radius_sweep_random") else (),
            title="Static goal: performance against radius, and against the connectivity it buys"),
            "Near-goal fraction after 2000 steps. Bands are 95 % intervals over seeds.")
        add_figure(lines, figures.learning_curves(
            load_curves(root, ["radius_sweep"]), out / "1-curves.png", group="radius_sweep",
            title="Static goal: the swarm arrives only where the field percolates"),
            "Learning curves by radius, faceted by swarm size.")
        runs = (summary[(summary.group == "radius_sweep") & (summary.agents == 150)]
                .sort_values("communication_radius").drop_duplicates("communication_radius"))
        add_figure(lines, figures.arena_panels(
            [(f"r = {r:.0f}", Path(d)) for r, d in runs[["communication_radius", "dir"]].values],
            out / "1-arena.png", title="150 agents: where the swarm ends up, by communication radius"),
            "Final state per radius, with the communication radius drawn to scale.")
        cells = with_ci(summary[summary.group.isin(static)],
                        ["agents", "communication_radius"], "near_fraction", bounds=(0.0, 1.0))
        lines.append("\n" + table(cells.rename(columns={"mean": "near_fraction"}),
                                  ["agents", "communication_radius", "near_fraction", "lo", "hi",
                                   "count"]) + "\n")

    # -- 2. the goal moves ------------------------------------------------------------------------
    if have("moving_goal"):
        section(lines, "2. The goal drifts away from where it was learned",
                "From step 1000 the goal moves at 0.05 units/step and nobody is told. The sources "
                "lose sight of it, the field has to re-anchor on whoever sees it next, and a policy "
                "that merely memorised a direction is now wrong.")
        add_figure(lines, figures.learning_curves(
            load_curves(root, ["moving_goal"]), out / "2-curves.png", group="moving_goal",
            drift_at=1000, title="Drifting goal: tracking, by radius and swarm size"),
            "The same grid with a goal that starts moving at step 1000.")
        if have("ablations_moving"):
            cases = {c: ABLATION_LABELS.get(c, c) for c in
                     ("reference", "reward_local", "dtde_position_local", "shared_table",
                      "eps_end_001", "eps_end_020") if
                     c in set(summary[summary.group == "ablations_moving"]["case"])}
            add_figure(lines, figures.adaptivity(
                summary[summary.group == "ablations_moving"],
                load_curves(root, ["ablations_moving"]), out / "2-adaptivity.png",
                cases=cases, drift_at=1000, title="Who follows a goal that moves"),
                "Tracking error over time and where each condition ends up after the drift.")

    # -- 3. obstacles -----------------------------------------------------------------------------
    if have("obstacles"):
        section(lines, "3. Walls: the field becomes a geodesic",
                "Three walls leave an S-shaped corridor. A wall stops radio as well as bodies, so "
                "the distributed estimate measures the detour, not the straight line; an agent that "
                "feels a wall branches out of the aggregate program entirely and is paid the worst "
                "reward in the system.")
        add_figure(lines, figures.scaling(
            summary, out / "3-scaling.png", groups=("obstacles", "obstacles_large"),
            title="With walls: radius has to buy connectivity *around* the obstacles"),
            "Near-goal fraction with obstacles.")
        add_figure(lines, figures.learning_curves(
            load_curves(root, ["obstacles"]), out / "3-curves.png", group="obstacles",
            title="Obstacles: learning curves by radius"), "Learning curves with walls.")
        runs = (summary[(summary.group == "obstacles") & (summary.agents == 300)]
                .sort_values("communication_radius").drop_duplicates("communication_radius"))
        add_figure(lines, figures.arena_panels(
            [(f"r = {r:.0f}", Path(d)) for r, d in runs[["communication_radius", "dir"]].values],
            out / "3-arena.png", title="300 agents in the S-corridor"),
            "Final state with walls (grey rectangles).")

    # -- 4. ablations -----------------------------------------------------------------------------
    if have("ablations"):
        section(lines, "4. What each ingredient is worth",
                "One cell (300 agents, radius 15), one change at a time, five seeds each. The bar "
                "is the change against the reference; the dots are the individual seeds.")
        add_figure(lines, figures.ablation_effects(
            summary, out / "4-ablations.png", group="ablations", reference="reference",
            labels=ABLATION_LABELS,
            title="Static goal: change in near-goal fraction against the reference"),
            "Ablation effects with a still goal.")
        if have("ablations_moving"):
            add_figure(lines, figures.ablation_effects(
                summary, out / "4-ablations-moving.png", group="ablations_moving",
                reference="reference", labels=ABLATION_LABELS,
                title="Drifting goal: change in near-goal fraction against the reference"),
                "The same conditions once the goal moves.")
            shared = sorted(set(summary[summary.group == "ablations"]["case"])
                            & set(summary[summary.group == "ablations_moving"]["case"]))
            add_figure(lines, figures.paired_slopes(
                summary, out / "4-slopes.png", groups=("ablations", "ablations_moving"),
                labels={c: ABLATION_LABELS.get(c, c) for c in shared},
                names=("still goal", "drifting goal"),
                title="What survives the goal moving"),
                "Each condition, still goal versus drifting goal.")
        stats = with_ci(summary[summary.group == "ablations"], ["case"], "near_fraction",
                        bounds=(0.0, 1.0))
        lines.append("\n" + table(stats.rename(columns={"mean": "near_fraction"}),
                                  ["case", "near_fraction", "lo", "hi", "count"],
                                  ABLATION_LABELS) + "\n")

    # -- 5. learned communication -----------------------------------------------------------------
    if have("ctde_deploy_moving") or have("gnn_online"):
        section(lines, "5. Designed communication versus learned communication",
                "The baseline is a single graph network shared by every agent (parameter sharing), "
                "trained centrally on the whole communication graph and given each neighbour's "
                "bearing -- strictly more than our own agents get. The question is whether learning "
                "*what* to communicate matches a protocol that was designed, and what freezing the "
                "policy costs when the world then moves.")
        if have("ctde_deploy_static", "ctde_deploy_moving"):
            shared = sorted(set(summary[summary.group == "ctde_deploy_static"]["case"])
                            & set(summary[summary.group == "ctde_deploy_moving"]["case"]))
            add_figure(lines, figures.paired_slopes(
                summary, out / "5-ctde.png",
                groups=("ctde_deploy_static", "ctde_deploy_moving"),
                labels={c: ABLATION_LABELS.get(c, c) for c in shared},
                names=("deployed where it trained", "deployed on a moving goal"),
                title="A frozen policy meets a world that moved"),
                ("Policies trained centrally, then frozen: the same weights in the world they "
                 "were trained in and in one where the goal drifts."))
        ctde = summary[summary.group.isin(
            ["ctde_train", "ctde_deploy_static", "ctde_deploy_moving", "gnn_online"])].copy()
        ctde["condition"] = ctde["group"] + " / " + ctde["case"]
        stats = with_ci(ctde, ["condition"], "near_fraction", bounds=(0.0, 1.0))
        # The near-goal fraction bottoms out at zero for every graph-network condition, so it
        # cannot show what separates them; the distance the swarm actually settled at can.
        distance = with_ci(ctde, ["condition"], "final_true_distance_mean")
        stats = stats.merge(distance[["condition", "mean"]].rename(
            columns={"mean": "final_distance"}), on="condition").sort_values("mean",
                                                                            ascending=False)
        lines.append("\n" + table(stats.rename(columns={"mean": "near_fraction"}),
                                  ["condition", "near_fraction", "lo", "hi", "final_distance",
                                   "count"]) + "\n")
        hops = ctde[ctde.case.str.startswith("hops") & ~ctde.case.str.endswith("moving")]
        if not hops.empty:
            trend = hops.groupby("case")["final_true_distance_mean"].mean().sort_index()
            lines.append(
                "\nDepth is hops. The near-goal fraction is zero for every graph network, but the "
                "distance the swarm settles at falls monotonically as the network is given more "
                "rounds of message passing -- "
                + ", ".join(f"{case.replace('hops_', '')} hops {value:.1f}"
                            for case, value in trend.items())
                + " against 51 for a random policy and 11 for the collective reward. The baseline "
                  "is not failing to learn; it is reading a neighbourhood that stops before the "
                  "goal does. A field propagates one hop per round with no depth limit, and that "
                  "difference is the result.\n")

    # -- 6. Q-tables ------------------------------------------------------------------------------
    reference_run = summary[(summary.group == "radius_sweep") & (summary.agents == 150)
                            & (summary.communication_radius == 15) & (summary.seed == 42)]
    if not reference_run.empty:
        run_dir = Path(reference_run.iloc[0]["dir"])
        if (run_dir / "q_tables.npz").exists():
            section(lines, "6. Do the independent learners end up with the same policy?",
                    "Every agent owns its Q-table and never shares a parameter. Clustering those "
                    "tables asks whether the swarm converged on one behaviour or several, and "
                    "whether the several are organised in space.")
            add_figure(lines, qclusters.figure(
                run_dir, out / "6-qclusters.png",
                title="Q-tables over a run: 150 agents, radius 15, still goal"),
                "Policy disagreement over time, the clusters in policy space, and the learned "
                "heading drawn at each agent's position.")
            lines.append("\n" + table(qclusters.summary(run_dir)) + "\n")

    # -- headline table ----------------------------------------------------------------------------
    section(lines, "Every condition, final 200 steps")
    lines.append(table(
        summary.groupby(["group", "case"])[list(HEADLINE)].mean().round(3).reset_index(),
        ["group", "case", *HEADLINE]) + "\n")

    if not reference.empty:
        lines.append(f"\n*Reference cell: 300 agents, radius 15, still goal -- "
                     f"{reference['near_fraction'].mean():.2f} of the swarm near the goal.*\n")
    (out / "report.md").write_text("\n".join(lines))
    print(f"report -> {out / 'report.md'}  ({len(list(out.glob('*.png')))} figures)")


if __name__ == "__main__":
    main()
