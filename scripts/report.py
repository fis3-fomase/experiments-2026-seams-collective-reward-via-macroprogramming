#!/usr/bin/env python
"""Turn a finished (or half-finished) campaign into a report: figures, tables, and the text.

    uv run python scripts/report.py runs/campaign
    uv run python scripts/report.py runs/campaign --refresh      # re-read every metrics.csv

Each figure is written twice: a vector `.pdf` sized for an IEEEtran two-column paper, and a
`.png` of the same thing so `report.md` previews. The three comparative tables are written as
`.tex` (booktabs) next to them, and the report ends with paste-ready `\\begin{figure*}` blocks.

Groups that have not run yet are skipped with a note, so this is also the way to look at a
campaign while it is still going.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from swarm_rl.viz import figures, qclusters
from swarm_rl.viz.report import (
    latex_table,
    load_curves,
    summarise_campaign,
    tex,
    with_ci,
)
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

SHORT_LABELS = {
    "reference": "collective reward",
    "reward_local": "local reward",
    "reward_neg_distance": "reward $-d(t)$",
    "reward_disconnected_0": "disconnected pays 0",
    "obs_position": "self-localized",
    "dtde_position_local": "position + local reward",
    "shared_table": "shared Q-table",
    "eps_end_001": "$\\epsilon$ floor 0.01",
    "eps_end_020": "$\\epsilon$ floor 0.20",
    "sensing_radius_6": "sensing radius 6",
    "sensing_radius_24": "sensing radius 24",
    "bins_2_single_state": "single state",
    "gamma_0_myopic": "myopic ($\\gamma = 0$)",
    "spawn_far_corner": "spawned far away",
    "random_control": "random",
    "drift_010": "drift $\\times 2$",
    "drift_020": "drift $\\times 4$",
    "gnn": "GNN (shared)",
    "gnn_local": "GNN (local reward)",
    "hops_2": "GNN, 2 hops",
    "hops_4": "GNN, 4 hops",
    "hops_8": "GNN, 8 hops",
}
"""Legend- and axis-length names. The long strings above do not fit a 3.5 in column, and the
sentence they were carrying belongs in the caption anyway."""

REFERENCE_SEED = 42
"""The seed whose single runs the arena and Q-table figures show."""
RADIUS_SWEEP_AGENTS = 150
"""Swarm size of the obstacle-free arena figures and of the Q-table run."""
OBSTACLE_AGENTS = 300
"""Swarm size of the obstacle arena figures."""
QTABLE_RADIUS = 15.0
ARENA_RADII = (5.0, 8.0, 10.0, 15.0)
OBSTACLE_ARENA_RADII = (10.0, 15.0, 20.0, 30.0)
ARENA_RADII_COMPACT = (5.0, 10.0, 15.0)
OBSTACLE_ARENA_RADII_COMPACT = (10.0, 15.0, 30.0)
"""Four panels each, so both arena figures draw squares of the same size.

The ``_COMPACT`` variants are the same figures in a single row of three: half the height, at the
cost of the intermediate radius. Without walls that still leaves a failure, a halfway case and a
success (0.06, 0.61, 0.97); with walls it keeps the two ends and the middle (0.38, 0.56, 0.79).

The radii are chosen to straddle the threshold rather than to span the sweep: without walls the
field reaches 6 % of the swarm at r = 5 and 98 % at r = 15, and r = 20 and r = 30 are the same
picture as r = 15. With walls the swarm never collapses that far over the radii that were run, so
that figure keeps all four of them.
"""

ADAPTIVITY_CASES = ("reference", "reward_local", "dtde_position_local", "shared_table")
MOVING_ABLATION_CASES = ("reward_local", "dtde_position_local", "shared_table")
"""The conditions that answer the question their figure asks, and no others.

Both lists leave out the exploration floors and the drift-speed variants: they track the
reference to within a thousandth, so on a shared axis they are four lines on top of one. The
full set is Table II, which is the right shape for "everything we tried".
``MOVING_ABLATION_CASES`` omits ``reference`` because that figure plots differences *from* it.
"""

HEADLINE = (
    "near_fraction",
    "in_goal_fraction",
    "final_true_distance_mean",
    "final_field_coverage",
    "final_boundary_pinned",
    "final_reward_mean",
)

FIGURES: list[tuple[Path, str, bool, bool]] = []
"""Every figure produced, as (path, caption, full width, appendix), for the LaTeX snippets."""


def short(case: str) -> str:
    return SHORT_LABELS.get(case, ABLATION_LABELS.get(case, case))


def arena_runs(
    summary: pd.DataFrame,
    group: str,
    agents: int,
    radii: tuple[float, ...],
    seed: int = REFERENCE_SEED,
) -> list[tuple[str, Path]]:
    """One run per radius, all from the same seed.

    The panels are read side by side, so they have to start from the same spawn: a different
    seed per panel would show scattered agents that are a different draw, not a different radius.
    """
    rows = summary[
        (summary.group == group)
        & (summary.agents == agents)
        & (summary.communication_radius.isin(radii))
    ]
    pinned = rows[rows.seed == seed]
    rows = (pinned if not pinned.empty else rows).sort_values("communication_radius")
    rows = rows.drop_duplicates("communication_radius")
    return [(f"$r = {r:.0f}$", Path(d)) for r, d in rows[["communication_radius", "dir"]].values]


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


def add_figure(
    lines: list[str], path: Path | None, caption: str, *, wide: bool = True, appendix: bool = False
) -> None:
    if path is None:
        lines.append(f"*(not available yet: {caption})*\n")
        return
    FIGURES.append((path, caption, wide, appendix))
    lines.append(f"![{caption}]({path.name})\n\n*{caption}*\n")


def table(
    frame: pd.DataFrame, columns: list[str] | None = None, labels: dict[str, str] | None = None
) -> str:
    """Markdown table. Six lines instead of a dependency whose only job would be this."""
    shown = frame.copy()
    if labels and "case" in shown:
        shown["case"] = shown["case"].map(lambda c: labels.get(c, c))
    shown = shown[columns] if columns else shown
    shown = shown.round(3)
    header = "| " + " | ".join(str(c) for c in shown.columns) + " |"
    rule = "|" + "|".join("---" for _ in shown.columns) + "|"
    rows = [
        "| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |"
        for row in shown.itertuples(index=False)
    ]
    return "\n".join([header, rule, *rows])


def write_tex(out: Path, name: str, content: str) -> None:
    (out / name).write_text(content)


def snippets(appendix: bool) -> str:
    """Paste-ready LaTeX for the figures, at the width each was drawn for."""
    blocks = []
    for path, caption, wide, is_appendix in FIGURES:
        if is_appendix != appendix:
            continue
        environment, width = ("figure*", "\\textwidth") if wide else ("figure", "\\columnwidth")
        # The captions are written for `report.md`, where `95 %` is just text. In LaTeX the
        # per cent sign starts a comment and would swallow the rest of the caption.
        blocks.append(
            f"\\begin{{{environment}}}[t]\n  \\centering\n"
            f"  \\includegraphics[width={width}]{{{path.stem}.pdf}}\n"
            f"  \\caption{{{tex(caption)}}}\n  \\label{{fig:{path.stem}}}\n"
            f"\\end{{{environment}}}"
        )
    return "```latex\n" + "\n\n".join(blocks) + "\n```\n"


def _reach_table(summary: pd.DataFrame, groups: tuple[str, ...]) -> pd.DataFrame:
    """Near-goal fraction as mean +- half the 95 % interval, radius down, swarm size across."""
    cells = with_ci(
        summary[summary.group.isin(groups)],
        ["agents", "communication_radius"],
        "near_fraction",
        bounds=(0.0, 1.0),
    )
    cells["cell"] = [
        f"{row['mean']:.2f} $\\pm$ {(row['hi'] - row['lo']) / 2:.2f}" for _, row in cells.iterrows()
    ]
    wide = (
        cells.pivot(index="communication_radius", columns="agents", values="cell")
        .fillna("--")
        .reset_index()
    )
    wide.columns = ["radius", *[f"{int(c)} agents" for c in wide.columns[1:]]]
    wide["radius"] = wide["radius"].map(lambda r: f"{r:.0f}")
    return wide


def _ablation_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Every condition with a still goal and with a drifting one, and the gap between them."""
    still = with_ci(
        summary[summary.group == "ablations"], ["case"], "near_fraction", bounds=(0.0, 1.0)
    ).set_index("case")
    moving = with_ci(
        summary[summary.group == "ablations_moving"], ["case"], "near_fraction", bounds=(0.0, 1.0)
    ).set_index("case")
    rows = []
    for case in still.sort_values("mean", ascending=False).index:
        drift = moving["mean"].get(case, float("nan"))
        rows.append(
            {
                "condition": tex(short(case)),
                "still goal": f"{still.loc[case, 'mean']:.3f}",
                "drifting goal": "--" if pd.isna(drift) else f"{drift:.3f}",
                "$\\Delta$": "--" if pd.isna(drift) else f"{drift - still.loc[case, 'mean']:+.3f}",
            }
        )
    return pd.DataFrame(rows)


CONDITION_ROWS = (
    (
        "collective reward (ours)",
        ("ablations", "reference"),
        ("ablations_moving", "reference"),
        True,
    ),
    (r"\quad drift $2v$", None, ("ablations_moving", "drift_010"), False),
    (r"\quad drift $4v$", None, ("ablations_moving", "drift_020"), False),
    None,
    ("local reward", ("ablations", "reward_local"), ("ablations_moving", "reward_local"), True),
    (
        "self-localized local reward",
        ("ablations", "dtde_position_local"),
        ("ablations_moving", "dtde_position_local"),
        True,
    ),
    ("shared Q-table", ("ablations", "shared_table"), ("ablations_moving", "shared_table"), True),
    (
        r"\quad frozen$^\dagger$",
        ("ctde_deploy_static", "shared_table"),
        ("ctde_deploy_moving", "shared_table"),
        True,
    ),
    (
        "random policy",
        ("ablations", "random_control"),
        ("ablations_moving", "random_control"),
        True,
    ),
)
r"""The paper's table of conditions: (label, still-goal run, drifting-goal run, ranked); None is
a rule. Ranked rows compete for the underlined best; the drift-speed rows are stress tests of
our own method, not competitors.

Every number the results discuss at the reference cell is one of these cells, so the text never
quotes a value the reader cannot find. The labels use the paper's macros (``\scen``)."""


def _conditions_table(summary: pd.DataFrame) -> str:
    """F (mean, half the 95 % interval) and D per condition, best of each column underlined."""

    def stats(where: tuple[str, str] | None) -> tuple[float, float, float] | None:
        subset = (
            summary[(summary.group == where[0]) & (summary.case == where[1])]
            if where
            else summary.iloc[:0]
        )
        if subset.empty:
            return None
        f = with_ci(subset.assign(cell=0), ["cell"], "near_fraction", bounds=(0.0, 1.0)).iloc[0]
        return (
            round(f["mean"], 2),
            round((f["hi"] - f["lo"]) / 2, 2),
            round(subset["final_true_distance_mean"].mean(), 1),
        )

    table = [
        None if row is None else (row, [stats(row[1]), stats(row[2])]) for row in CONDITION_ROWS
    ]
    ranked = [cells for entry in table if entry and entry[0][3] for cells in [entry[1]]]
    # Compared on the printed value, so a tie on the page is underlined twice, never once.
    best = [
        (max(c[k][0] for c in ranked if c[k]), min(c[k][2] for c in ranked if c[k])) for k in (0, 1)
    ]

    def cells(row: tuple, k: int, value: tuple[float, float, float] | None) -> list[str]:
        if value is None:
            return ["--", "--"]
        mean, half, distance = value

        def mark(text: str, hit: bool) -> str:
            return f"\\underline{{{text}}}" if row[3] and hit else text

        return [
            mark(f"{mean:.2f}", mean == best[k][0]) + f"\\,{{\\scriptsize$\\pm${half:.2f}}}",
            mark(f"{distance:.1f}", distance == best[k][1]),
        ]

    rows = [
        "\\midrule"
        if entry is None
        else " & ".join(
            [entry[0][0], *cells(entry[0], 0, entry[1][0]), *cells(entry[0], 1, entry[1][1])]
        )
        + " \\\\"
        for entry in table
    ]
    return "\n".join(
        [
            "\\begin{table}[t]",
            "\\centering",
            (
                "\\caption{Conditions at $(N^\\star, r^\\star)$: $F$ ($\\pm$ half the 95\\% "
                "interval) "
                "and $D$, goal still (\\scen{1}) or drifting (\\scen{2}); the best of each column "
                "is "
                "underlined. $^\\dagger$Frozen weights; in \\scen{2} the goal drifts from the "
                "first step.}"
            ),
            "\\label{tab:conditions}",
            "\\footnotesize",
            "\\setlength{\\tabcolsep}{4pt}",
            "\\begin{tabular}{@{}lrrrr@{}}",
            "\\toprule",
            " & \\multicolumn{2}{c}{\\scen{1}} & \\multicolumn{2}{c}{\\scen{2}} \\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}",
            "condition & $F$ & $D$ & $F$ & $D$ \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )


REACH_SCENARIOS = (
    ("radius_sweep", "radius_sweep_large"),
    ("moving_goal", "moving_goal_large"),
    ("obstacles", "obstacles_large"),
)
"""S1, S2, S3 in the paper's order: still goal, drifting goal, walls."""


def _reach_scenarios_table(summary: pd.DataFrame) -> str:
    """F by radius (rows) and swarm size (columns), one block of columns per scenario."""
    sizes = sorted(summary[summary.group.isin(REACH_SCENARIOS[0])]["agents"].unique())
    blocks = [
        with_ci(
            summary[summary.group.isin(groups)], ["communication_radius", "agents"], "near_fraction"
        ).set_index(["communication_radius", "agents"])["mean"]
        for groups in REACH_SCENARIOS
    ]
    radii = sorted({r for block in blocks for r, _ in block.index})
    # Best of each column underlined, compared on the printed value so ties are all marked.
    best = [
        {n: max(round(v, 2) for (_, m), v in block.items() if m == n) for n in sizes}
        for block in blocks
    ]

    def cell(k: int, r: float, n: int) -> str:
        if (r, n) not in blocks[k].index:
            return "--"
        value = round(blocks[k][(r, n)], 2)
        text = f"{value:.2f}"
        return f"\\underline{{{text}}}" if value == best[k][n] else text

    rows = [
        " & ".join([f"{r:.0f}", *(cell(k, r, n) for k in range(len(blocks)) for n in sizes)])
        + " \\\\"
        for r in radii
    ]
    width = len(sizes)
    spans = " & ".join(
        f"\\multicolumn{{{width}}}{{c}}{{\\scen{{{k + 1}}}}}" for k in range(len(blocks))
    )
    rules = "".join(
        f"\\cmidrule(lr){{{2 + k * width}-{1 + (k + 1) * width}}}" for k in range(len(blocks))
    )
    return "\n".join(
        [
            "\\begin{table}[t]",
            "\\centering",
            (
                "\\caption{Near-goal fraction $F$ by communication radius $r$ (rows) and swarm "
                "size $N$ "
                "(columns) in each scenario, as means over seeds; the best of each column is "
                "underlined, -- where not run.}"
            ),
            "\\label{tab:reach}",
            "\\footnotesize",
            "\\setlength{\\tabcolsep}{2.6pt}",
            f"\\begin{{tabular}}{{@{{}}r{'r' * width * len(blocks)}@{{}}}}",
            "\\toprule",
            f" & {spans} \\\\",
            rules,
            "$r$ & " + " & ".join(f"{n:d}" for _ in blocks for n in sizes) + " \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )


REGIME_PHASES = (
    ("ctde_train", "train"),
    ("ctde_deploy_static", "frozen"),
    ("ctde_deploy_moving", "drift"),
)


def _regime_table(summary: pd.DataFrame) -> pd.DataFrame:
    """DTDE against CTDE, online and frozen. `f` is the near-goal fraction, `d` the distance.

    Both columns are needed: every graph-network condition bottoms out at f = 0, so only the
    distance the swarm settles at separates them.
    """

    def cell(group: str, case: str, column: str) -> str:
        subset = summary[(summary.group == group) & (summary.case == case)][column]
        if subset.empty:
            return "--"
        return f"{subset.mean():.2f}" if column == "near_fraction" else f"{subset.mean():.1f}"

    rows = []
    for group, case, name in (
        ("ablations", "reference", "DTDE, independent (ours)"),
        ("ablations", "random_control", "random policy"),
    ):
        rows.append(
            {
                "regime": name,
                "train $f$": cell(group, case, "near_fraction"),
                "train $d$": cell(group, case, "final_true_distance_mean"),
                **{f"{tag} ${metric}$": "--" for _, tag in REGIME_PHASES[1:] for metric in "fd"},
            }
        )
    for case in ("shared_table", "gnn", "gnn_local"):
        row = {"regime": f"CTDE, {tex(short(case))}"}
        for group, tag in REGIME_PHASES:
            row[f"{tag} $f$"] = cell(group, case, "near_fraction")
            row[f"{tag} $d$"] = cell(group, case, "final_true_distance_mean")
        rows.append(row)
    for case in ("hops_2", "hops_4", "hops_8"):
        rows.append(
            {
                "regime": f"CTDE, {tex(short(case))}, online",
                "train $f$": cell("gnn_online", case, "near_fraction"),
                "train $d$": cell("gnn_online", case, "final_true_distance_mean"),
                **{f"{tag} ${metric}$": "--" for _, tag in REGIME_PHASES[1:] for metric in "fd"},
            }
        )
    return pd.DataFrame(rows).replace({None: "--"})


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

    def have(*names: str) -> bool:
        return all(name in groups for name in names)

    lines: list[str] = [
        f"# Campaign report: `{root}`\n",
        (
            f"{len(summary)} completed runs across {len(groups)} groups. "
            "Every figure below reads ground truth; no agent ever did.\n"
        ),
        _methods(summary),
    ]

    # -- 1. the scaling question ------------------------------------------------------------------
    if have("radius_sweep"):
        static = ("radius_sweep", "radius_sweep_large")
        section(
            lines,
            "1. How far does a collectively computed reward reach?",
            "The agents see two bits (goal sensor, obstacle sensor). Everything else they know "
            "about the goal arrives as a *reward* computed hop by hop by the swarm. The "
            "communication radius is therefore not a detail of the physics: it decides whether "
            "the reward exists at all.",
        )
        add_figure(
            lines,
            figures.scaling(
                summary,
                out / "1-scaling.png",
                groups=static,
                control_groups=("radius_sweep_random",) if have("radius_sweep_random") else (),
            ),
            "Near-goal fraction after 2000 steps. In (a) it is plotted against the configured "
            "communication radius, where the three swarm sizes are three different curves; in "
            "(b) against the number of neighbours each agent actually ended up with, where they "
            "largely collapse onto one. The radius is not what decides whether the collective "
            "reward reaches an agent -- the neighbour count is, and the same radius buys a very "
            "different one at a different density. Markers distinguish swarm size: circles 150 "
            "agents, squares 300, triangles 600. Bands are 95 % Student-t intervals over seeds; "
            "the grey band is the random-policy control.",
            wide=False,
        )
        add_figure(
            lines,
            figures.learning_curves(
                load_curves(root, ["radius_sweep"]), out / "1-curves.png", group="radius_sweep"
            ),
            "Near-goal fraction over a run, one panel per swarm size. Each line is one "
            "communication radius, shaded light to dark with increasing radius and named in the "
            "legend; the remaining radii are drawn in grey as context. Lines are means over "
            "seeds and the shaded band is the 95 % Student-t interval over them.",
            wide=False,
        )
        add_figure(
            lines,
            figures.arena_panels(
                arena_runs(summary, "radius_sweep", RADIUS_SWEEP_AGENTS, ARENA_RADII),
                out / "1-arena.png",
            ),
            "Where a 150-agent swarm ends up, at four communication radii either side of the "
            "threshold, same seed in every panel. At $r = 5$ the field reaches 6 % of the swarm "
            "and the agents are still where they spawned; at $r = 8$ it reaches most of them but "
            "only a fifth arrive; by $r = 15$ the whole swarm does. The circle in each corner is "
            "that panel's radius, drawn to scale. Agents the field reached are shaded "
            "light-to-dark by their own distributed estimate, so pale is close.",
            wide=False,
        )
        cells = with_ci(
            summary[summary.group.isin(static)],
            ["agents", "communication_radius"],
            "near_fraction",
            bounds=(0.0, 1.0),
        )
        lines.append(
            "\n"
            + table(
                cells.rename(columns={"mean": "near_fraction"}),
                ["agents", "communication_radius", "near_fraction", "lo", "hi", "count"],
            )
            + "\n"
        )
        write_tex(
            out,
            "tab1-reach.tex",
            latex_table(
                _reach_table(summary, static),
                "Fraction of the swarm near the goal after 2000 steps, as mean $\\pm$ half the "
                "95\\% "
                "Student-t interval over seeds. The collective reward does not exist below the "
                "percolation threshold of the communication graph.",
                "tab:reach",
            ),
        )

    # -- 2. the goal moves ------------------------------------------------------------------------
    if have("moving_goal"):
        section(
            lines,
            "2. The goal drifts away from where it was learned",
            "From step 1000 the goal moves at 0.05 units/step and nobody is told. The sources "
            "lose sight of it, the field has to re-anchor on whoever sees it next, and a policy "
            "that merely memorised a direction is now wrong.",
        )
        add_figure(
            lines,
            figures.learning_curves(
                load_curves(root, ["moving_goal"]),
                out / "2-curves.png",
                group="moving_goal",
                drift_at=1000,
            ),
            "The same grid with a goal that starts drifting at step 1000 (vertical rule). Lines "
            "and labels are communication radii as in the figure above; panels are swarm sizes. "
            "Bands are 95 % intervals over seeds.",
            wide=False,
        )
        if have("ablations_moving"):
            # The exploration floors track the reference exactly; they say nothing about
            # adaptivity and only cost the reader four curves. They stay in Table II.
            cases = {
                c: short(c)
                for c in ADAPTIVITY_CASES
                if c in set(summary[summary.group == "ablations_moving"]["case"])
            }
            add_figure(
                lines,
                figures.adaptivity(
                    summary[summary.group == "ablations_moving"],
                    load_curves(root, ["ablations_moving"]),
                    out / "2-adaptivity.png",
                    cases=cases,
                    drift_at=1000,
                ),
                "Who follows a goal that moves. (a) Mean ground-truth distance to the goal over "
                "the run; the rule marks the step the goal starts drifting. (b) The distance each "
                "condition settles at afterwards, with 95 % intervals over seeds; blue is within "
                "half again the best result. Each condition keeps the same colour and marker in "
                "both panels.",
                wide=False,
            )

    # -- 3. obstacles -----------------------------------------------------------------------------
    if have("obstacles"):
        section(
            lines,
            "3. Walls: the field becomes a geodesic",
            "Three walls leave an S-shaped corridor. A wall stops radio as well as bodies, so "
            "the distributed estimate measures the detour, not the straight line; an agent that "
            "feels a wall branches out of the aggregate program entirely and is paid the worst "
            "reward in the system.",
        )
        add_figure(
            lines,
            figures.scaling(
                summary, out / "3-scaling.png", groups=("obstacles", "obstacles_large")
            ),
            "The same measurement with three walls in the arena: near-goal fraction against "
            "communication radius (a) and against measured mean degree (b). Radius now has to buy "
            "connectivity *around* the obstacles, so the curve saturates lower and later.",
            wide=False,
        )
        add_figure(
            lines,
            figures.learning_curves(
                load_curves(root, ["obstacles"]), out / "3-curves.png", group="obstacles"
            ),
            "Learning curves with walls, by communication radius and swarm size. Bands are 95 % "
            "intervals over seeds.",
            wide=False,
        )
        add_figure(
            lines,
            figures.arena_panels(
                arena_runs(summary, "obstacles", OBSTACLE_AGENTS, OBSTACLE_ARENA_RADII),
                out / "3-arena.png",
            ),
            "The same four squares with three walls in the arena, 300 agents, same seed in every "
            "panel. Grey rectangles are the walls, which block radio as well as bodies, so an "
            "agent's shading -- light-to-dark by its own distributed estimate -- is a geodesic "
            "distance through the gaps rather than a straight line. Here no radius that was run "
            "fails outright, but none reaches the whole swarm either: the band of agents hugging "
            "a wall is branched out of the aggregate program and is paid the worst reward in the "
            "system.",
            wide=False,
        )

    # -- 4. ablations -----------------------------------------------------------------------------
    if have("ablations"):
        section(
            lines,
            "4. What each ingredient is worth",
            "One cell (300 agents, radius 15), one change at a time, five seeds each. Table 2 "
            "carries every condition; the figure shows only the ones that move the result, "
            "once the goal starts drifting.",
        )
        if have("ablations_moving"):
            add_figure(
                lines,
                figures.ablation_effects(
                    summary,
                    out / "4-ablations-moving.png",
                    group="ablations_moving",
                    reference="reference",
                    labels=SHORT_LABELS,
                    cases=MOVING_ABLATION_CASES,
                ),
                "What the collective term is worth once the goal drifts from step 1000: change in "
                "near-goal fraction against the reference, which is the collective reward with the "
                "two sensor bits as the only observation. Bars are means with 95 % intervals over "
                "seeds and dots are the individual seeds. Replacing the collective reward with a "
                "local one, or handing the agent its own coordinates alongside that local reward, "
                "costs the swarm the goal; sharing one Q-table across the swarm costs it a third.",
                wide=False,
            )
        stats = with_ci(
            summary[summary.group == "ablations"], ["case"], "near_fraction", bounds=(0.0, 1.0)
        )
        lines.append(
            "\n"
            + table(
                stats.rename(columns={"mean": "near_fraction"}),
                ["case", "near_fraction", "lo", "hi", "count"],
                ABLATION_LABELS,
            )
            + "\n"
        )
        if have("ablations_moving"):
            write_tex(out, "tab4-conditions.tex", _conditions_table(summary))
            write_tex(out, "tab5-reach-scenarios.tex", _reach_scenarios_table(summary))
            write_tex(
                out,
                "tab2-ablations.tex",
                latex_table(
                    _ablation_table(summary),
                    "One change at a time against the reference cell (300 agents, radius 15, five "
                    "seeds): fraction of the swarm near the goal with a still goal and with a goal "
                    "that drifts from step 1000, and the difference between them. Each condition "
                    "is named by what it changes; \\emph{collective reward} is the reference, "
                    "$r(t) = d(t-1) - d(t)$ with the two sensor bits as the only observation. "
                    "Conditions that were only run with a still goal are marked --.",
                    "tab:ablations",
                    column_format="lrrr",
                ),
            )

    # -- 5. training regimes ----------------------------------------------------------------------
    if have("ctde_train") or have("gnn_online"):
        section(
            lines,
            "5. Independent learning against centralised training",
            "The comparison is against CTDE in both its forms: one Q-table shared by the whole "
            "swarm, and a single graph network trained on the entire communication graph with "
            "each neighbour's bearing -- strictly more than our own agents get. The question "
            "is whether learning *what* to communicate matches a protocol that was designed, "
            "and what freezing the policy costs when the world then moves.",
        )
        regime_groups = [
            g
            for g in ("ablations", "ctde_train", "ctde_deploy_static", "ctde_deploy_moving")
            if g in groups
        ]
        add_figure(
            lines,
            figures.regime_curves(
                load_curves(root, regime_groups),
                out / "5-ctde.png",
                # gnn_local is left to Table III: three seeds that disagree by 90 units give
                # it an interval from 0 to 186, which rescales the panel and hides the
                # 10 / 13 / 24 separation the figure exists to show.
                training=[
                    (g, c)
                    for g, c in (
                        ("ablations", "reference"),
                        ("ctde_train", "shared_table"),
                        ("ctde_train", "gnn"),
                    )
                    if g in groups
                ],
                deployment=[
                    (g, c)
                    for g in ("ctde_deploy_static", "ctde_deploy_moving")
                    for c in ("shared_table", "gnn")
                    if g in groups
                ],
                labels=SHORT_LABELS,
                control=("ablations", "random_control") if have("ablations") else None,
                moving_group="ctde_deploy_moving",
            ),
            "Independent learning (DTDE) against centralised training (CTDE), 300 agents at "
            "radius 15. (a) Fraction of the swarm near the goal while learning online. (b) The "
            "same runs as ground-truth distance, which is the only axis that separates the graph "
            "networks -- their near-goal fraction is zero throughout. (c) The centrally trained "
            "weights frozen and deployed, in the world they were trained in (solid) and in one "
            "where the goal drifts (dashed). Grey bands are the random-policy control; lines are "
            "means over seeds and shaded bands are 95 % Student-t intervals over them, "
            "wide because the centrally trained conditions have three seeds and they "
            "disagree.",
            wide=False,
        )
        ctde = summary[
            summary.group.isin(
                ["ctde_train", "ctde_deploy_static", "ctde_deploy_moving", "gnn_online"]
            )
        ].copy()
        ctde["condition"] = ctde["group"] + " / " + ctde["case"]
        stats = with_ci(ctde, ["condition"], "near_fraction", bounds=(0.0, 1.0))
        # The near-goal fraction bottoms out at zero for every graph-network condition, so it
        # cannot show what separates them; the distance the swarm actually settled at can.
        distance = with_ci(ctde, ["condition"], "final_true_distance_mean")
        stats = stats.merge(
            distance[["condition", "mean"]].rename(columns={"mean": "final_distance"}),
            on="condition",
        ).sort_values("mean", ascending=False)
        lines.append(
            "\n"
            + table(
                stats.rename(columns={"mean": "near_fraction"}),
                ["condition", "near_fraction", "lo", "hi", "final_distance", "count"],
            )
            + "\n"
        )
        write_tex(
            out,
            "tab3-regimes.tex",
            latex_table(
                _regime_table(summary),
                "Training regimes at the reference cell (300 agents, radius 15). $f$ is the "
                "fraction "
                "of the swarm near the goal over the final 200 steps, $d$ the mean ground-truth "
                "distance; \\emph{train} is learning online, \\emph{frozen} is the resulting "
                "weights "
                "deployed without learning in the world they trained in, and \\emph{drift} the "
                "same "
                "weights with a goal that moves. Both columns are needed: every graph network "
                "reaches "
                "$f = 0$, and only $d$ separates them.",
                "tab:regimes",
                wide=True,
                column_format="lrrrrrr",
            ),
        )
        hops = ctde[ctde.case.str.startswith("hops") & ~ctde.case.str.endswith("moving")]
        if not hops.empty:
            trend = hops.groupby("case")["final_true_distance_mean"].mean().sort_index()
            lines.append(
                "\nDepth is hops. The near-goal fraction is zero for every graph network, but the "
                "distance the swarm settles at falls monotonically as the network is given more "
                "rounds of message passing -- "
                + ", ".join(
                    f"{case.replace('hops_', '')} hops {value:.1f}" for case, value in trend.items()
                )
                + " against 51 for a random policy and 11 for the collective reward. The baseline "
                "is not failing to learn; it is reading a neighbourhood that stops before the "
                "goal does. A field propagates one hop per round with no depth limit, and that "
                "difference is the result.\n"
            )

    # -- 6. Q-tables ------------------------------------------------------------------------------
    reference_run = summary[
        (summary.group == "radius_sweep")
        & (summary.agents == RADIUS_SWEEP_AGENTS)
        & (summary.communication_radius == QTABLE_RADIUS)
        & (summary.seed == REFERENCE_SEED)
    ]
    if not reference_run.empty:
        run_dir = Path(reference_run.iloc[0]["dir"])
        if (run_dir / "q_tables.npz").exists():
            section(
                lines,
                "6. Do the independent learners end up with the same policy?",
                "Every agent owns its Q-table and never shares a parameter. Clustering those "
                "tables asks whether the swarm converged on one behaviour or several, and "
                "whether the several are organised in space.",
            )
            add_figure(
                lines,
                qclusters.figure(run_dir, out / "6-qclusters.png"),
                "Q-tables over one run (150 agents, radius 15, still goal). (a) Mean "
                "pairwise distance between agents' Q preferences and the silhouette of a "
                "three-way clustering, over the run. (b) The same tables projected on their "
                "first two principal components, coloured by cluster. (c) Each agent's "
                "greedy heading drawn at its position in the arena, coloured by the same "
                "cluster; grey dots are agents whose greedy action is STAY and the star is the "
                "goal.",
                wide=False,
            )
            lines.append("\n" + table(qclusters.summary(run_dir)) + "\n")
    references = sorted(
        summary[(summary.group == "ablations") & (summary.case == "reference")]["dir"]
    )
    if references and all((Path(d) / "q_tables.npz").exists() for d in references):
        add_figure(
            lines,
            qclusters.meso_figure(references, out / "A7-meso-structure.png"),
            "Meso-level structure at convergence (last checkpoint), reference cell, still "
            "goal. (a) Each agent's recovery heading -- its greedy move when it does not "
            "sense the goal -- around the goal (first seed); dashed: the goal-sensing "
            "radius. (b) Where the agents of each heading sit around the goal, pooled "
            "over seeds.",
            wide=False,
            appendix=True,
        )
        scores = [qclusters.alignment(d) for d in references]
        lines.append(
            "\n"
            + table(
                pd.DataFrame(scores, columns=["alignment", "shuffled", "p"]).assign(
                    seed=[Path(d).name for d in references]
                )
            )
            + "\n"
        )

    # -- appendix ----------------------------------------------------------------------------------
    if have("radius_sweep"):
        section(
            lines,
            "Appendix: the arenas in a single row",
            "The same two figures at three radii instead of four, one row instead of two. "
            "Half the height for one radius less -- swap them in if the page is tight, but "
            "swap in both, or the two arenas stop drawing the same square.",
        )
        add_figure(
            lines,
            figures.arena_panels(
                arena_runs(summary, "radius_sweep", RADIUS_SWEEP_AGENTS, ARENA_RADII_COMPACT),
                out / "A2-arena-compact.png",
                columns=3,
            ),
            "Compact alternative to the four-panel arena: a 150-agent swarm at three radii. At $r "
            "= 5$ the "
            "field reaches 6 % of the swarm and nobody moves; at $r = 10$ most of it arrives; "
            "at $r = 15$ all of it does.",
            wide=False,
            appendix=True,
        )
        if have("obstacles"):
            add_figure(
                lines,
                figures.arena_panels(
                    arena_runs(summary, "obstacles", OBSTACLE_AGENTS, OBSTACLE_ARENA_RADII_COMPACT),
                    out / "A3-arena-obstacles-compact.png",
                    columns=3,
                    key=False,
                ),
                "Compact alternative to the four-panel obstacle arena: 300 agents in the "
                "S-corridor "
                "at three radii, same key as above. Even at $r = 30$, a radius a third of "
                "the arena wide, a fifth of the swarm never gets round the walls.",
                wide=False,
                appendix=True,
            )
            add_figure(
                lines,
                figures.reach_compact(
                    summary,
                    out / "A4-reach-compact.png",
                    panels={
                        "open arena": ("radius_sweep", "radius_sweep_large"),
                        "three walls": ("obstacles", "obstacles_large"),
                    },
                    control_groups=("radius_sweep_random",) if have("radius_sweep_random") else (),
                ),
                "Compact alternative to the two scaling figures: near-goal fraction over the "
                "final 200 steps against the neighbours each agent measured, without walls (a) "
                "and with them (b). Each point is one communication radius; bands are 95 % "
                "Student-t intervals over seeds; the grey band is the random policy.",
                wide=False,
                appendix=True,
            )

    if have("ablations_moving"):
        add_figure(
            lines,
            figures.adaptivity_compact(
                load_curves(root, ["ablations_moving"]),
                out / "A5-adaptivity-compact.png",
                # Named by what reaches the learner: its state, and which reward.
                cases={
                    "reference": "collective reward",
                    "dtde_position_local": "self-localized local",
                    "shared_table": "shared Q-table",
                    "reward_local": "local reward",
                },
                drift_at=1000,
            ),
            "Compact alternative to the adaptivity figure: near-goal fraction over a run whose "
            "goal starts drifting at step 1000, 300 agents at radius 15. Bands are 95 % "
            "intervals over seeds.",
            wide=False,
            appendix=True,
        )

    if have("ablations"):
        section(
            lines,
            "Appendix: every ablation, still goal",
            "Section 4 shows the four conditions that change the answer. This is the rest of "
            "the grid -- the exploration floors, the discretisation, the sensing radius, the "
            "discount -- in one panel, for a reader who wants to see that they were tried and "
            "that they did nothing.",
        )
        add_figure(
            lines,
            figures.ablation_effects(
                summary,
                out / "A1-ablations.png",
                group="ablations",
                reference="reference",
                labels=SHORT_LABELS,
            ),
            "Every ablation with a still goal: change in near-goal fraction against the "
            "reference. Bars are means with 95 % intervals over seeds, dots the individual "
            "seeds; blue is better than the reference, red worse.",
            wide=False,
            appendix=True,
        )

    # -- headline table ----------------------------------------------------------------------------
    section(lines, "Every condition, final 200 steps")
    lines.append(
        table(
            summary.groupby(["group", "case"])[list(HEADLINE)].mean().round(3).reset_index(),
            ["group", "case", *HEADLINE],
        )
        + "\n"
    )

    if not reference.empty:
        lines.append(
            f"\n*Reference cell: 300 agents, radius 15, still goal -- "
            f"{reference['near_fraction'].mean():.2f} of the swarm near the goal.*\n"
        )

    section(
        lines,
        "LaTeX",
        "Every figure is also written as a `.pdf` at the width it was drawn for, and the "
        "three comparative tables as booktabs `.tex`. Drop the files next to the paper and "
        "paste the blocks below.",
    )
    lines.append(snippets(appendix=False))
    lines.append(
        "\n```latex\n"
        + "\n".join(f"\\input{{{name}}}" for name in sorted(p.name for p in out.glob("tab*.tex")))
        + "\n```\n"
    )
    lines.append("\nAppendix figures:\n")
    lines.append(snippets(appendix=True))

    (out / "report.md").write_text("\n".join(lines))
    print(
        f"report -> {out / 'report.md'}  ({len(list(out.glob('*.pdf')))} figures, "
        f"{len(list(out.glob('tab*.tex')))} tables)"
    )


if __name__ == "__main__":
    main()
