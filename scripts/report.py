#!/usr/bin/env python
"""Turn a finished (or half-finished) campaign into a report: figures, tables, and the text.

    uv run python scripts/report.py runs/campaign
    uv run python scripts/report.py runs/campaign --refresh      # re-read every metrics.csv

Each figure is written twice: a vector `.pdf` sized for an IEEEtran two-column paper, and a
`.png` of the same thing so `report.md` previews. The two comparative tables are written as
`.tex` (booktabs) next to them, and the report ends with paste-ready `\\begin{figure}` blocks.

Groups that have not run yet are skipped with a note, so this is also the way to look at a
campaign while it is still going.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from swarm_rl.viz import figures
from swarm_rl.viz.report import (
    load_curves,
    summarise_campaign,
    tex,
    with_ci,
)
from swarm_rl.viz.style import COL_W, use_report_style

REFERENCE_SEED = 42
"""The seed whose single runs the arena figures show."""
RADIUS_SWEEP_AGENTS = 150
"""Swarm size of both arena figures: the same N in both rows keeps S1 and S3 comparable."""
ARENA_RADII_COMPACT = (5.0, 8.0, 10.0, 15.0)
OBSTACLE_ARENA_RADII_COMPACT = (10.0, 15.0, 20.0, 30.0)
"""Four panels each in a single row: every radius run in each scenario (S3 only from r = 10)."""
ARENA_WIDTH_IN = COL_W * 4 / 3
"""Drawn four thirds of a column wide and printed at 0.8 of one: same panel size and height as
the three-panel row it replaced, with the extra radius in the horizontal space."""
ARENA_TEXT_PT = 13
"""Titles and key, before LaTeX scales the figure to 0.6 of its size."""
ARENA_KEY_ROOM_IN = 0.14
"""Extra height the larger key needs, so both arenas keep the same panel size."""
ADAPTIVITY_HEIGHT_IN = 1.39
"""Printed height of the adaptivity figure, drawn one column wide at natural size."""

ADAPTIVITY_LABELS = {
    "reference": "collective reward",
    "dtde_position_local": "self-localized local",
    "shared_table": "shared Q-table",
    "reward_local": "local reward",
}

HEADLINE = (
    "near_fraction",
    "in_goal_fraction",
    "final_true_distance_mean",
    "final_field_coverage",
    "final_boundary_pinned",
    "final_reward_mean",
)

FIGURES: list[tuple[Path, str, bool]] = []
"""Every figure produced, as (path, caption, full width), for the LaTeX snippets."""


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


def add_figure(lines: list[str], path: Path | None, caption: str, *, wide: bool = False) -> None:
    if path is None:
        lines.append(f"*(not available yet: {caption})*\n")
        return
    FIGURES.append((path, caption, wide))
    lines.append(f"![{caption}]({path.name})\n\n*{caption}*\n")


def table(frame: pd.DataFrame, columns: list[str] | None = None) -> str:
    """Markdown table. Six lines instead of a dependency whose only job would be this."""
    shown = frame[columns].copy() if columns else frame.copy()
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


def snippets() -> str:
    """Paste-ready LaTeX for the figures, at the width each was drawn for."""
    blocks = []
    for path, caption, wide in FIGURES:
        environment, width = ("figure*", "\\textwidth") if wide else ("figure", "\\columnwidth")
        blocks.append(
            f"\\begin{{{environment}}}[t]\n  \\centering\n"
            f"  \\includegraphics[width={width}]{{{path.stem}.pdf}}\n"
            f"  \\caption{{{tex(caption)}}}\n  \\label{{fig:{path.stem}}}\n"
            f"\\end{{{environment}}}"
        )
    return "```latex\n" + "\n\n".join(blocks) + "\n```\n"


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

    table_rows = [
        None if row is None else (row, [stats(row[1]), stats(row[2])]) for row in CONDITION_ROWS
    ]
    ranked = [cells for entry in table_rows if entry and entry[0][3] for cells in [entry[1]]]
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
        for entry in table_rows
    ]
    return "\n".join(
        [
            "\\begin{table}[t]",
            "\\centering",
            (
                "\\caption{Conditions at $(N^\\star, r^\\star)$: $F$ ($\\pm$ 95\\% half-interval) "
                "and $D$, best underlined. $^\\dagger$Frozen weights, drift from $t = 0$ in "
                "\\scen{2}.}"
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
                "\\caption{Mean near-goal fraction $F$ by radius $r$ and swarm size $N$, "
                "best underlined, -- where not run.}"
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

    if have("radius_sweep"):
        section(
            lines,
            "1. Reach and scale across scenarios",
            "The agents see two bits (goal sensor, obstacle sensor). Everything else they know "
            "about the goal arrives as a *reward* computed hop by hop by the swarm.",
        )
        add_figure(
            lines,
            figures.arena_panels(
                arena_runs(summary, "radius_sweep", RADIUS_SWEEP_AGENTS, ARENA_RADII_COMPACT),
                out / "A2-arena-compact.png",
                columns=4,
                width=ARENA_WIDTH_IN,
                text=ARENA_TEXT_PT,
                key_room=ARENA_KEY_ROOM_IN,
            ),
            "Final positions in the static-goal scenario (S1) for a 150-agent swarm at four "
            "radii, same seed. At $r = 5$ the field reaches 6 % of the swarm and nobody moves; "
            "at $r = 10$ most of it arrives; at $r = 15$ all of it does.",
        )
        if have("obstacles"):
            add_figure(
                lines,
                figures.arena_panels(
                    arena_runs(
                        summary, "obstacles", RADIUS_SWEEP_AGENTS, OBSTACLE_ARENA_RADII_COMPACT
                    ),
                    out / "A3-arena-obstacles-compact.png",
                    columns=4,
                    key=False,
                    width=ARENA_WIDTH_IN,
                    text=ARENA_TEXT_PT,
                ),
                "Final positions in the obstacle scenario (S3) for 150 agents in the S-corridor "
                "at four radii, same key as above.",
            )

    if have("ablations_moving"):
        section(
            lines,
            "2. Runtime adaptation when the goal drifts",
            "From step 1000 the goal moves at 0.05 units/step and nobody is told. The sources "
            "lose sight of it and the field re-anchors on whoever sees it next.",
        )
        add_figure(
            lines,
            figures.adaptivity_compact(
                load_curves(root, ["ablations_moving"]),
                out / "A5-adaptivity-compact.png",
                cases=ADAPTIVITY_LABELS,
                drift_at=1000,
                height=ADAPTIVITY_HEIGHT_IN,
            ),
            "Near-goal fraction over a run whose goal starts drifting at step 1000, 300 agents "
            "at radius 15. Bands are 95 % intervals over seeds.",
        )

    if have("ablations", "ablations_moving"):
        write_tex(out, "tab4-conditions.tex", _conditions_table(summary))
        write_tex(out, "tab5-reach-scenarios.tex", _reach_scenarios_table(summary))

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
        "Every figure is written as a `.pdf` at the width it was drawn for, and the "
        "two comparative tables as booktabs `.tex`.",
    )
    lines.append(snippets())
    lines.append(
        "\n```latex\n"
        + "\n".join(f"\\input{{{name}}}" for name in sorted(p.name for p in out.glob("tab*.tex")))
        + "\n```\n"
    )

    (out / "report.md").write_text("\n".join(lines))
    print(
        f"report -> {out / 'report.md'}  ({len(list(out.glob('*.pdf')))} figures, "
        f"{len(list(out.glob('tab*.tex')))} tables)"
    )


if __name__ == "__main__":
    main()
