"""Aggregate a campaign into one report: tidy tables first, then the figures.

Everything here reads ground truth (true distances, arrival counts). That is the point: it is the
external evaluation of runs whose agents never saw any of it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

FINAL_WINDOW = 200
"""Steps averaged at the end of a run. One final step is a sample of a noisy process."""
START_WINDOW = 50

CURVE_COLUMNS = (
    "true_distance_mean",
    "agents_near_goal",
    "agents_in_goal_region",
    "field_coverage",
    "mean_degree",
    "connected_components",
    "boundary_pinned",
    "reward_mean",
    "agents_obstructed",
    "n_sources",
)


# -- loading -------------------------------------------------------------------------------------


def load_manifest(root: str | Path) -> pd.DataFrame:
    """Every finished run under ``root``, read from the run directories themselves.

    The campaign writes a ``manifest.csv``, but the directories are the durable record: a campaign
    can be run in pieces, resumed, or split across several processes working on different groups,
    and the report should describe what is actually on disk either way. Each directory carries its
    own ``config.json``, which is the metadata this needs.
    """
    root = Path(root)
    rows = []
    for config_path in sorted(root.glob("*/*/seed*/config.json")):
        run_dir = config_path.parent
        if not (run_dir / "metrics.csv").exists():
            continue
        config = json.loads(config_path.read_text())
        rows.append(
            {
                "group": run_dir.parent.parent.name,
                "case": run_dir.parent.name,
                "seed": int(run_dir.name.removeprefix("seed")),
                "dir": str(run_dir),
                "agents": config["simulation"]["agents"],
                "communication_radius": config["simulation"]["communication_radius"],
                "algorithm": config["rl"]["algorithm"],
                "reward_kind": config["reward"]["kind"],
                "drifting": int(bool(config["simulation"]["goal_drift_after"])),
                "status": "ok",
            }
        )
    if not rows:
        raise FileNotFoundError(f"no finished runs under {root}")
    return pd.DataFrame(rows)


def summarise_campaign(root: str | Path, *, refresh: bool = False) -> pd.DataFrame:
    """One row per run: the metadata plus final-window means. Cached, because it reads 300+ files."""
    root = Path(root)
    cache = root / "summary.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache)

    rows = []
    for record in load_manifest(root).to_dict("records"):
        frame = _metrics(Path(record["dir"]))
        if frame is None:
            continue
        agents = float(record["agents"])
        tail, head = frame.tail(FINAL_WINDOW), frame.head(START_WINDOW)
        row = {
            key: record[key]
            for key in (
                "group",
                "case",
                "seed",
                "dir",
                "agents",
                "communication_radius",
                "algorithm",
                "reward_kind",
                "drifting",
            )
        }
        row |= {
            f"final_{column}": float(tail[column].mean())
            for column in CURVE_COLUMNS
            if column in frame
        }
        row |= {
            "steps": float(len(frame)),
            "start_true_distance": float(head["true_distance_mean"].mean()),
            "near_fraction": float(tail["agents_near_goal"].mean()) / agents,
            "in_goal_fraction": float(tail["agents_in_goal_region"].mean()) / agents,
            "near_fraction_start": float(head["agents_near_goal"].mean()) / agents,
        }
        row["distance_change"] = row["final_true_distance_mean"] - row["start_true_distance"]
        row |= _adaptivity(frame, record)
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(cache, index=False)
    return summary


def _metrics(run_dir: Path) -> pd.DataFrame | None:
    path = run_dir / "metrics.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    if "step" not in frame:
        frame["step"] = np.arange(1, len(frame) + 1)
    return frame


def _adaptivity(frame: pd.DataFrame, record: dict) -> dict[str, float]:
    """How much the goal moving costs, and whether the swarm gets it back.

    ``drift_cost`` is the worst excursion of the tracking error after the goal starts moving,
    relative to the error just before it; ``recovery_steps`` counts the steps from the first move
    until the error is back inside 10 % of the pre-drift level (1 = recovered immediately), and
    NaN means it never did.
    """
    if not record.get("drifting"):
        return {}
    config = pd.read_json(Path(record["dir"]) / "config.json", typ="series")
    start = int(config["simulation"]["goal_drift_after"])
    before = frame[frame["step"].between(max(1, start - FINAL_WINDOW), start)]
    after = frame[frame["step"] > start]
    if before.empty or after.empty:
        return {}
    baseline = float(before["true_distance_mean"].mean())
    error = after["true_distance_mean"].to_numpy()
    recovered = np.flatnonzero(error <= baseline * 1.1)
    return {
        "pre_drift_distance": baseline,
        "drift_cost": float(error.max() - baseline),
        "post_drift_distance": float(after["true_distance_mean"].tail(FINAL_WINDOW).mean()),
        "recovery_steps": float(recovered[0] + 1) if recovered.size else float("nan"),
    }


def load_curves(
    root: str | Path,
    groups: list[str],
    *,
    every: int = 10,
    columns: tuple[str, ...] = CURVE_COLUMNS,
) -> pd.DataFrame:
    """Down-sampled per-step series for the runs of some groups, in long form."""
    manifest = load_manifest(root)
    manifest = manifest[manifest["group"].isin(groups)]
    frames = []
    for record in manifest.to_dict("records"):
        frame = _metrics(Path(record["dir"]))
        if frame is None:
            continue
        keep = ["step", *[c for c in columns if c in frame]]
        frame = frame[keep].iloc[::every].copy()
        frame["near_fraction"] = frame["agents_near_goal"] / float(record["agents"])
        for key in (
            "group",
            "case",
            "seed",
            "agents",
            "communication_radius",
            "algorithm",
            "reward_kind",
            "drifting",
        ):
            frame[key] = record[key]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# -- aggregation ---------------------------------------------------------------------------------


def with_ci(
    frame: pd.DataFrame, by: list[str], value: str, bounds: tuple[float, float] | None = None
) -> pd.DataFrame:
    """Mean and a 95 % interval over seeds. Student-t, because a cell holds three to five of them.

    ``bounds`` clips the interval to the range the quantity can actually take: a fraction of the
    swarm cannot be -0.1, and printing that only makes a reader distrust the table.
    """
    grouped = frame.groupby(by, dropna=False)[value]
    out = grouped.agg(["mean", "std", "count"]).reset_index()
    half = np.where(
        out["count"] > 1,
        stats.t.ppf(0.975, np.maximum(out["count"] - 1, 1))
        * out["std"].fillna(0.0)
        / np.sqrt(out["count"]),
        0.0,
    )
    out["lo"], out["hi"] = out["mean"] - half, out["mean"] + half
    if bounds is not None:
        out["lo"] = out["lo"].clip(*bounds)
        out["hi"] = out["hi"].clip(*bounds)
    return out


# -- LaTeX ----------------------------------------------------------------------------------------


def tex(text: str) -> str:
    """Escape the characters that appear in our own labels. Not a general LaTeX escaper."""
    for char in ("&", "%", "#", "_"):
        text = text.replace(char, "\\" + char)
    return text


def latex_table(
    frame: pd.DataFrame,
    caption: str,
    label: str,
    *,
    wide: bool = False,
    column_format: str | None = None,
) -> str:
    """A booktabs table, ready to ``\\input``. pandas already ships the emitter.

    Nothing is escaped on the way out: the frames handed here carry deliberate maths
    (``$\\pm$``, ``$\\Delta$``), and label text goes through ``tex`` when it is built.
    """
    body = (
        frame.style.hide(axis="index")
        .format(na_rep="--", precision=3)
        .to_latex(hrules=True, column_format=column_format or "l" + "r" * (frame.shape[1] - 1))
    )
    environment = "table*" if wide else "table"
    return (
        f"\\begin{{{environment}}}[t]\n\\centering\n\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n{body}\\end{{{environment}}}\n"
    )
