"""Live Solara dashboard to visualize field propagation, graph connectivity, and swarm learning.

Run with: ``uv run solara run src/swarm_rl/viz/app.py``.
Provides interactive controls for the paper's scenarios, baselines, rewards, and goal drift.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import solara
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from mesa.visualization import Slider
from mesa.visualization.solara_viz import (
    ComponentsView,
    ModelController,
    ModelCreator,
    ShowSteps,
)
from mesa.visualization.utils import update_counter

from swarm_rl.config import Config
from swarm_rl.metrics import NEAR_GOAL_REGION_FACTOR, connectivity
from swarm_rl.rl.discrete_actions import ACTION_NAMES
from swarm_rl.rl.q_learning import TabularQLearner
from swarm_rl.simulation import SwarmModel
from swarm_rl.viz.style import (
    AXIS,
    CATEGORICAL,
    CONTROL,
    GRID,
    INK,
    INK_SOFT,
    MUTED,
    NEGATIVE,
    POSITIVE,
    RADIUS_RAMP,
    SURFACE,
    strip,
)

SQRT2 = float(np.sqrt(2.0))
CONFIGS = Path(__file__).resolve().parents[3] / "configs"

FIELD_CMAP = LinearSegmentedColormap.from_list("field_motion", RADIUS_RAMP)
"""Green near the goal to dark purple far from it, matching the README animations."""

Q_CMAP = LinearSegmentedColormap.from_list("q_diverging", (NEGATIVE, SURFACE, POSITIVE))
"""Diverging ramp in the paper's palette: coral for negative Q, white at zero, blue for positive."""

MAX_Q_ROWS = 16
"""Maximum number of discretised states shown in the Q-table heatmap."""

SELF_LOCALIZED_BINS = 10
"""Position discretisation bins B = 10 used by the paper's self-localized baseline (Table I)."""

SCALE_ANCHOR_FRACTION = 0.08
"""Corner inset (as a fraction of arena side) for the communication-radius scale circle."""

DARK_CELL_THRESHOLD = 0.6
"""Fraction of the colour-scale limit above which heatmap labels switch to white ink."""

BINARY_ZERO_CEILING = 0.5
"""Upper edge below which a [-1, 1] bin represents 0 rather than 1 for binary sensor features."""

PLAY_INTERVAL_MS = 1
"""Pause between play iterations; kept minimal because rendering already paces playback."""

MAX_PLAY_INTERVAL_MS = 500
PLAY_INTERVAL_SLIDER_STEP_MS = 10
"""Play-interval slider range and step, as in Mesa's ``SolaraViz``."""

RENDER_INTERVAL_STEPS = 9
"""Model steps per redraw: one redraw costs about ten steps, so batching keeps play responsive.

Odd so it lands on the render-interval slider grid (min 1, step 2).
"""

MAX_RENDER_INTERVAL_STEPS = 100
RENDER_INTERVAL_SLIDER_STEP = 2
"""Render-interval slider range and step, as in Mesa's ``SolaraViz``."""

BINARY_FEATURES: dict[str, str] = {
    "senses_goal": "goal",
    "senses_obstacle": "obst",
    "field_connected": "conn",
}
SHORT_FEATURES: dict[str, str] = {
    "pos_x": "x",
    "pos_y": "y",
    "field_distance": "d",
    "field_delta": "dd",
    "field_local_variation": "var",
    "descent_dx": "hx",
    "descent_dy": "hy",
}


def _scenarios() -> list[str]:
    """Every config file the dashboard can actually load.

    ``configs/`` also holds ``campaign.yaml``, which is an experiment *design* rather than a
    scenario, so the dropdown asks each file whether it validates instead of assuming it does.
    """
    usable = []
    for path in sorted(CONFIGS.glob("*.yaml")):
        try:
            Config.from_yaml(path)
        except Exception:  # whatever will not load is simply not a scenario
            continue
        usable.append(path.stem)
    return usable


SCENARIOS = _scenarios()


def _tuned(**controls: float) -> dict[str, float]:
    """Keep only the sliders the user actually moved; a negative one means "ask the scenario".

    Sliders have to carry *some* value, and a fixed default would silently overwrite what the
    scenario file says -- picking ``obstacles`` would give 40 agents instead of the 150 written
    in it. Their floor is below zero, and there it is not an override at all.
    """
    return {name: value for name, value in controls.items() if value >= 0}


class DashboardModel(SwarmModel):
    """``SwarmModel`` with plain keyword arguments, which is what Solara can bind controls to.

    ``SwarmModel`` itself takes a single ``Config`` object; Mesa's model controls need individually
    addressable parameters, so this subclass translates the handful worth tuning live.
    """

    def __init__(
        self,
        # Not ``scenario``: Mesa reserves that name on a Model and injects its own Scenario object.
        scenario_file: str = "default",
        agents: int = -1,
        communication_radius: float = -1.0,
        goal_sensing_radius: float = -1.0,
        obstacle_sensing_radius: float = -1.0,
        algorithm: str = "tabular",
        reward_kind: str = "delta",
        parameter_sharing: bool = False,
        include_position: bool = False,
        goal_drift_after: int = -1,
        goal_drift_speed: float = 0.05,
        eps_init: float = 1.0,
        eps_end: float = 0.05,
        tabular_lr: float = 0.1,
        seed: int = 42,
    ) -> None:
        base = Config.from_yaml(CONFIGS / f"{scenario_file}.yaml")
        simulation = _tuned(
            agents=int(agents),
            communication_radius=float(communication_radius),
            goal_sensing_radius=float(goal_sensing_radius),
            obstacle_sensing_radius=float(obstacle_sensing_radius),
        )
        if goal_drift_after >= 0:
            # One slider, fixed diagonal heading: the goal starts in the top-right corner,
            # so drifting back toward the middle is what the swarm has to track.
            simulation["goal_drift_after"] = int(goal_drift_after)
            simulation["goal_drift_velocity"] = (
                -float(goal_drift_speed) / SQRT2,
                -float(goal_drift_speed) / SQRT2,
            )
        bins = (
            max(base.rl.tabular_bins, SELF_LOCALIZED_BINS)
            if include_position
            else base.rl.tabular_bins
        )
        config = base.with_overrides(
            seed=int(seed),
            simulation=simulation,
            observation={
                "goal_only": True,
                "include_position": bool(include_position),
            },
            reward={"kind": reward_kind},
            rl={
                "algorithm": algorithm,
                "parameter_sharing": bool(parameter_sharing),
                "tabular_bins": bins,
                "eps_init": float(eps_init),
                # An end above the start makes the annealing decrement negative, and epsilon then
                # grows without bound instead of decaying.
                "eps_end": min(float(eps_end), float(eps_init)),
                "tabular_lr": float(tabular_lr),
            },
            logging={"log_every": 1},
        )
        super().__init__(config)
        self.initial_goal: np.ndarray = self.environment.goal.copy()


def _current_adjacency(model: SwarmModel, positions: np.ndarray) -> np.ndarray:
    """Active communication graph G_t, computed without mutating model state at step 0."""
    if model.steps > 0:
        return model._adjacency
    deltas = positions[:, None, :] - positions[None, :, :]
    distances = np.linalg.norm(deltas, axis=-1)
    adjacency = distances <= model.environment.communication_radius
    adjacency &= ~model.environment.occluded_links(positions)
    np.fill_diagonal(adjacency, False)
    return adjacency


def _style_axis(axis: object, *, grid: bool = True) -> None:
    """Apply the paper's axis chrome to a Matplotlib Axes without touching global rcParams."""
    strip(axis)  # type: ignore[arg-type]
    axis.set_facecolor(SURFACE)  # type: ignore[attr-defined]
    axis.grid(grid, color=GRID, linewidth=0.4, linestyle="-")  # type: ignore[attr-defined]
    axis.set_axisbelow(True)  # type: ignore[attr-defined]
    axis.tick_params(labelsize=8, colors=INK_SOFT)  # type: ignore[attr-defined]


def render_swarm_space(model: SwarmModel) -> Figure:
    """Build the arena figure: communication graph G_t, obstacles, goal regions, and field d_i."""
    figure = Figure(figsize=(5.6, 5.3), layout="constrained", facecolor=SURFACE)
    axis = figure.subplots()
    axis.set_facecolor(SURFACE)
    environment = model.environment

    positions = np.array([agent.position for agent in model.swarm], dtype=np.float64)
    estimates = np.array(
        [agent.field.distance if agent.field else np.inf for agent in model.swarm],
        dtype=np.float64,
    )
    sources = np.array(
        [
            bool(agent.field.is_source) if agent.field is not None else agent.senses_goal()
            for agent in model.swarm
        ],
        dtype=bool,
    )
    obstructed = np.array(
        [
            bool(agent.field.is_obstructed) if agent.field is not None else agent.senses_obstacle()
            for agent in model.swarm
        ],
        dtype=bool,
    )
    adjacency = _current_adjacency(model, positions)

    reach = environment.obstacle_sensing_radius
    for x_min, y_min, x_max, y_max in environment.obstacles:
        # Euclidean proximity zone (Minkowski sum with a disc of radius rho_b) where blocked_by
        # branches agents out of the field and assigns the disconnection penalty.
        if reach > 0:
            axis.add_patch(
                FancyBboxPatch(
                    (x_min, y_min),
                    x_max - x_min,
                    y_max - y_min,
                    boxstyle=f"round,pad={reach},rounding_size={reach}",
                    facecolor=NEGATIVE,
                    alpha=0.10,
                    edgecolor=NEGATIVE,
                    linestyle=":",
                    linewidth=0.7,
                    zorder=0,
                )
            )
        axis.add_patch(
            Rectangle(
                (x_min, y_min),
                x_max - x_min,
                y_max - y_min,
                facecolor="#dedcd3",
                edgecolor=AXIS,
                linewidth=0.7,
                zorder=1,
            )
        )

    edges = np.argwhere(np.triu(adjacency))
    if edges.size:
        axis.add_collection(
            LineCollection(
                positions[edges],
                colors=GRID,
                linewidths=0.45,
                alpha=0.75,
                zorder=1.5,
            )
        )

    near_radius = NEAR_GOAL_REGION_FACTOR * environment.goal_region_radius
    axis.add_patch(
        Circle(
            environment.goal,
            near_radius,
            facecolor="none",
            edgecolor=POSITIVE,
            linestyle="--",
            linewidth=0.8,
            alpha=0.65,
            label=f"near-goal F ({near_radius:.0f} m)",
            zorder=2,
        )
    )
    axis.add_patch(
        Circle(
            environment.goal,
            environment.goal_sensing_radius,
            facecolor=NEGATIVE,
            alpha=0.06,
            edgecolor=NEGATIVE,
            linestyle=":",
            linewidth=0.9,
            label=f"goal sensing ({environment.goal_sensing_radius:.0f} m)",
            zorder=2,
        )
    )

    initial_goal = getattr(model, "initial_goal", environment.goal)
    if not np.allclose(initial_goal, environment.goal):
        axis.plot(
            [initial_goal[0], environment.goal[0]],
            [initial_goal[1], environment.goal[1]],
            color=NEGATIVE,
            linestyle="--",
            linewidth=0.9,
            alpha=0.6,
            zorder=4,
        )
        axis.scatter(
            *initial_goal,
            marker="*",
            s=110,
            color=NEGATIVE,
            alpha=0.30,
            zorder=4,
        )

    finite = estimates[np.isfinite(estimates)]
    # Keep the colour scale anchored to the arena size so agents near the goal stay green
    # rather than turning dark purple once the whole swarm has gathered within a few metres.
    vmax = max(float(finite.max()) if finite.size else 0.0, environment.width)
    reached = np.isfinite(estimates)

    if (~reached & ~obstructed).any():
        axis.scatter(
            positions[~reached & ~obstructed, 0],
            positions[~reached & ~obstructed, 1],
            s=24,
            color=CONTROL,
            lw=0,
            label="unreached (d = inf)",
            zorder=3,
        )
    scatter = None
    if reached.any():
        scatter = axis.scatter(
            positions[reached, 0],
            positions[reached, 1],
            c=estimates[reached],
            cmap=FIELD_CMAP,
            vmin=0.0,
            vmax=max(vmax, 1e-6),
            s=28,
            lw=0,
            zorder=3.5,
        )
    if obstructed.any():
        axis.scatter(
            positions[obstructed, 0],
            positions[obstructed, 1],
            s=42,
            marker="x",
            color=INK_SOFT,
            linewidths=1.2,
            label="branched out (obstacle)",
            zorder=4,
        )
    if sources.any():
        axis.scatter(
            positions[sources, 0],
            positions[sources, 1],
            s=85,
            facecolors="none",
            edgecolors=NEGATIVE,
            linewidths=1.5,
            label="source (senses goal)",
            zorder=4.5,
        )
    axis.scatter(
        *environment.goal,
        marker="*",
        s=250,
        color=NEGATIVE,
        edgecolors="white",
        linewidths=0.8,
        label="goal",
        zorder=6,
    )

    # Communication radius r drawn to scale in the bottom-left corner, as in the paper's arenas.
    radius = environment.communication_radius
    anchor = np.array(
        [
            SCALE_ANCHOR_FRACTION * environment.width + radius,
            SCALE_ANCHOR_FRACTION * environment.height + radius,
        ]
    )
    if anchor[0] + radius < environment.width and anchor[1] + radius < environment.height:
        axis.add_patch(
            Circle(
                anchor,
                radius,
                facecolor="none",
                edgecolor=INK_SOFT,
                linewidth=0.7,
                alpha=0.55,
                zorder=5,
            )
        )
        axis.plot(
            [anchor[0], anchor[0] + radius],
            [anchor[1], anchor[1]],
            color=INK_SOFT,
            linewidth=0.7,
            alpha=0.55,
            zorder=5,
        )
        axis.text(
            anchor[0] + radius / 2.0,
            anchor[1] + 1.2,
            f"r={radius:.0f}",
            fontsize=6.5,
            color=INK_SOFT,
            ha="center",
            va="bottom",
            zorder=5,
        )

    axis.set_xlim(0, environment.width)
    axis.set_ylim(0, environment.height)
    axis.set_aspect("equal")
    for side in axis.spines.values():
        side.set_color(AXIS)
        side.set_linewidth(0.6)

    n_agents = max(len(model.swarm), 1)
    true_distances = np.array([environment.true_distance(p) for p in positions])
    near_fraction = float((true_distances <= near_radius).mean())
    coverage = float(reached.mean())
    axis.set_title(
        f"step {model.steps}  |  F {near_fraction:.0%}  |  "
        f"coverage {coverage:.0%}  |  "
        f"sources {int(sources.sum())}/{n_agents}  |  "
        f"blocked {int(obstructed.sum())}",
        fontsize=9.5,
        color=INK,
        loc="left",
    )
    axis.tick_params(labelsize=8, colors=INK_SOFT)
    axis.legend(loc="upper left", fontsize=7, framealpha=0.88, borderpad=0.35)
    if scatter is not None:
        bar = figure.colorbar(scatter, ax=axis, shrink=0.84)
        bar.set_label("Phyelds potential d_i (m)", fontsize=8, color=INK)
        bar.ax.tick_params(labelsize=7, colors=INK_SOFT)
    return figure


@solara.component
def SwarmSpace(model: SwarmModel) -> None:
    """Positions coloured by the distributed distance estimate, with sources and links."""
    update_counter.get()

    positions = np.array([agent.position for agent in model.swarm], dtype=np.float64)
    adjacency = _current_adjacency(model, positions)
    components, mean_degree = connectivity(adjacency)
    sim = model.config.simulation
    solara.Markdown(
        f"**N** = {len(model.swarm)} &nbsp;|&nbsp; "
        f"**r** = {sim.communication_radius:.0f} m &nbsp;|&nbsp; "
        f"**mean degree** = {mean_degree:.1f} &nbsp;|&nbsp; "
        f"**components** = {components} &nbsp;|&nbsp; "
        f"**at border** = {model.last_metrics.get('boundary_pinned', 0.0):.0%}"
    )
    solara.FigureMatplotlib(render_swarm_space(model), format="png")


def _mark_drift(axis: object, drift_after: int, *, label: bool = False) -> None:
    """Draw the vertical goal-drift onset line when the scenario drifts."""
    if drift_after <= 0:
        return
    axis.axvline(drift_after, color=MUTED, linestyle="--", linewidth=0.8, zorder=1)  # type: ignore[attr-defined]
    if label:
        axis.annotate(  # type: ignore[attr-defined]
            f"drift (t={drift_after})",
            xy=(drift_after, 1.02),
            xytext=(3, -1),
            textcoords="offset points",
            fontsize=7,
            color=INK_SOFT,
            va="top",
        )


def render_field_metrics(model: SwarmModel) -> Figure:
    """Three aligned traces matching the paper's evaluation: reach/F, distance D vs d_i, reward."""
    figure = Figure(figsize=(5.6, 5.3), layout="constrained", facecolor=SURFACE)
    axes = figure.subplots(3, 1, sharex=True)
    frame = model.datacollector.get_model_vars_dataframe()
    n_agents = float(max(len(model.swarm), 1))
    drift_after = int(model.config.simulation.goal_drift_after)

    # Panel 0: Fractions in [0, 1] -- near-goal fraction F, field coverage, and source fraction.
    ax_reach = axes[0]
    _style_axis(ax_reach)
    if len(frame):
        if "agents_near_goal" in frame and frame["agents_near_goal"].notna().any():
            near = frame["agents_near_goal"].dropna() / n_agents
            ax_reach.plot(
                near.index,
                near.to_numpy(),
                color=CATEGORICAL[0],
                linewidth=1.5,
                label="near-goal fraction F",
            )
        if "field_coverage" in frame and frame["field_coverage"].notna().any():
            cov = frame["field_coverage"].dropna()
            ax_reach.plot(
                cov.index,
                cov.to_numpy(),
                color=CATEGORICAL[2],
                linestyle="--",
                linewidth=1.3,
                label="field coverage (d_i < inf)",
            )
        if "n_sources" in frame and frame["n_sources"].notna().any():
            src = frame["n_sources"].dropna() / n_agents
            ax_reach.plot(
                src.index,
                src.to_numpy(),
                color=NEGATIVE,
                linestyle=":",
                linewidth=1.2,
                label="sources (sense goal)",
            )
        ax_reach.legend(fontsize=7, loc="upper left", frameon=True, framealpha=0.85, borderpad=0.3)
    ax_reach.set_ylim(-0.04, 1.05)
    ax_reach.set_ylabel("fraction", fontsize=8, color=INK)
    ax_reach.set_title("Goal arrival F & field reach", fontsize=9, color=INK, loc="left")
    _mark_drift(ax_reach, drift_after, label=True)

    # Panel 1: Ground-truth distance D vs Phyelds distributed potential d_i.
    ax_dist = axes[1]
    _style_axis(ax_dist)
    if len(frame):
        for column, label, colour, style in (
            ("true_distance_mean", "true distance D", CATEGORICAL[0], "-"),
            ("field_estimate_mean", "Phyelds potential d_i", CATEGORICAL[1], "--"),
            ("field_estimate_error", "|d_i - D| error", MUTED, ":"),
        ):
            if column in frame and frame[column].notna().any():
                values = frame[column].dropna()
                ax_dist.plot(
                    values.index,
                    values.to_numpy(),
                    color=colour,
                    linestyle=style,
                    linewidth=1.4 if style != ":" else 1.1,
                    label=label,
                )
        ax_dist.legend(fontsize=7, loc="upper right", frameon=True, framealpha=0.85, borderpad=0.3)
    ax_dist.set_ylabel("meters", fontsize=8, color=INK)
    ax_dist.set_title(
        "Distance to goal: ground truth vs. Phyelds potential",
        fontsize=9,
        color=INK,
        loc="left",
    )
    _mark_drift(ax_dist, drift_after)

    # Panel 2: Collective reward r_i(t) delivered to the learners.
    ax_rew = axes[2]
    _style_axis(ax_rew)
    ax_rew.axhline(0.0, color=AXIS, linestyle=":", linewidth=0.8)
    if len(frame) and "reward_mean" in frame and frame["reward_mean"].notna().any():
        mean_rew = frame["reward_mean"].dropna()
        if "reward_min" in frame and "reward_max" in frame:
            lo = frame["reward_min"].reindex(mean_rew.index).dropna()
            hi = frame["reward_max"].reindex(mean_rew.index).dropna()
            if len(lo) == len(mean_rew) and len(hi) == len(mean_rew):
                ax_rew.fill_between(
                    mean_rew.index,
                    lo.to_numpy(),
                    hi.to_numpy(),
                    color=CATEGORICAL[6],
                    alpha=0.12,
                    lw=0,
                    label="min..max range",
                )
        ax_rew.plot(
            mean_rew.index,
            mean_rew.to_numpy(),
            color=CATEGORICAL[6],
            linewidth=1.4,
            label="mean reward r_i",
        )
        ax_rew.legend(fontsize=7, loc="lower right", frameon=True, framealpha=0.85, borderpad=0.3)
    ax_rew.set_ylim(-1.08, 1.08)
    ax_rew.set_ylabel("reward", fontsize=8, color=INK)
    ax_rew.set_xlabel("simulation step", fontsize=8.5, color=INK)
    ax_rew.set_title(
        f"Reward delivered to learners ({model.config.reward.kind})",
        fontsize=9,
        color=INK,
        loc="left",
    )
    _mark_drift(ax_rew, drift_after)
    return figure


@solara.component
def FieldMetrics(model: SwarmModel) -> None:
    """The three evaluation traces in one figure, aligned on simulation step."""
    update_counter.get()
    solara.FigureMatplotlib(render_field_metrics(model), format="png")


def _greedy_action_shares(learners: list[TabularQLearner], rows: np.ndarray) -> np.ndarray:
    """Fraction of learners whose greedy policy picks each action in each state row."""
    shares = np.zeros((len(rows), len(ACTION_NAMES)), dtype=np.float64)
    for learner in learners:
        sub = learner.q_table[rows]
        best_mask = sub == sub.max(axis=1, keepdims=True)
        # Ties split probability mass evenly across tied greedy actions, matching act().
        shares += best_mask / np.maximum(best_mask.sum(axis=1, keepdims=True), 1)
    return shares / max(len(learners), 1)


def render_mean_q_table(model: SwarmModel) -> Figure | None:
    """Build the Q-table heatmap with per-state visit share and greedy action distribution."""
    learners = [
        agent.learner for agent in model.swarm if isinstance(agent.learner, TabularQLearner)
    ]
    if not learners:
        return None

    table = np.mean([learner.q_table for learner in learners], axis=0)
    total_visits = np.sum([learner.visits for learner in learners], axis=0)
    visited = np.flatnonzero((total_visits > 0) | (np.abs(table).sum(axis=1) > 0))
    if visited.size == 0:
        return None

    if visited.size <= MAX_Q_ROWS:
        # Keep rows in canonical state order so they never swap places while watching live.
        rows = np.sort(visited)
    else:
        top = visited[np.argsort(-total_visits[visited])[:MAX_Q_ROWS]]
        rows = np.sort(top)

    shown = table[rows]
    shares = _greedy_action_shares(learners, rows)
    visit_total = max(int(total_visits.sum()), 1)

    figure = Figure(figsize=(5.6, 0.42 * len(rows) + 1.8), layout="constrained", facecolor=SURFACE)
    axis = figure.subplots()
    limit = max(float(np.abs(shown).max()), 1e-6)
    image = axis.imshow(shown, cmap=Q_CMAP, vmin=-limit, vmax=limit, aspect="auto")

    for row in range(shown.shape[0]):
        best = int(shown[row].argmax())
        for column in range(shown.shape[1]):
            value = float(shown[row, column])
            share = float(shares[row, column])
            text_colour = "white" if abs(value) > DARK_CELL_THRESHOLD * limit else INK
            axis.text(
                column,
                row,
                f"{value:+.2f}\n({share:.0%})",
                ha="center",
                va="center",
                fontsize=7,
                color=text_colour,
                fontweight="bold" if column == best else "normal",
            )

    y_labels = [
        f"{_state_label(learners[0], model.features, int(idx))}  "
        f"({total_visits[idx] / visit_total:.0%})"
        for idx in rows
    ]
    axis.set_xticks(range(len(ACTION_NAMES)), ACTION_NAMES, fontsize=7.5, color=INK)
    axis.set_yticks(range(len(rows)), y_labels, fontsize=7.5, color=INK)
    for side in axis.spines.values():
        side.set_color(AXIS)
        side.set_linewidth(0.6)

    regime = (
        "shared Q-table (CTDE)"
        if model.config.rl.parameter_sharing
        else (f"{len(learners)} independent learners")
    )
    axis.set_title(
        f"Mean Q & greedy share ({regime})  |  {visited.size} states visited",
        fontsize=9,
        color=INK,
        loc="left",
    )
    bar = figure.colorbar(image, ax=axis, shrink=0.85)
    bar.set_label("mean Q(o, a)", fontsize=8, color=INK)
    bar.ax.tick_params(labelsize=7, colors=INK_SOFT)
    return figure


@solara.component
def MeanQTable(model: SwarmModel) -> None:
    """The swarm's Q table, averaged over learners with greedy action shares (tabular only)."""
    update_counter.get()

    learners = [
        agent.learner for agent in model.swarm if isinstance(agent.learner, TabularQLearner)
    ]
    if not learners:
        solara.Markdown("*The Q-table view is only defined for the tabular learner.*")
        return
    figure = render_mean_q_table(model)
    if figure is None:
        solara.Markdown("*No state visited yet -- step or play the simulation.*")
        return
    solara.FigureMatplotlib(figure, format="png")


def render_learning_trace(model: SwarmModel) -> Figure:
    """Build two aligned traces: TD error / exploration, and communication graph connectivity."""
    figure = Figure(figsize=(5.6, 4.2), layout="constrained", facecolor=SURFACE)
    ax_learn, ax_graph = figure.subplots(2, 1, sharex=True)
    frame = model.datacollector.get_model_vars_dataframe()
    drift_after = int(model.config.simulation.goal_drift_after)

    # Top panel: TD error / losses (left axis) and exploration epsilon_t (right axis).
    _style_axis(ax_learn)
    ax_eps = ax_learn.twinx()
    strip(ax_eps, left=False)
    ax_eps.spines["right"].set_visible(True)
    ax_eps.spines["right"].set_color(AXIS)
    ax_eps.spines["right"].set_linewidth(0.6)
    ax_eps.tick_params(labelsize=8, colors=CATEGORICAL[1])
    ax_eps.set_ylim(-0.04, 1.05)
    ax_eps.set_ylabel("epsilon / sigma", fontsize=8, color=CATEGORICAL[1])

    handles = []
    if len(frame):
        for column, label, colour in (
            ("loss_q", "|TD error|", CATEGORICAL[0]),
            ("loss_qvalue", "critic loss", CATEGORICAL[0]),
            ("loss_actor", "actor loss", CATEGORICAL[4]),
        ):
            if column in frame and frame[column].notna().any():
                values = frame[column].dropna()
                (line,) = ax_learn.plot(
                    values.index, values.to_numpy(), label=label, linewidth=1.4, color=colour
                )
                handles.append(line)
        if "exploration" in frame and frame["exploration"].notna().any():
            eps_series = frame["exploration"].dropna()
            (line,) = ax_eps.plot(
                eps_series.index,
                eps_series.to_numpy(),
                label="exploration (eps)",
                linewidth=1.3,
                linestyle="--",
                color=CATEGORICAL[1],
            )
            handles.append(line)
    if handles:
        ax_learn.legend(
            handles=handles,
            labels=[h.get_label() for h in handles],
            fontsize=7,
            loc="upper right",
            frameon=True,
            framealpha=0.85,
            borderpad=0.3,
        )
    ax_learn.set_ylabel("TD error / loss", fontsize=8, color=INK)
    ax_learn.set_title("Learning error & exploration schedule", fontsize=9, color=INK, loc="left")
    _mark_drift(ax_learn, drift_after)

    # Bottom panel: Communication graph G_t connectivity (mean degree and connected components).
    _style_axis(ax_graph)
    ax_comp = ax_graph.twinx()
    strip(ax_comp, left=False)
    ax_comp.spines["right"].set_visible(True)
    ax_comp.spines["right"].set_color(AXIS)
    ax_comp.spines["right"].set_linewidth(0.6)
    ax_comp.tick_params(labelsize=8, colors=NEGATIVE)
    ax_comp.set_ylabel("components", fontsize=8, color=NEGATIVE)

    graph_handles = []
    if len(frame):
        if "mean_degree" in frame and frame["mean_degree"].notna().any():
            deg = frame["mean_degree"].dropna()
            (line,) = ax_graph.plot(
                deg.index,
                deg.to_numpy(),
                color=CATEGORICAL[2],
                linewidth=1.4,
                label="mean degree",
            )
            graph_handles.append(line)
        if "connected_components" in frame and frame["connected_components"].notna().any():
            comp = frame["connected_components"].dropna()
            (line,) = ax_comp.plot(
                comp.index,
                comp.to_numpy(),
                color=NEGATIVE,
                linestyle=":",
                linewidth=1.3,
                label="connected components",
            )
            graph_handles.append(line)
    if graph_handles:
        ax_graph.legend(
            handles=graph_handles,
            labels=[h.get_label() for h in graph_handles],
            fontsize=7,
            loc="upper left",
            frameon=True,
            framealpha=0.85,
            borderpad=0.3,
        )
    ax_graph.set_ylabel("neighbors", fontsize=8, color=INK)
    ax_graph.set_xlabel("simulation step", fontsize=8.5, color=INK)
    ax_graph.set_title(
        "Communication graph G_t: mean degree & connected components",
        fontsize=9,
        color=INK,
        loc="left",
    )
    _mark_drift(ax_graph, drift_after)
    return figure


@solara.component
def LearningTrace(model: SwarmModel) -> None:
    """Learning hyperparameters, TD error, exploration schedule, and graph connectivity."""
    update_counter.get()

    rl = model.config.rl
    eps_values = [getattr(agent.learner, "_eps", np.nan) for agent in model.swarm]
    epsilon = float(np.nanmean(eps_values)) if np.isfinite(eps_values).any() else float("nan")
    regime = "CTDE shared" if rl.parameter_sharing else "DTDE independent"
    solara.Markdown(
        f"**regime** {regime} &nbsp;|&nbsp; "
        f"**learner** `{rl.algorithm}` &nbsp;|&nbsp; "
        f"**alpha** {rl.tabular_lr:.2f} &nbsp;|&nbsp; "
        f"**epsilon** {epsilon:.3f} ({rl.eps_init:.2f} -> {rl.eps_end:.2f} "
        f"in {rl.annealing_num_steps} steps) &nbsp;|&nbsp; "
        f"**gamma** {rl.gamma:.2f}"
    )
    solara.FigureMatplotlib(render_learning_trace(model), format="png")


def _state_label(learner: TabularQLearner, features: tuple[str, ...], state: int) -> str:
    """Undo ``_state_index`` into human-readable sensor flags and feature intervals."""
    parts = []
    for position in reversed(learner.feature_indices):
        state, bin_index = divmod(state, learner.bins)
        name = features[position]
        low = -1.0 + 2.0 * bin_index / learner.bins
        high = low + 2.0 / learner.bins
        if name in BINARY_FEATURES:
            bit = 1 if high > BINARY_ZERO_CEILING else 0
            parts.append(f"{BINARY_FEATURES[name]}={bit}")
        else:
            short = SHORT_FEATURES.get(name, name)
            parts.append(f"{short}[{low:+.1f},{high:+.1f}]")
    return ", ".join(reversed(parts))


model_params = {
    "scenario_file": {
        "type": "Select",
        "label": "Scenario (sliders at -1 follow file)",
        "value": "default",
        "values": SCENARIOS,
    },
    # Every slider below sits at -1 by default, which is "use the scenario file". Move one and
    # it becomes an override; press Reset and the model is rebuilt from the file plus whatever
    # you moved. Labels stay short so they fit on one line next to the slider.
    "agents": Slider("Agents N (-1 = auto)", value=-1, min=-1, max=600, step=10),
    "communication_radius": Slider(
        "Comm. radius r (-1 = auto)", value=-1.0, min=-1.0, max=30.0, step=1.0, dtype=float
    ),
    "goal_sensing_radius": Slider(
        "Goal radius rho_g (-1 = auto)", value=-1.0, min=-1.0, max=40.0, step=1.0, dtype=float
    ),
    "obstacle_sensing_radius": Slider(
        "Obstacle radius rho_b (-1 = auto)", value=-1.0, min=-1.0, max=15.0, step=1.0, dtype=float
    ),
    "algorithm": {
        "type": "Select",
        "label": "Learner",
        "value": "tabular",
        "values": ["tabular", "random", "dqn", "gnn_dqn", "td3"],
    },
    "reward_kind": {
        "type": "Select",
        "label": "Reward (delta = collective, local_goal = baseline)",
        "value": "delta",
        "values": ["delta", "local_goal", "neg_distance"],
    },
    "parameter_sharing": {
        "type": "Checkbox",
        "label": "Shared Q-table (CTDE baseline)",
        "value": False,
    },
    "include_position": {
        "type": "Checkbox",
        "label": "Self-localized (own position baseline)",
        "value": False,
    },
    # -1 keeps the scenario's own value here too; 0 pins the goal in place.
    "goal_drift_after": Slider(
        "Drift step t_d (-1 auto, 0 off)", value=-1, min=-1, max=1500, step=50
    ),
    "goal_drift_speed": Slider("Drift speed", value=0.05, min=0.0, max=0.5, step=0.05, dtype=float),
    "eps_init": Slider("Epsilon start", value=1.0, min=0.0, max=1.0, step=0.05, dtype=float),
    "eps_end": Slider("Epsilon floor", value=0.05, min=0.0, max=1.0, step=0.05, dtype=float),
    "tabular_lr": Slider(
        "Alpha (tabular step size)", value=0.1, min=0.01, max=1.0, step=0.01, dtype=float
    ),
    "seed": Slider("Seed", value=42, min=0, max=100, step=1),
}

COMPONENTS = [(SwarmSpace, 0), (FieldMetrics, 0), (MeanQTable, 1), (LearningTrace, 1)]
"""Dashboard figures and the tab (page index) each one is shown on."""


@solara.component
def Dashboard() -> None:
    """``SolaraViz`` without its "Use Threads" switch, so playback always runs unthreaded.

    Mesa's threaded play waits for a redraw signal without a timeout; pausing at that moment
    leaves the drawing thread blocked and the next play hangs behind it. The building blocks
    are Mesa's own, so stepping, reset, and parameter handling behave as in ``SolaraViz``.
    """
    model = solara.use_reactive(DashboardModel())
    model_parameters = solara.use_reactive({})
    play_interval = solara.use_reactive(PLAY_INTERVAL_MS)
    render_interval = solara.use_reactive(RENDER_INTERVAL_STEPS)

    with solara.AppBar():
        solara.AppBarTitle("Macroprogrammed Collective Rewards — Swarm RL")
        solara.lab.ThemeToggle()

    with solara.Sidebar(), solara.Column():
        with solara.Card("Controls"):
            solara.SliderInt(
                label="Play Interval (ms)",
                value=play_interval,
                min=PLAY_INTERVAL_MS,
                max=MAX_PLAY_INTERVAL_MS,
                step=PLAY_INTERVAL_SLIDER_STEP_MS,
            )
            solara.SliderInt(
                label="Render Interval (steps)",
                value=render_interval,
                min=1,
                max=MAX_RENDER_INTERVAL_STEPS,
                step=RENDER_INTERVAL_SLIDER_STEP,
            )
            ModelController(
                model,
                model_parameters=model_parameters,
                play_interval=play_interval,
                render_interval=render_interval,
                use_threads=False,
            )
        with solara.Card("Model Parameters"):
            ModelCreator(model, model_params, model_parameters=model_parameters)
        with solara.Card("Information"):
            ShowSteps(model.value)

    ComponentsView(COMPONENTS, model.value)


page = Dashboard()
