"""Live Solara dashboard to visualize field propagation and swarm learning.

Run with: ``uv run solara run src/swarm_rl/viz/app.py``.
Provides interactive controls for model parameters, algorithms, rewards, and goal drift.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import solara
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from mesa.visualization import Slider, SolaraViz
from mesa.visualization.utils import update_counter

from swarm_rl.config import Config
from swarm_rl.rl.discrete_actions import ACTION_NAMES
from swarm_rl.rl.q_learning import TabularQLearner
from swarm_rl.simulation import SwarmModel

SQRT2 = float(np.sqrt(2.0))
CONFIGS = Path(__file__).resolve().parents[3] / "configs"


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

    ``SwarmModel`` itself takes a single ``Config`` object; SolaraViz needs individually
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
        goal_drift_after: int = -1,
        goal_drift_speed: float = 0.05,
        eps_init: float = 1.0,
        eps_end: float = 0.05,
        tabular_lr: float = 0.1,
        seed: int = 42,
    ):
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
        config = Config.from_yaml(CONFIGS / f"{scenario_file}.yaml").with_overrides(
            seed=int(seed),
            simulation=simulation,
            # For now the dashboard runs one observation only: the agent's own two sensor bits,
            # goal and obstacle. No picker, so no scenario can quietly change what is on screen.
            observation={"goal_only": True},
            reward={"kind": reward_kind},
            rl={
                "algorithm": algorithm,
                "warmup_steps": 100,
                "eps_init": float(eps_init),
                # An end above the start makes the annealing decrement negative, and epsilon then
                # grows without bound instead of decaying.
                "eps_end": min(float(eps_end), float(eps_init)),
                "tabular_lr": float(tabular_lr),
            },
            logging={"log_every": 1},
        )
        super().__init__(config)


@solara.component
def SwarmSpace(model: SwarmModel) -> None:
    """Positions coloured by the distributed distance estimate, with sources circled."""
    # Subscribing to Mesa's redraw counter is what makes a custom component follow the
    # simulation; without it the panel renders once and then silently freezes at step 0.
    update_counter.get()

    # `layout="constrained"` is what keeps the title, colourbar and legend from being clipped
    # inside the fixed-size grid cell SolaraViz allocates.
    figure = Figure(figsize=(5.5, 5.2), layout="constrained")
    axis = figure.subplots()
    environment = model.environment

    positions = np.array([agent.position for agent in model.swarm])
    estimates = np.array([agent.field.distance if agent.field else np.inf for agent in model.swarm])
    sources = np.array([bool(agent.field and agent.field.is_source) for agent in model.swarm])
    obstructed = np.array(
        [bool(agent.field and agent.field.is_obstructed) for agent in model.swarm]
    )

    reach = environment.obstacle_sensing_radius
    for x_min, y_min, x_max, y_max in environment.obstacles:
        # The band an agent can feel the wall from, drawn around the wall itself.
        axis.add_patch(
            Rectangle(
                (x_min - reach, y_min - reach),
                x_max - x_min + 2 * reach,
                y_max - y_min + 2 * reach,
                facecolor="0.85",
                edgecolor="none",
                zorder=0,
            )
        )
        axis.add_patch(
            Rectangle(
                (x_min, y_min),
                x_max - x_min,
                y_max - y_min,
                facecolor="0.55",
                edgecolor="0.3",
                zorder=1,
            )
        )

    finite = estimates[np.isfinite(estimates)]
    vmax = float(finite.max()) if finite.size else 1.0
    # Agents the field has not reached yet are drawn grey, not at the end of the colour scale:
    # "no information" is a different state from "very far away".
    reached = np.isfinite(estimates)

    if (~reached & ~obstructed).any():
        axis.scatter(
            positions[~reached & ~obstructed, 0],
            positions[~reached & ~obstructed, 1],
            s=26,
            color="lightgrey",
            label="not reached by the field",
        )
    scatter = None
    if reached.any():
        scatter = axis.scatter(
            positions[reached, 0],
            positions[reached, 1],
            c=estimates[reached],
            cmap="viridis_r",
            vmin=0.0,
            vmax=max(vmax, 1e-6),
            s=30,
        )
    if obstructed.any():
        # Obstructed agents are unreached too, but for a different reason: they branched out of the
        # field themselves. Drawn apart so the two are not confused.
        axis.scatter(
            positions[obstructed, 0],
            positions[obstructed, 1],
            s=45,
            marker="x",
            color="0.25",
            linewidths=1.2,
            label="against an obstacle (branched out)",
        )
    if sources.any():
        axis.scatter(
            positions[sources, 0],
            positions[sources, 1],
            s=95,
            facecolors="none",
            edgecolors="red",
            linewidths=1.6,
            label="senses the goal (source)",
        )
    axis.scatter(*environment.goal, marker="*", s=300, color="crimson", label="goal", zorder=5)

    axis.set_xlim(0, environment.width)
    axis.set_ylim(0, environment.height)
    axis.set_aspect("equal")
    metrics = model.last_metrics
    axis.set_title(
        f"step {model.steps}  |  coverage {metrics.get('field_coverage', 0):.0%}  |  "
        f"sources {metrics.get('n_sources', 0):.0f}  |  "
        f"blocked {metrics.get('agents_obstructed', 0):.0f}  |  "
        f"at wall {metrics.get('boundary_pinned', 0):.0%}",
        fontsize=10,
    )
    axis.tick_params(labelsize=8)
    axis.legend(loc="upper left", fontsize=7, framealpha=0.85, borderpad=0.3)
    if scatter is not None:
        bar = figure.colorbar(scatter, ax=axis, shrink=0.85)
        bar.set_label("Phyelds distance estimate", fontsize=8)
        bar.ax.tick_params(labelsize=7)
    solara.FigureMatplotlib(figure, format="png")


PANELS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "Distance to goal",
        (
            ("true_distance_mean", "true (ground truth)"),
            ("field_estimate_mean", "Phyelds estimate"),
        ),
    ),
    (
        "Agents & sources",
        (("agents_near_goal", "near the goal"), ("n_sources", "sensing the goal")),
    ),
    ("Reward (from the field)", (("reward_mean", "mean reward"),)),
)


@solara.component
def FieldMetrics(model: SwarmModel) -> None:
    """The three metric traces in one figure, so they stay aligned with each other.

    Three separate plot components would each land in their own grid cell, which is what leaves
    the page ragged: SolaraViz spaces grid rows further apart than the cells are tall.
    """
    update_counter.get()

    figure = Figure(figsize=(5.5, 5.2), layout="constrained")
    axes = figure.subplots(len(PANELS), 1, sharex=True)
    frame = model.datacollector.get_model_vars_dataframe()

    for axis, (title, series) in zip(axes, PANELS, strict=True):
        for column, label in series:
            if column in frame and frame[column].notna().any():
                values = frame[column].dropna()
                axis.plot(values.index, values.to_numpy(), label=label, linewidth=1.3)
        axis.set_title(title, fontsize=9)
        axis.tick_params(labelsize=8)
        if len(frame):
            axis.legend(fontsize=7, loc="upper left", framealpha=0.85, borderpad=0.3)
    axes[-1].set_xlabel("simulation step", fontsize=9)
    solara.FigureMatplotlib(figure, format="png")


MAX_Q_ROWS = 16
"""How many states the Q panel shows; the 5-feature layouts have thousands of them."""


@solara.component
def MeanQTable(model: SwarmModel) -> None:
    """The swarm's Q table, averaged over the independent learners (tabular runs only)."""
    update_counter.get()

    learners = [
        agent.learner for agent in model.swarm if isinstance(agent.learner, TabularQLearner)
    ]
    if not learners:
        solara.Markdown("*The mean Q table is only defined for the tabular learner.*")
        return

    table = np.mean([learner.q_table for learner in learners], axis=0)
    # Untouched states are all-zero rows; showing them would bury the handful actually visited.
    visited = np.flatnonzero(np.abs(table).sum(axis=1) > 0)
    if visited.size == 0:
        solara.Markdown("*No state visited yet -- run a few steps.*")
        return
    rows = visited[np.argsort(-np.abs(table[visited]).max(axis=1))[:MAX_Q_ROWS]]
    shown = table[rows]

    figure = Figure(figsize=(5.5, 0.34 * len(rows) + 1.6), layout="constrained")
    axis = figure.subplots()
    limit = max(float(np.abs(shown).max()), 1e-6)
    image = axis.imshow(shown, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    for row in range(shown.shape[0]):
        best = int(shown[row].argmax())
        for column in range(shown.shape[1]):
            axis.text(
                column,
                row,
                f"{shown[row, column]:+.2f}",
                ha="center",
                va="center",
                fontsize=7,
                fontweight="bold" if column == best else "normal",
            )

    axis.set_xticks(range(len(ACTION_NAMES)), ACTION_NAMES, fontsize=7)
    axis.set_yticks(
        range(len(rows)),
        [_state_label(learners[0], model.features, index) for index in rows],
        fontsize=7,
    )
    axis.set_title(
        f"Mean Q over {len(learners)} learners  |  "
        f"{visited.size}/{table.shape[0]} states visited  |  greedy action in bold",
        fontsize=9,
    )
    bar = figure.colorbar(image, ax=axis, shrink=0.85)
    bar.ax.tick_params(labelsize=7)
    solara.FigureMatplotlib(figure, format="png")


@solara.component
def LearningTrace(model: SwarmModel) -> None:
    """What the Q values are being moved by: the step size, the noise, and the TD error."""
    update_counter.get()

    rl = model.config.rl
    epsilon = np.mean([getattr(agent.learner, "_eps", np.nan) for agent in model.swarm])
    solara.Markdown(
        f"**alpha** {rl.tabular_lr:.3f} (fixed) &nbsp;|&nbsp; "
        f"**epsilon** {epsilon:.3f} (from {rl.eps_init:.2f} down to {rl.eps_end:.2f} "
        f"over {rl.annealing_num_steps} steps) &nbsp;|&nbsp; **gamma** {rl.gamma:.2f}"
    )

    figure = Figure(figsize=(5.5, 2.6), layout="constrained")
    axis = figure.subplots()
    frame = model.datacollector.get_model_vars_dataframe()
    for column, label, colour in (
        ("exploration", "epsilon", "tab:orange"),
        ("loss_q", "|TD error|", "tab:blue"),
    ):
        if column in frame and frame[column].notna().any():
            values = frame[column].dropna()
            axis.plot(values.index, values.to_numpy(), label=label, linewidth=1.3, color=colour)
    axis.axhline(rl.tabular_lr, color="grey", linestyle=":", linewidth=1.0, label="alpha")
    axis.set_xlabel("simulation step", fontsize=9)
    axis.tick_params(labelsize=8)
    axis.legend(fontsize=7, loc="upper right", framealpha=0.85, borderpad=0.3)
    solara.FigureMatplotlib(figure, format="png")


def _state_label(learner: TabularQLearner, features: tuple[str, ...], state: int) -> str:
    """Undo ``_state_index``: back to the value interval each discretised feature falls in."""
    parts = []
    for position in reversed(learner.feature_indices):
        state, bin_index = divmod(state, learner.bins)
        low = -1.0 + 2.0 * bin_index / learner.bins
        parts.append(f"{features[position]}[{low:+.1f},{low + 2.0 / learner.bins:+.1f}]")
    return ", ".join(reversed(parts))


model_params = {
    "scenario_file": {
        "type": "Select",
        "label": "Scenario (sliders left at -1 follow it)",
        "value": "default",
        "values": SCENARIOS,
    },
    # Every slider below sits at -1 by default, which is "use the scenario file". Move one and
    # it becomes an override; press Reset and the model is rebuilt from the file plus whatever
    # you moved. Labels stay short so they fit on one line next to the slider.
    "agents": Slider("Agents (-1 = auto)", value=-1, min=-1, max=150, step=1),
    "communication_radius": Slider(
        "Comm. radius (-1 = auto)", value=-1.0, min=-1.0, max=30.0, step=1.0, dtype=float
    ),
    "goal_sensing_radius": Slider(
        "Goal radius (-1 = auto)", value=-1.0, min=-1.0, max=40.0, step=1.0, dtype=float
    ),
    "obstacle_sensing_radius": Slider(
        "Obstacle radius (-1 = auto)", value=-1.0, min=-1.0, max=15.0, step=1.0, dtype=float
    ),
    "algorithm": {
        "type": "Select",
        "label": "Learner",
        "value": "tabular",
        "values": ["tabular", "random", "dqn", "td3"],
    },
    "reward_kind": {
        "type": "Select",
        "label": "Reward",
        "value": "delta",
        "values": ["delta", "neg_distance"],
    },
    # -1 keeps the scenario's own value here too; 0 pins the goal in place.
    "goal_drift_after": Slider("Drift start (-1 auto, 0 off)", value=-1, min=-1, max=400, step=1),
    "goal_drift_speed": Slider("Drift speed", value=0.05, min=0.0, max=0.5, step=0.05, dtype=float),
    "eps_init": Slider("Epsilon start", value=1.0, min=0.0, max=1.0, step=0.05, dtype=float),
    "eps_end": Slider("Epsilon floor", value=0.05, min=0.0, max=1.0, step=0.05, dtype=float),
    "tabular_lr": Slider(
        "Alpha (tabular step size)", value=0.1, min=0.01, max=1.0, step=0.01, dtype=float
    ),
    "seed": Slider("Seed", value=42, min=0, max=100, step=1),
}

page = SolaraViz(
    DashboardModel(),
    components=[(SwarmSpace, 0), (FieldMetrics, 0), (MeanQTable, 1), (LearningTrace, 1)],
    model_params=model_params,
    name="Swarm RL on a Phyelds field",
)
