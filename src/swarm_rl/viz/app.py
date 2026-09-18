"""Live Solara dashboard to visualize field propagation and swarm learning.

Run with: ``uv run solara run src/swarm_rl/viz/app.py``.
Provides interactive controls for model parameters, algorithms, rewards, and goal drift.
"""

from __future__ import annotations

import numpy as np
import solara
from matplotlib.figure import Figure
from mesa.visualization import Slider, SolaraViz
from mesa.visualization.utils import update_counter

from swarm_rl.config import Config
from swarm_rl.simulation import SwarmModel

SQRT2 = float(np.sqrt(2.0))


class DashboardModel(SwarmModel):
    """``SwarmModel`` with plain keyword arguments, which is what Solara can bind controls to.

    ``SwarmModel`` itself takes a single ``Config`` object; SolaraViz needs individually
    addressable parameters, so this subclass translates the handful worth tuning live.
    """

    def __init__(
        self,
        agents: int = 40,
        communication_radius: float = 15.0,
        goal_sensing_radius: float = 12.0,
        algorithm: str = "tabular",
        reward_kind: str = "delta",
        field_distance: bool = True,
        descent_hint: bool = True,
        goal_only: bool = False,
        goal_drift_after: int = 0,
        goal_drift_speed: float = 0.05,
        seed: int = 42,
    ):
        config = Config().with_overrides(
            seed=int(seed),
            simulation={
                "agents": int(agents),
                "communication_radius": float(communication_radius),
                "goal_sensing_radius": float(goal_sensing_radius),
                "goal_drift_after": int(goal_drift_after),
                # One slider, fixed diagonal heading: the goal starts in the top-right corner,
                # so drifting back toward the middle is what the swarm has to track.
                "goal_drift_velocity": (-float(goal_drift_speed) / SQRT2,
                                        -float(goal_drift_speed) / SQRT2),
            },
            observation={
                "goal_only": bool(goal_only),
                "include_field_distance": bool(field_distance),
                "include_descent_hint": bool(descent_hint),
            },
            reward={"kind": reward_kind},
            rl={"algorithm": algorithm, "warmup_steps": 100},
            logging={"log_every": 1},
        )
        super().__init__(config)


@solara.component
def SwarmSpace(model: SwarmModel):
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
    estimates = np.array(
        [agent.field.distance if agent.field else np.inf for agent in model.swarm]
    )
    sources = np.array([bool(agent.field and agent.field.is_source) for agent in model.swarm])

    finite = estimates[np.isfinite(estimates)]
    vmax = float(finite.max()) if finite.size else 1.0
    # Agents the field has not reached yet are drawn grey, not at the end of the colour scale:
    # "no information" is a different state from "very far away".
    reached = np.isfinite(estimates)

    if (~reached).any():
        axis.scatter(positions[~reached, 0], positions[~reached, 1], s=26, color="lightgrey",
                     label="not reached by the field")
    scatter = None
    if reached.any():
        scatter = axis.scatter(positions[reached, 0], positions[reached, 1],
                               c=estimates[reached], cmap="viridis_r", vmin=0.0,
                               vmax=max(vmax, 1e-6), s=30)
    if sources.any():
        axis.scatter(positions[sources, 0], positions[sources, 1], s=95, facecolors="none",
                     edgecolors="red", linewidths=1.6, label="senses the goal (source)")
    axis.scatter(*environment.goal, marker="*", s=300, color="crimson", label="goal", zorder=5)

    axis.set_xlim(0, environment.width)
    axis.set_ylim(0, environment.height)
    axis.set_aspect("equal")
    metrics = model.last_metrics
    axis.set_title(
        f"step {model.steps}  |  coverage {metrics.get('field_coverage', 0):.0%}  |  "
        f"sources {metrics.get('n_sources', 0):.0f}  |  "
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
    ("Distance to goal", (("true_distance_mean", "true (ground truth)"),
                          ("field_estimate_mean", "Phyelds estimate"))),
    ("Agents & sources", (("agents_near_goal", "near the goal"),
                          ("n_sources", "sensing the goal"))),
    ("Reward (from the field)", (("reward_mean", "mean reward"),)),
)


@solara.component
def FieldMetrics(model: SwarmModel):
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


model_params = {
    "agents": Slider("Agents", value=40, min=10, max=150, step=10),
    "communication_radius": Slider("Communication radius", value=15.0, min=5.0, max=30.0,
                                   step=1.0, dtype=float),
    "goal_sensing_radius": Slider("Goal sensing radius", value=12.0, min=4.0, max=40.0,
                                  step=1.0, dtype=float),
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
    "field_distance": {
        "type": "Checkbox",
        "label": "Observation: absolute field estimate",
        "value": True,
    },
    "descent_hint": {
        "type": "Checkbox",
        "label": "Observation: descent hint",
        "value": True,
    },
    "goal_drift_after": Slider("Goal starts drifting at step (0 = never)", value=0, min=0,
                               max=400, step=25),
    "goal_drift_speed": Slider("Goal drift speed", value=0.05, min=0.0, max=0.5, step=0.05,
                               dtype=float),
    "goal_only": {
        "type": "Checkbox",
        "label": "Observation: goal sensor only (bandit baseline)",
        "value": False,
    },
    "seed": Slider("Seed", value=42, min=0, max=100, step=1),
}

page = SolaraViz(
    DashboardModel(),
    components=[SwarmSpace, FieldMetrics],
    model_params=model_params,
    name="Swarm RL on a Phyelds field",
)
