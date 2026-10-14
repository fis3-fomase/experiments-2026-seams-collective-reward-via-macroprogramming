"""Dashboard controls, state labels, and pure figure builders stay aligned with the paper."""

from __future__ import annotations

import ipyvuetify as v
import numpy as np
import solara

from swarm_rl.config import RLConfig
from swarm_rl.rl.q_learning import TabularQLearner
from swarm_rl.viz.app import (
    PLAY_INTERVAL_MS,
    RENDER_INTERVAL_STEPS,
    DashboardModel,
    _state_label,
    model_params,
    page,
    render_field_metrics,
    render_learning_trace,
    render_mean_q_table,
    render_swarm_space,
)


def test_dashboard_exposes_paper_conditions_and_ranges():
    """The dashboard must be able to run the paper's baselines, swarm sizes, and drift onset."""
    assert "local_goal" in model_params["reward_kind"]["values"]
    assert "gnn_dqn" in model_params["algorithm"]["values"]
    assert "parameter_sharing" in model_params
    assert "include_position" in model_params
    assert model_params["agents"].max >= 600
    assert model_params["goal_drift_after"].max >= 1000


def test_dashboard_model_configures_paper_baselines():
    """Self-localized local reward and shared Q-table baselines wire into Config cleanly."""
    shared = DashboardModel(
        agents=12,
        reward_kind="local_goal",
        parameter_sharing=True,
        include_position=True,
    )
    assert shared.config.reward.kind == "local_goal"
    assert shared.config.rl.parameter_sharing is True
    assert shared.config.observation.include_position is True
    assert shared.config.rl.warmup_steps == 0
    assert np.array_equal(shared.initial_goal, shared.environment.goal)
    assert shared.swarm[0].learner.q_table is shared.swarm[1].learner.q_table


def test_state_label_formats_binary_sensors_and_continuous_bins():
    """Binary sensor features read as 0/1 flags rather than raw [-1, 1] bin intervals."""
    features = ("senses_goal", "senses_obstacle")
    learner = TabularQLearner(0, features, RLConfig(algorithm="tabular", tabular_bins=6), seed=0)

    state_00 = learner._state_index(np.array([0.0, 0.0], dtype=np.float32))
    state_10 = learner._state_index(np.array([1.0, 0.0], dtype=np.float32))
    state_01 = learner._state_index(np.array([0.0, 1.0], dtype=np.float32))

    assert _state_label(learner, features, state_00) == "goal=0, obst=0"
    assert _state_label(learner, features, state_10) == "goal=1, obst=0"
    assert _state_label(learner, features, state_01) == "goal=0, obst=1"


def test_figure_builders_render_before_and_after_stepping():
    """All four dashboard figures render cleanly at step 0 and after online updates."""
    model = DashboardModel(
        scenario_file="obstacles",
        agents=16,
        goal_drift_after=2,
        goal_drift_speed=0.5,
    )
    assert render_mean_q_table(model) is None
    space_0 = render_swarm_space(model)
    metrics_0 = render_field_metrics(model)
    trace_0 = render_learning_trace(model)
    assert len(space_0.axes) >= 1
    assert len(metrics_0.axes) == 3
    assert len(trace_0.axes) >= 2

    model.run(4)
    space = render_swarm_space(model)
    metrics = render_field_metrics(model)
    q_fig = render_mean_q_table(model)
    trace = render_learning_trace(model)

    assert "F " in space.axes[0].get_title(loc="left")
    assert len(metrics.axes) == 3
    assert q_fig is not None
    assert len(q_fig.axes) >= 1
    assert len(trace.axes) >= 2


def test_dashboard_offers_no_threaded_play_and_batches_renders():
    """Figures cost ~10x a model step, so the page batches steps between renders.

    Mesa's threaded play can hang on pause, so the page must not offer it at all.
    """
    # The sidebar only mounts under an app layout, as it does under ``solara run``.
    _box, rc = solara.render(solara.AppLayout(children=[page]), handle_error=False)
    rc.find(v.Checkbox, label="Use Threads").assert_empty()
    render_slider = rc.find(v.Slider, label="Render Interval (steps)").widget
    play_slider = rc.find(v.Slider, label="Play Interval (ms)").widget
    assert render_slider.v_model == RENDER_INTERVAL_STEPS > 1
    assert play_slider.v_model == PLAY_INTERVAL_MS
    rc.close()
