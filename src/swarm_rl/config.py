"""Typed configuration, loaded from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
)

MIN_TABULAR_BINS = 2
"""Fewer bins than this cannot tell any two observations apart."""

Probability = Annotated[float, Field(ge=0.0, le=1.0)]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SimulationConfig(_Base):
    """The physical world. Mesa owns all of this; none of it reaches a learner directly."""

    agents: PositiveInt = 100
    environment_size: tuple[float, float] = (100.0, 100.0)
    max_steps: PositiveInt = 2000
    communication_radius: PositiveFloat = 15.0
    max_speed: NonNegativeFloat = 1.0
    dt: PositiveFloat = 1.0
    goal: tuple[float, float] = (80.0, 80.0)
    goal_sensing_radius: NonNegativeFloat = 12.0
    goal_region_radius: NonNegativeFloat = 5.0
    goal_drift_after: NonNegativeInt = 0
    """Step from which the goal starts drifting. ``0`` keeps it still for the whole run."""
    goal_drift_velocity: tuple[float, float] = (-0.05, -0.05)
    """Goal velocity once the drift starts, in units per step. Slow on purpose: the swarm has to
    *track* it, not chase it. The goal bounces off the walls, so it keeps moving for the whole run.
    """
    spawn_region: tuple[float, float, float, float] | None = None
    """(x_min, y_min, x_max, y_max) for the initial scatter; ``None`` scatters everywhere."""
    obstacles: tuple[tuple[float, float, float, float], ...] = ()
    """Axis-aligned rectangles (x_min, y_min, x_max, y_max), same convention as ``spawn_region``.

    An obstacle blocks two things: movement through it, and radio links crossing it. The second is
    what turns the field into a *geodesic* distance -- the gradient has to go around.
    """
    obstacle_sensing_radius: NonNegativeFloat = 4.0
    """Range of the local proximity sensor. Within it a node branches out of the field entirely."""


class PhyeldsConfig(_Base):
    """Normalisation applied to the field outputs before they reach an observation."""

    max_distance: PositiveFloat = 200.0
    delta_scale: float = 1.0
    max_age: PositiveFloat = 20.0
    """Rounds after which the information behind an estimate counts as fully stale."""


class ObservationConfig(_Base):
    goal_only: bool = False
    """Degenerate baseline: the agent perceives *only* its own sensors -- goal bit, obstacle bit.

    Both are 0 for almost every agent, so the problem collapses to a bandit: there is no state to
    act on and no gradient to follow. It is the floor every other condition has to beat -- if a
    learner matches it, the field bought us nothing. Overrides every other flag in this section.
    """
    include_field_distance: bool = True
    """The absolute field estimate, normalised.

    It is the output of the collective computation, not simulator state, so it leaks nothing --
    but it hands the policy a global progress level that a hop-by-hop gradient never needed.
    Turning it off (``configs/ablation_no_distance.yaml``) leaves only *relative* field
    information: the temporal delta, the variation against the neighbours, the neighbour rank
    and (if enabled) the descent hint.
    """
    include_position: bool = False
    """Own position, scaled to [-1, 1] by the environment size.

    Self-localisation, not simulator state: it says where the agent is, never where the goal is.
    It is the one deliberate exception in this campaign -- the DTDE baseline is supposed to be able
    to *memorise* a fixed goal from absolute coordinates, which is exactly what stops working when
    the goal starts moving.
    """
    include_descent_hint: bool = True
    """Unit vector toward the neighbour with the lowest field value.

    Locally computable (neighbour field values x relative bearings), but it makes the task much
    easier -- the interesting ablation is to turn it off.
    """
    max_neighbors_norm: PositiveFloat = 10.0


class RewardConfig(_Base):
    kind: Literal["delta", "neg_distance", "local_goal"] = "delta"
    """``delta``/``neg_distance`` come out of the collective computation; ``local_goal`` does not.

    ``local_goal`` is ``0`` while the agent's own goal sensor fires and ``-1`` everywhere else: the
    ablation that removes the collective term from the reward while leaving everything else --
    including the field itself, which keeps being computed and logged -- untouched.
    """
    disconnected_value: float = -1.0
    """Reward for an agent the field has not reached.

    This must be at least as bad as the worst connected reward. A neutral 0.0 makes
    *disconnecting from the swarm* more attractive than receiving a worsening estimate, and
    agents promptly learn to scatter -- the field fragments and the experiment is meaningless.
    """
    clip: PositiveFloat = 1.0


class RLConfig(_Base):
    algorithm: Literal["td3", "dqn", "tabular", "random", "gnn_dqn"] = "td3"
    gamma: Probability = 0.95
    hidden: tuple[int, ...] = (64, 64)
    batch_size: PositiveInt = 64
    buffer_size: PositiveInt = 10_000
    warmup_steps: NonNegativeInt = 500
    update_every: PositiveInt = 4
    updates_per_call: PositiveInt = 1
    tau: Annotated[float, Field(gt=0.0, le=1.0)] = 0.005

    # TD3
    lr_actor: PositiveFloat = 3.0e-4
    lr_critic: PositiveFloat = 3.0e-4
    policy_delay: PositiveInt = 2
    policy_noise: NonNegativeFloat = 0.2
    noise_clip: NonNegativeFloat = 0.5
    sigma_init: NonNegativeFloat = 0.6
    sigma_end: NonNegativeFloat = 0.1
    annealing_num_steps: PositiveInt = 1500

    # DQN / tabular
    lr: PositiveFloat = 1.0e-3
    eps_init: Probability = 1.0
    eps_end: Probability = 0.05
    double_dqn: bool = True
    tabular_bins: Annotated[int, Field(ge=MIN_TABULAR_BINS)] = 6
    tabular_lr: PositiveFloat = 0.1

    # Training regime
    parameter_sharing: bool = False
    """All agents share one set of parameters -- the scalable-MARL trick, and centralised training.

    With ``tabular`` it is literally one Q-table every agent writes into; ``gnn_dqn`` is shared by
    construction. Execution stays decentralised either way: each agent acts on its own observation.
    """
    frozen: bool = False
    """Deploy mode: act, never learn. The execution half of CTDE."""
    init_q: str | None = None
    """``q_tables.npz`` to initialise the tabular learners from (the training half of CTDE)."""
    init_policy: str | None = None
    """``policy.pt`` to initialise the shared network from."""


class LoggingConfig(_Base):
    log_every: PositiveInt = 20
    out_dir: str = "runs"
    snapshot_every: NonNegativeInt = 10
    """Steps between position snapshots written for the animation (0 disables)."""
    q_snapshot_every: NonNegativeInt = 0
    """Steps between Q-table snapshots, written to ``q_tables.npz`` (0 disables).

    Only meaningful for the tabular learner. With the ``goal_only`` observation a table is 36x5
    floats, so this is cheap enough to leave on for a whole campaign.
    """


class Config(_Base):
    seed: int = 42
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)
    phyelds: PhyeldsConfig = Field(default_factory=PhyeldsConfig)
    observation: ObservationConfig = Field(default_factory=ObservationConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)
    rl: RLConfig = Field(default_factory=RLConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        with open(path, encoding="utf-8") as handle:
            raw: dict[str, Any] = yaml.safe_load(handle) or {}
        return cls.model_validate(raw)

    def with_overrides(self, **overrides: Any) -> Config:
        """Shallow override of top-level sections, e.g. ``cfg.with_overrides(seed=1)``."""
        data = self.model_dump()
        for key, value in overrides.items():
            if value is None:
                continue
            if isinstance(value, dict) and isinstance(data.get(key), dict):
                data[key] = {**data[key], **value}
            else:
                data[key] = value
        return Config.model_validate(data)
