# Macroprogrammed Collective Rewards for Online Decentralized Multi-Agent Reinforcement Learning

A research prototype asking one question:

> Can a swarm of agents learn their policy **online and independently** via a collectively defined reward that can also be perceived at runtime?

The reward is a distance-to-goal field computed by the swarm itself, hop by hop, with
macroprogramming. Mesa simulates the swarm; each agent runs its own online learner.

| layer | library | responsibility |
|---|---|---|
| physical | **Mesa** | positions, movement, neighbourhoods, the goal, metrics |
| coordination | **Phyelds** | a distributed distance-to-goal field, computed hop by hop |
| adaptation | **PyTorch / numpy** | one independent online learner per agent |


## What it looks like

A dot is an agent, coloured by the distance the swarm computed for it (**green** near the goal,
**dark purple** far, **grey** unreached). A **red ring** is a field source (senses the goal), the
**star** is the goal. Nothing in the learning path ever sees the star.

| | |
|---|---|
| ![150 agents at radius 15](docs/media/swarm-arrives.gif) | ![the same swarm at radius 5](docs/media/swarm-stranded.gif) |
| **It works.** 150 agents, radius 15: the swarm follows the reward it built. | **It fails.** Radius 5: the field reaches 6 % of the agents, the rest are paid -1 for ever. |
| ![a goal that drifts](docs/media/moving-goal.gif) | ![three walls](docs/media/obstacles.gif) |
| **It follows.** The goal drifts from step 1000; the field re-anchors on whoever sees it next. | **It goes around.** Walls block radio too, so the estimate is the detour length. |

MP4 versions are in `docs/media/`. Regenerate with `uv run python scripts/animate.py --readme`.


## Quick start

```bash
uv sync --extra viz
uv run pytest -q

uv run python scripts/run.py --config configs/campaign_base.yaml      # reference condition (tabular)
uv run python scripts/run.py --config configs/random_baseline.yaml    # the control
uv run python scripts/evaluate.py runs/<run> runs/<random-run> --compare runs/compare.png
uv run python scripts/animate.py runs/<run> --out clip.mp4             # GIF or MP4 of the swarm
uv run solara run src/swarm_rl/viz/app.py                             # live dashboard

uv run python scripts/campaign.py --dry-run                           # the whole grid + its cost
uv run python scripts/campaign.py --jobs 8                            # run it (resumable)
uv run python scripts/report.py runs/campaign                         # figures, tables, report.md
```

Python is pinned to 3.13 (`phyelds` needs `>=3.12,<3.14`).

### Live dashboard

`uv run solara run src/swarm_rl/viz/app.py`, then open <http://localhost:8765>.

* **Scenario** picks a file from `configs/`; sliders at **-1** mean "use the file's value",
  anything else overrides it. Changes apply on **Reset**.
* Agents are coloured by their Phyelds estimate: **grey** unreached, **green -> dark blue**
  increasing distance, **red circle** source, **red star** goal.
* The viz extra pins `ipyvue<3` / `ipyvuetify<3`: with v3 the panel silently fails to render
  (`GlobalVue.use is not a function`).


## State, actions, reward

**State.** Two bits, both sensed by the agent itself (`observation.goal_only: true`):

| feature | meaning |
|---|---|
| `senses_goal` | the goal is within `goal_sensing_radius` (the agent is a field source) |
| `senses_obstacle` | a wall is within `obstacle_sensing_radius` (always 0 without walls) |

No field value, no neighbours, no position. The collective computation reaches the learner
through **one channel only: the reward**.

**Actions.** Five discrete moves: `NORTH`, `SOUTH`, `EAST`, `WEST`, `STAY`
(`rl/discrete_actions.py`), each a unit vector scaled by `max_speed`.

**Reward.** Computed whole inside the aggregate program, from the field estimate `d`. The
program is a stack of pieces (`fields/pieces.py`), read bottom-up:

```python
@stored("reward")
@unreached_as(disconnected_value)  # no estimate: -1
@clip(-1.0, 1.0)  # bound the reward
@stored("delta")
@temporal_delta  # d(t-1) - d(t), via `remember`
@exchanged("neighbour_distances")
@stored("distance")
@clip(0.0, max_estimate)
@blocked_by("obstacle")  # branch out of the field next to a wall
@aggregate
def collective_goal() -> float:
    return float(distance_to(bool(sense("goal")), neighbors_distances()))
```

Each piece is a plain decorator, so `clip(-1.0, 1.0)(temporal_delta(blocked_by("obstacle")(f)))`
is the same program. A field that branches can be an `@aggregate` function, as long as
`@aggregate` is its innermost decorator. `blocked_by` itself branches with a conditional
expression, `inf if sense(sensor) else field()`, whose two sides `@aggregate` aligns separately
(Phyelds >= 7.2.0).

The improvement is `0` the round the field reaches an agent, and an agent the field has not
reached gets `-1.0` (`disconnected_value`): disconnection must be the worst outcome, or agents
learn to scatter. `reward.kind: local_goal` is the ablation without the collective term (`0` at
the goal, `-1` elsewhere).


## Algorithms

`rl.algorithm` selects the learner. The campaign uses `tabular`.

| value | notes |
|---|---|
| `tabular` | numpy Q-table, one per agent |
| `dqn` | TorchRL `DQNLoss`, double DQN, epsilon-greedy, one per agent |
| `gnn_dqn` | **one** graph network shared by the whole swarm (CTDE baseline) |
| `random` | control: identical world, no learning |

Regimes: DTDE is the default; `parameter_sharing: true` or `gnn_dqn` give CTDE training;
`frozen: true` plus `init_q` / `init_policy` give CTDE execution.


## Layout

```
configs/            default.yaml, random_baseline.yaml, moving_goal.yaml, obstacles.yaml, ...
                    campaign_base.yaml + campaign.yaml   -- the whole grid, declaratively
src/swarm_rl/
  config.py         typed config (pydantic) loaded from YAML
  campaign.py       campaign file -> run specifications
  experiment.py     run one experiment and write its directory
  fields/           gradient.py  -- the aggregate program
                    pieces.py    -- the decorators it is assembled from
                    runtime.py   -- the Mesa <-> Phyelds round driver
  simulation/       environment.py, agent.py, model.py  (Mesa)
  observations.py   local sensing -> state                       <- the leakage boundary
  rewards.py        field -> scalar                              <- the leakage boundary
  rl/               base.py, discrete_actions.py, q_learning.py, dqn.py, gnn_dqn.py, random_policy.py
  metrics.py        ground-truth evaluation only
  viz/              plots.py, animate.py, app.py (Solara), style.py, figures.py, report.py, qclusters.py
scripts/            run.py, campaign.py, report.py, evaluate.py, animate.py
tests/
```
