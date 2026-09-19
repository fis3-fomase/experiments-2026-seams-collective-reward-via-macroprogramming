# Independent online RL on a collectively computed Phyelds field

A research prototype asking one question:

> Can A swarm of agents learn their policy **online and independently** via a collective defined Reward which can be perceived also at runtime?

To address this question,
we used macroprogramming to define a collective reward function
that is computed in a fully distributed manner through message passing.
We also used Mesa as a simulation framework to simulate the swarm and TorchRL to implement the independent online learners.

Summarizing:
| layer | library | responsibility |
|---|---|---|
| physical | **Mesa** | positions, movement, neighbourhoods, the goal, metrics |
| coordination | **Phyelds** | a distributed distance-to-goal field, computed hop by hop |
| adaptation | **TorchRL / PyTorch** | one independent online learner per agent |


## Quick start

```bash
uv sync --extra viz
uv run pytest -q

uv run python scripts/run.py --config configs/default.yaml            # ~3 min, 100 agents
uv run python scripts/run.py --config configs/random_baseline.yaml    # the control
uv run python scripts/evaluate.py runs/<td3-run> runs/<random-run> --compare runs/compare.png
uv run python scripts/animate.py runs/<td3-run>                       # GIF of the swarm
uv run solara run src/swarm_rl/viz/app.py                             # live dashboard
```

### The live dashboard

`uv run solara run src/swarm_rl/viz/app.py` starts a server and prints a URL (default
<http://localhost:8765>); open it in a browser. The left sidebar has **Reset / Play / Step**, a
**Scenario** dropdown listing every file in `configs/`, plus sliders for swarm size, communication
radius, goal-sensing radius, obstacle-sensing radius, Q-learning epsilon (start and floor), learner
and seed — changing a control takes effect when you press **Reset**, which rebuilds the model.

The scenario file is the source of truth: every slider sits at **-1**, which means "whatever the
file says", so picking `obstacles` and pressing Reset gives you its 150 agents, its goal and its
radii. Move a slider off -1 and it becomes an override, so `obstacles` with the
communication-radius slider at 20 is the obstacle world at your radius; drag it back to -1 to hand
the value back to the file. The observation is **not** selectable here for now: the dashboard
always runs the agents' own two sensor bits, goal and obstacle (`goal_only: true`), whatever the scenario file says.

The main panel shows the swarm coloured by each agent's *Phyelds estimate* — the value it actually
learns from — so you can watch the wavefront leave the sources and spread hop by hop:

* **grey** — the field has not reached this agent yet (no information, not "very far")
* **green -> dark blue** — increasing distance estimate
* **red circle** — an agent close enough to sense the goal directly (a field source)
* **red star** — the goal

The panel title tracks `coverage`, `sources` and `at wall`, which is usually enough to see the
failure modes described below as they happen.

The **Learner** and **Reward** dropdowns are the
exception: they always override the file, and default to `tabular`, because 100
simultaneously-training TD3 learners are not interactive in a browser — switch to `td3` only with
a small swarm.

Python is pinned to 3.13: `phyelds` requires `>=3.12,<3.14`. The `viz` extra also pins
`ipyvue<3` / `ipyvuetify<3`: ipyvue 3.0 moved to Vue 3, where `Vue.use` no longer exists, but
Solara's bundled `vue-grid-layout` still calls it, and the dashboard's component panel silently
fails to render (`GlobalVue.use is not a function` in the browser console) while the server still
answers HTTP 200.

## The four properties this code is built to preserve

**1. The signal is really computed by the swarm.** `src/swarm_rl/fields/gradient.py` is an
aggregate program built from Phyelds' own primitives (`@aggregate`, `remember`, `neighbors`) and
its `distance_to` gradient. 
An agent's estimate comes from what its neighbours transmitted, one
hop per round. 
Only agents physically within `goal_sensing_radius` of the goal can detect it; for
everyone else the goal exists only as a number that arrived over a radio link. Nothing in the
learning path ever calls `euclidean(agent.position, goal)`.

**2. Learning happens at runtime.** There is no dataset, no pre-training, no separate training
phase. `SwarmModel.step()` observes, acts, moves, rewards and updates in the same loop, from the
first step to the last. The simulation *is* the stream of experience.

**3. Each agent learns alone.** Every agent owns its policy, optimiser, replay buffer and
exploration schedule. No shared parameters, no shared samples, no centralised critic. Agents
influence each other only through the physical world and through the field. `test_learners.py`
asserts this rather than trusting it.

**4. Ground truth never reaches a learner.** 
Mesa knows the goal, the true distances and the
global connectivity; those feed metrics and plots only. `observations.py` and `rewards.py` take a
`FieldOutput` and locally sensed state and *nothing else* -- there is no `model` or `goal`
parameter anywhere in either file, and `test_no_leakage.py` enforces that structurally as well as
behaviourally.

## The observation

Eighteen features, all produced locally or by the collective computation (`swarm_rl/observations.py`):

| group | features |
|---|---|
| proprioception | own velocity (2) |
| **from the field** | delta, reached-yet flag, local variation vs. neighbours, neighbour rank, information age |
| local sensing | goal-sensor flag, obstacle-proximity bit, neighbour count, mean bearing (2), mean velocity (2), nearest distance |
| **from the field**, optional | the absolute estimate (`include_field_distance`) |
| **from the field**, optional | descent hint (2): direction of the neighbour reporting the lowest estimate |

task collapses to a bandit -- whatever a learner scores there is what the field has to beat.
Two features are deliberately debatable. The **descent hint** combines neighbours' estimates
with their bearings, so it is local but gives the policy an actionable direction.
`configs/ablation_no_hint.yaml` removes it, leaving the learner to infer movement from a scalar
and its time-derivative.

The **absolute estimate** is collective output, not simulator state, so it leaks nothing; still,
it is close enough to a global progress signal to be uncomfortable.
`configs/ablation_no_distance.yaml` removes it, retaining relative information: delta, local
variation, neighbour rank (the ordinal fraction of worse neighbour estimates), and the hint.

**Information age** comes from sources broadcasting their round counter down the gradient
(`broadcast` in `fields/gradient.py`). It converges to the hop count from a source and grows
without bound after all sources leave range, exposing the rising-value failure.
`phyelds.max_age` sets the staleness horizon.

`configs/bandit_goal_only.yaml` is the floor: `goal_only: true` leaves only the agent's own sensor
bits — goal and obstacle — both zero for almost every agent (and the obstacle one is identically
zero in a world without walls). The task then collapses to a bandit, setting the score the field
must beat.

## The reward

The delta is computed **inside the aggregate program**, with Phyelds' `remember`:

```python
set_previous, previous = remember(estimate)
delta = previous_value - estimate       # r(t) = d(t-1) - d(t)
set_previous(estimate)
```

so the reward is itself an output of the collective computation rather than something Python
reconstructs afterwards. `reward.kind: neg_distance` switches to `r = -d(t)`.

**Disconnection must be the worst outcome, not a neutral one.** An early version gave unreached
agents `0.0`. Because the field's estimates *rise* while no source is in range, a typical
connected reward was negative -- so leaving the swarm scored better than staying in it, and the
agents learned to scatter until the communication graph broke into a dozen components. The
default is now `-1.0`. It is a good illustration of how a reward derived from a collective
computation inherits that computation's failure modes.

## The moving goal

`configs/moving_goal.yaml` keeps the goal still for `goal_drift_after` steps and then drifts it
at `goal_drift_velocity` (0.05 units/step per axis, bouncing off the walls) for the rest of the
run. Nobody is told: the sources lose sight of it, the field has to re-anchor on whoever sees it
next, and the policies have to track a target that is no longer where they learned it was. The
per-step goal position is recorded as `goal_x` / `goal_y` in `metrics.csv` and per frame in
`snapshots.npz`, so the animation's star moves with it. In the dashboard the same scenario is two
sliders: **Goal starts drifting at step** and **Goal drift speed**.

## The obstacles

`configs/obstacles.yaml` puts three walls in the arena, each anchored to an opposite side, so the
only way from the bottom to the goal in the top right is an S-shaped corridor. An obstacle blocks
two things:

* **radio.** `Environment.occluded_links` drops every communication link whose straight line crosses
  a rectangle, so the field cannot tunnel through a wall. What `distance_to` then computes is a
  *geodesic* distance: for an agent on the far side it is the length of the detour through the gap,
  not the straight line to the goal.
* **bodies.** A step that would end inside an obstacle simply does not happen, and nobody spawns
  inside one either (`_spawn_positions` resamples): an agent that started in a wall could never
  leave it.

On top of that, an agent that feels a wall within `obstacle_sensing_radius` **branches out of the
collective computation**:

```python
if is_obstructed:
    estimate = float("inf")          # we neither hold nor relay a distance
else:
    ...distance_to(is_source, distances)
```

Phyelds rewrites an `if` inside an `@aggregate` function into `align_left` / `align_right`, so the
two arms are genuinely non-communicating: the obstructed node never publishes a gradient value its
neighbours could read, and the field is forced around the band of agents hugging the wall. The same
branch is what teaches the policy: an obstructed agent is not connected, so it receives
`disconnected_value` (-1.0), the worst reward in the system, and learns to back off.

All an agent is told about any of this is **one bit** (`senses_obstacle`), which exists only to tell
"I am against a wall" apart from "the field never reached me" — the two are otherwise identical from
inside. The direction to go comes from the field itself: once links cannot cross the wall, the
descent hint points along the detour. `agents_obstructed` in `metrics.csv` counts how many agents
are in the branched-out state, and in the dashboard they are drawn as dark crosses; the pale band
around each grey wall is `obstacle_sensing_radius`, the range at which that happens.

## Layout

```
configs/            default.yaml, random_baseline.yaml, ablation_no_hint.yaml,
                    ablation_no_distance.yaml, bandit_goal_only.yaml, moving_goal.yaml,
                    obstacles.yaml
src/swarm_rl/
  config.py         typed config (pydantic) loaded from YAML
  fields/           gradient.py  -- the aggregate program
                    runtime.py   -- the Mesa <-> Phyelds round driver
  simulation/       environment.py, agent.py, model.py  (Mesa)
  observations.py   field + local sensing -> fixed-size vector   <- the leakage boundary
  rewards.py        field -> scalar                              <- the leakage boundary
  rl/               base.py (AgentLearner, RoundRobinPool), td3.py, dqn.py,
                    q_learning.py (tabular), random_policy.py
  metrics.py        ground-truth evaluation only
  viz/              plots.py, animate.py, app.py (Solara)
scripts/            run.py, evaluate.py, animate.py
tests/
```

## Algorithms

`rl.algorithm` selects the learner; all four implement the same `AgentLearner` interface.

| value | action space | notes |
|---|---|---|
| `td3` | continuous `[vx, vy]` | TorchRL `TD3Loss`, twin critics, delayed policy update |
| `dqn` | 5 discrete moves | TorchRL `DQNLoss`, double DQN, epsilon-greedy |
| `tabular` | 5 discrete moves | plain numpy Q-table over discretised field features |
| `random` | continuous | control baseline: identical world, no learning |

Adding a fifth means implementing `act` / `observe_transition` / `update` and one line in
`make_learner`.

