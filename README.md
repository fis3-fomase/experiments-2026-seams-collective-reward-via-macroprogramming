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


## What it looks like

Every clip is one run from the campaign, 2000 steps. A dot is an agent, coloured by the distance estimate the swarm computed for it -- **green** near the goal through to **dark purple** far from it, **grey** where the field never arrived at all. A **red ring** is an agent
close enough to sense the goal itself, so it is a source of the field; the **star** is the goal.
Nothing in the learning path ever sees the star.

| | |
|---|---|
| ![150 agents at radius 15](docs/media/swarm-arrives.gif) | ![the same swarm at radius 5](docs/media/swarm-stranded.gif) |
| **It works.** 150 agents, communication radius 15. The wavefront leaves the sources, spreads hop by hop, and the swarm follows the reward it built. | **It fails.** The same swarm at radius 5. The graph is below percolation, the field reaches 6 % of the agents, and the other 94 % are paid -1 for ever. |
| ![a goal that drifts](docs/media/moving-goal.gif) | ![three walls](docs/media/obstacles.gif) |
| **It follows.** The goal starts drifting at step 1000 and nobody is told. The sources lose sight of it, the field re-anchors on whoever sees it next. | **It goes around.** Three walls block radio as well as bodies, so the estimate is the length of the detour, not the straight line. |

The same clips as MP4 -- a third of the size, and the ones to put in a talk -- are next to them
in `docs/media/`. Regenerate the lot with `uv run python scripts/animate.py --readme`.


## Quick start

```bash
uv sync --extra viz
uv run pytest -q

uv run python scripts/run.py --config configs/default.yaml            # ~3 min, 100 agents
uv run python scripts/run.py --config configs/random_baseline.yaml    # the control
uv run python scripts/evaluate.py runs/<td3-run> runs/<random-run> --compare runs/compare.png
uv run python scripts/animate.py runs/<td3-run> --out clip.mp4         # GIF or MP4 of the swarm
uv run solara run src/swarm_rl/viz/app.py                             # live dashboard

uv run python scripts/campaign.py --dry-run                           # the whole grid + its cost
uv run python scripts/campaign.py --jobs 8                            # run it (resumable)
uv run python scripts/report.py runs/campaign                         # figures (pdf+png), tables, report.md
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

`goal_only: true` (`configs/default.yaml`, and the whole campaign) leaves only the agent's own
sensor bits — goal and obstacle — both zero for almost every agent, and the obstacle one is
identically zero in a world without walls. There is then no state to follow, and the collective
computation reaches the learner through *one channel only*: the reward. That is the sharpest form
of the question this repo asks, which is why the campaign runs there rather than with the richer
observation above.

`observation.include_position: true` adds the agent's own position, scaled to [-1, 1]. It is
self-localisation — where *we* are, never where anything else is, and moving the goal still cannot
change a single feature — but it is the one condition that hands a policy absolute coordinates, so
it can memorise a fixed goal. That is exactly what stops working when the goal starts moving, which
is the point of running it.

## The reward

The delta is computed **inside the aggregate program**, with Phyelds' `remember`:

```python
set_previous, previous = remember(estimate)
delta = previous_value - estimate       # r(t) = d(t-1) - d(t)
set_previous(estimate)
```

so the reward is itself an output of the collective computation rather than something Python
reconstructs afterwards. `reward.kind: neg_distance` switches to `r = -d(t)`.

`reward.kind: local_goal` is the ablation that removes the collective term altogether: `0` while
the agent's own goal sensor fires, `-1` everywhere else. The field is still computed around that
agent, still logged, still perfectly informative — the reward simply stops using it. In the
campaign this is the single largest effect measured: with the collective reward a 150-agent swarm
at radius 15 ends with 95 % of its agents near the goal, and with the local reward it ends at 4 %,
which is where the random policy sits.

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

## The campaign

`configs/campaign.yaml` is the experiment design in one file: groups of runs, each a fixed set of
overrides (`set`), a cartesian grid (`grid`), or a list of named one-off conditions (`cases`),
times a list of seeds. Keys are dotted paths into the config, so a group changes exactly what it
says it changes and nothing else. `scripts/campaign.py` expands that into run directories and
executes them in a process pool.

```yaml
radius_sweep:
  grid:
    simulation.communication_radius: [5, 8, 10, 15, 20, 30]
    simulation.agents: [150, 300]
ablations:
  cases:
    reference: {}
    reward_local: {reward.kind: local_goal}
```

Three things worth knowing about the runner:

* **It resumes.** A directory that already holds a complete `metrics.csv` for its own step count is
  skipped, so an interrupted campaign is restarted by re-running the same command. A short smoke
  run (`--steps 300`) is not mistaken for a full one.
* **Groups are ordered**, and each one is its own pool. That is what lets a CTDE *deploy* group
  read the weights a *training* group wrote, through `{root}` / `{seed}` templates in a path.
* **Processes, never threads.** `phyelds.engine` is a process-global that the runtime swaps per
  node, so two models stepping in one process would corrupt each other's rounds.

Every run writes `metrics.csv` (one row per step), `config.json`, `snapshots.npz` (positions and
field values for the animation), `q_tables.npz` (the Q-tables at checkpoints, for the clustering
analysis) and, for `gnn_dqn`, `policy.pt`. The campaign also writes one `manifest.csv` -- the index
the report reads.

## The report

`scripts/report.py` reads the run directories and writes `reports/<campaign>/`: the figures, a
`summary.csv` with one row per run (final-window means, not a single final step), and a `report.md`
that embeds them section by section. Groups that have not run yet are skipped with a note, so it
also works on a campaign that is still going.

**The figures are drawn for the paper, not for the screen.** Every one is written twice -- a
vector `.pdf` at IEEEtran's own geometry (3.5 in for a `figure`, 7.16 in for a `figure*`) and a
`.png` so the markdown previews -- in a Times-metric serif at the size the body text will be, with
TrueType-embedded fonts. Nothing inside a figure is prose: panels are tagged `(a)`, `(b)`, and
what they mean lives in the caption. `report.md` ends with the `\begin{figure*}` blocks and
`\input` lines ready to paste, captions included.

Three comparative tables are written as booktabs `.tex` beside them: `tab1-reach.tex` (near-goal
fraction against radius and swarm size), `tab2-ablations.tex` (every condition with a still goal
and a drifting one) and `tab3-regimes.tex` (DTDE against CTDE, online and frozen).

The headline metric is the *fraction* of agents near the goal, so 150, 300 and 600 agents are
comparable, and every performance panel carries the random-policy control as a grey reference band.
Colour is assigned by what it encodes rather than by taste: communication radius is an ordered
quantity, so it gets a perceptually-uniform ramp sampled from viridis, four steps (more than that
stop being separable -- the remaining radii are drawn as grey context); swarm size is an identity,
so it gets three distinct hues; an ablation delta has a sign, so it gets a diverging pair around a
neutral grey. The ramp varies hue as well as lightness on purpose: a single-hue ramp put its
lightest step at a contrast of 1.9 against white, which is not a line anybody can see in print.
The arena's distance shading is a separate, quieter ramp -- by the last frame nearly every agent
that heard anything is at the goal, so it has little left to say and should not outshout who
arrived and who never heard a thing. The palettes were checked with a colour-vision validator
rather than by eye.

Colour is never the only channel. `style.METHOD` maps each condition to a colour *and* a marker
*and* a dash pattern, keyed by the condition's own name, so the same method is drawn the same way
in every figure and the figures still read when the paper is printed in greyscale.

`viz/qclusters.py` answers the question independent learning raises on its own: every agent owns
its Q-table and never shares a parameter, so did they converge on one policy or several? It
clusters the tables at each checkpoint (scipy's hierarchical clustering, a silhouette score, a
plain SVD for the projection), and draws each agent's greedy heading *at its position in the
arena*, which is where a policy that depends on where you stand becomes visible.

## Layout

```
configs/            default.yaml, random_baseline.yaml, ablation_no_hint.yaml,
                    ablation_no_distance.yaml, moving_goal.yaml, obstacles.yaml,
                    campaign_base.yaml + campaign.yaml   -- the whole grid, declaratively
src/swarm_rl/
  config.py         typed config (pydantic) loaded from YAML
  campaign.py       campaign file -> run specifications (pure, testable)
  experiment.py     run one experiment and write its directory (the only writer)
  fields/           gradient.py  -- the aggregate program
                    runtime.py   -- the Mesa <-> Phyelds round driver
  simulation/       environment.py, agent.py, model.py  (Mesa)
  observations.py   field + local sensing -> fixed-size vector   <- the leakage boundary
  rewards.py        field -> scalar                              <- the leakage boundary
  rl/               base.py (AgentLearner, RoundRobinPool, make_pool), td3.py, dqn.py,
                    q_learning.py (tabular), gnn_dqn.py (shared graph network), random_policy.py
  metrics.py        ground-truth evaluation only
  viz/              plots.py, animate.py, app.py (Solara),
                    style.py, figures.py, report.py, qclusters.py  -- the campaign report
scripts/            run.py, campaign.py, report.py, evaluate.py, animate.py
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
| `gnn_dqn` | 5 discrete moves | **one** graph network shared by the whole swarm (see below) |

The first four are independent learners: one object per agent, constructed by `make_learner`.
Adding a fifth of that kind means implementing `act` / `observe_transition` / `update` and one line
in the factory.

`gnn_dqn` is the other regime, and it is why `LearnerPool` in `rl/base.py` is a protocol rather
than a class: it implements the *pool*, not the learner. One network serves every agent
(parameter sharing), it is fed the whole communication graph, and one replay entry holds one
simulation step rather than one agent's transition. Two rounds of message passing give it two hops
of learned communication over the same graph the Phyelds field uses, and each message carries the
neighbour's bearing -- without a geometric edge feature a network reading two sensor bits could not
produce a direction at all, and the comparison would be rigged. It is deliberately given more than
our own agents get: the same graph, plus bearings, plus a centralised view while training. The
question it exists to answer is whether learning *what* to communicate matches a protocol that was
designed.

## Training regimes

`rl.parameter_sharing`, `rl.frozen`, `rl.init_q` and `rl.init_policy` are what turn the same four
algorithms into the usual MARL regimes:

| regime | how |
|---|---|
| DTDE (the default here) | one learner per agent, learning online, forever |
| CTDE, training | `parameter_sharing: true` (tabular) or `gnn_dqn`: one set of parameters, the whole swarm's experience |
| CTDE, execution | `frozen: true` plus `init_q` / `init_policy` pointing at what the training run wrote |

A frozen run acts and never learns, which is the only way to ask the question the campaign is built
around: when the goal moves, does the policy adapt, or was it only ever a memory of where the goal
used to be?

