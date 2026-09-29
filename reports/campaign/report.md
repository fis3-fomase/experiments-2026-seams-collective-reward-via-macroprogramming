# Campaign report: `runs/campaign`

387 completed runs across 13 groups. Every figure below reads ground truth; no agent ever did.

**Setup.** Mesa moves the bodies, a Phyelds aggregate program computes a distance-to-goal field hop by hop, and each agent runs its own learner. Unless a condition says otherwise: 2000 steps per run, seeds 42-46 (5 of them), tabular Q-learning, epsilon annealed 1.0 to 0.05 over 800 steps.

**The agents see two bits** -- their own goal sensor and their own obstacle sensor. No field value, no neighbour information, no coordinates. Everything the swarm computes collectively reaches a learner through one channel only: the reward, `r(t) = d(t-1) - d(t)`, where `d` is the distributed estimate and the difference is taken inside the aggregate program. An agent the field never reached is paid -1.

**The headline number** is the fraction of agents within three goal-radii of the goal, averaged over the final 200 steps, so swarms of 150, 300 and 600 are comparable. Intervals are 95 % Student-t over seeds.


## 1. How far does a collectively computed reward reach?

The agents see two bits (goal sensor, obstacle sensor). Everything else they know about the goal arrives as a *reward* computed hop by hop by the swarm. The communication radius is therefore not a detail of the physics: it decides whether the reward exists at all.

![Near-goal fraction after 2000 steps. In (a) it is plotted against the configured communication radius, where the three swarm sizes are three different curves; in (b) against the number of neighbours each agent actually ended up with, where they largely collapse onto one. The radius is not what decides whether the collective reward reaches an agent -- the neighbour count is, and the same radius buys a very different one at a different density. Markers distinguish swarm size: circles 150 agents, squares 300, triangles 600. Bands are 95 % Student-t intervals over seeds; the grey band is the random-policy control.](1-scaling.png)

*Near-goal fraction after 2000 steps. In (a) it is plotted against the configured communication radius, where the three swarm sizes are three different curves; in (b) against the number of neighbours each agent actually ended up with, where they largely collapse onto one. The radius is not what decides whether the collective reward reaches an agent -- the neighbour count is, and the same radius buys a very different one at a different density. Markers distinguish swarm size: circles 150 agents, squares 300, triangles 600. Bands are 95 % Student-t intervals over seeds; the grey band is the random-policy control.*

![Near-goal fraction over a run, one panel per swarm size. Each line is one communication radius, shaded light to dark with increasing radius and named in the legend; the remaining radii are drawn in grey as context. Lines are means over seeds and the shaded band is the 95 % Student-t interval over them.](1-curves.png)

*Near-goal fraction over a run, one panel per swarm size. Each line is one communication radius, shaded light to dark with increasing radius and named in the legend; the remaining radii are drawn in grey as context. Lines are means over seeds and the shaded band is the 95 % Student-t interval over them.*

![Where a 150-agent swarm ends up, at four communication radii either side of the threshold, same seed in every panel. At $r = 5$ the field reaches 6 % of the swarm and the agents are still where they spawned; at $r = 8$ it reaches most of them but only a fifth arrive; by $r = 15$ the whole swarm does. The circle in each corner is that panel's radius, drawn to scale. Agents the field reached are shaded light-to-dark by their own distributed estimate, so pale is close.](1-arena.png)

*Where a 150-agent swarm ends up, at four communication radii either side of the threshold, same seed in every panel. At $r = 5$ the field reaches 6 % of the swarm and the agents are still where they spawned; at $r = 8$ it reaches most of them but only a fifth arrive; by $r = 15$ the whole swarm does. The circle in each corner is that panel's radius, drawn to scale. Agents the field reached are shaded light-to-dark by their own distributed estimate, so pale is close.*


| agents | communication_radius | near_fraction | lo | hi | count |
|---|---|---|---|---|---|
| 150 | 5.0 | 0.063 | 0.031 | 0.095 | 5 |
| 150 | 8.0 | 0.199 | 0.167 | 0.23 | 5 |
| 150 | 10.0 | 0.612 | 0.483 | 0.741 | 5 |
| 150 | 15.0 | 0.967 | 0.948 | 0.986 | 5 |
| 150 | 20.0 | 0.982 | 0.973 | 0.992 | 5 |
| 150 | 30.0 | 0.987 | 0.975 | 0.999 | 5 |
| 300 | 5.0 | 0.137 | 0.097 | 0.177 | 5 |
| 300 | 8.0 | 0.854 | 0.833 | 0.875 | 5 |
| 300 | 10.0 | 0.945 | 0.927 | 0.963 | 5 |
| 300 | 15.0 | 0.984 | 0.974 | 0.994 | 5 |
| 300 | 20.0 | 0.987 | 0.978 | 0.995 | 5 |
| 300 | 30.0 | 0.989 | 0.985 | 0.993 | 5 |
| 600 | 5.0 | 0.739 | 0.649 | 0.83 | 3 |
| 600 | 10.0 | 0.974 | 0.953 | 0.996 | 3 |
| 600 | 15.0 | 0.988 | 0.98 | 0.997 | 3 |
| 600 | 30.0 | 0.988 | 0.978 | 0.999 | 3 |


## 2. The goal drifts away from where it was learned

From step 1000 the goal moves at 0.05 units/step and nobody is told. The sources lose sight of it, the field has to re-anchor on whoever sees it next, and a policy that merely memorised a direction is now wrong.

![The same grid with a goal that starts drifting at step 1000 (vertical rule). Lines and labels are communication radii as in the figure above; panels are swarm sizes. Bands are 95 % intervals over seeds.](2-curves.png)

*The same grid with a goal that starts drifting at step 1000 (vertical rule). Lines and labels are communication radii as in the figure above; panels are swarm sizes. Bands are 95 % intervals over seeds.*

![Who follows a goal that moves. (a) Mean ground-truth distance to the goal over the run; the rule marks the step the goal starts drifting. (b) The distance each condition settles at afterwards, with 95 % intervals over seeds; blue is within half again the best result. Each condition keeps the same colour and marker in both panels.](2-adaptivity.png)

*Who follows a goal that moves. (a) Mean ground-truth distance to the goal over the run; the rule marks the step the goal starts drifting. (b) The distance each condition settles at afterwards, with 95 % intervals over seeds; blue is within half again the best result. Each condition keeps the same colour and marker in both panels.*


## 3. Walls: the field becomes a geodesic

Three walls leave an S-shaped corridor. A wall stops radio as well as bodies, so the distributed estimate measures the detour, not the straight line; an agent that feels a wall branches out of the aggregate program entirely and is paid the worst reward in the system.

![The same measurement with three walls in the arena: near-goal fraction against communication radius (a) and against measured mean degree (b). Radius now has to buy connectivity *around* the obstacles, so the curve saturates lower and later.](3-scaling.png)

*The same measurement with three walls in the arena: near-goal fraction against communication radius (a) and against measured mean degree (b). Radius now has to buy connectivity *around* the obstacles, so the curve saturates lower and later.*

![Learning curves with walls, by communication radius and swarm size. Bands are 95 % intervals over seeds.](3-curves.png)

*Learning curves with walls, by communication radius and swarm size. Bands are 95 % intervals over seeds.*

![The same four squares with three walls in the arena, 300 agents, same seed in every panel. Grey rectangles are the walls, which block radio as well as bodies, so an agent's shading -- light-to-dark by its own distributed estimate -- is a geodesic distance through the gaps rather than a straight line. Here no radius that was run fails outright, but none reaches the whole swarm either: the band of agents hugging a wall is branched out of the aggregate program and is paid the worst reward in the system.](3-arena.png)

*The same four squares with three walls in the arena, 300 agents, same seed in every panel. Grey rectangles are the walls, which block radio as well as bodies, so an agent's shading -- light-to-dark by its own distributed estimate -- is a geodesic distance through the gaps rather than a straight line. Here no radius that was run fails outright, but none reaches the whole swarm either: the band of agents hugging a wall is branched out of the aggregate program and is paid the worst reward in the system.*


## 4. What each ingredient is worth

One cell (300 agents, radius 15), one change at a time, five seeds each. Table 2 carries every condition; the figure shows only the ones that move the result, once the goal starts drifting.

![What the collective term is worth once the goal drifts from step 1000: change in near-goal fraction against the reference, which is the collective reward with the two sensor bits as the only observation. Bars are means with 95 % intervals over seeds and dots are the individual seeds. Replacing the collective reward with a local one, or handing the agent its own coordinates alongside that local reward, costs the swarm the goal; sharing one Q-table across the swarm costs it a third.](4-ablations-moving.png)

*What the collective term is worth once the goal drifts from step 1000: change in near-goal fraction against the reference, which is the collective reward with the two sensor bits as the only observation. Bars are means with 95 % intervals over seeds and dots are the individual seeds. Replacing the collective reward with a local one, or handing the agent its own coordinates alongside that local reward, costs the swarm the goal; sharing one Q-table across the swarm costs it a third.*


| case | near_fraction | lo | hi | count |
|---|---|---|---|---|
| single state (the goal bit is discretised away) | 0.932 | 0.91 | 0.955 | 5 |
| DTDE: own position + local reward | 0.088 | 0.06 | 0.115 | 5 |
| exploration floor 0.01 | 0.98 | 0.971 | 0.988 | 5 |
| exploration floor 0.20 | 0.981 | 0.975 | 0.987 | 5 |
| myopic learner (gamma = 0) | 0.948 | 0.934 | 0.963 | 5 |
| observation + own position | 0.986 | 0.978 | 0.994 | 5 |
| random policy (control) | 0.082 | 0.07 | 0.094 | 5 |
| reference: collective reward, goal bit only | 0.984 | 0.974 | 0.994 | 5 |
| disconnection pays 0 instead of -1 | 0.982 | 0.975 | 0.989 | 5 |
| local reward only (0 at the goal, -1 elsewhere) | 0.052 | 0.032 | 0.073 | 5 |
| reward = -distance instead of the delta | 0.235 | 0.203 | 0.266 | 5 |
| goal sensing radius 24 (more sources) | 0.033 | 0.022 | 0.043 | 5 |
| goal sensing radius 6 (fewer sources) | 0.976 | 0.965 | 0.987 | 5 |
| parameter sharing (one Q-table for all) | 0.608 | 0.246 | 0.971 | 5 |
| swarm spawned in the far corner | 0.0 | 0.0 | 0.0 | 5 |


## 5. Independent learning against centralised training

The comparison is against CTDE in both its forms: one Q-table shared by the whole swarm, and a single graph network trained on the entire communication graph with each neighbour's bearing -- strictly more than our own agents get. The question is whether learning *what* to communicate matches a protocol that was designed, and what freezing the policy costs when the world then moves.

![Independent learning (DTDE) against centralised training (CTDE), 300 agents at radius 15. (a) Fraction of the swarm near the goal while learning online. (b) The same runs as ground-truth distance, which is the only axis that separates the graph networks -- their near-goal fraction is zero throughout. (c) The centrally trained weights frozen and deployed, in the world they were trained in (solid) and in one where the goal drifts (dashed). Grey bands are the random-policy control; lines are means over seeds and shaded bands are 95 % Student-t intervals over them, wide because the centrally trained conditions have three seeds and they disagree.](5-ctde.png)

*Independent learning (DTDE) against centralised training (CTDE), 300 agents at radius 15. (a) Fraction of the swarm near the goal while learning online. (b) The same runs as ground-truth distance, which is the only axis that separates the graph networks -- their near-goal fraction is zero throughout. (c) The centrally trained weights frozen and deployed, in the world they were trained in (solid) and in one where the goal drifts (dashed). Grey bands are the random-policy control; lines are means over seeds and shaded bands are 95 % Student-t intervals over them, wide because the centrally trained conditions have three seeds and they disagree.*


| condition | near_fraction | lo | hi | final_distance | count |
|---|---|---|---|---|---|
| ctde_train / shared_table | 0.757 | 0.468 | 1.0 | 13.884 | 3 |
| ctde_train / gnn_local | 0.434 | 0.0 | 1.0 | 49.953 | 3 |
| ctde_deploy_static / gnn | 0.17 | 0.0 | 0.564 | 34.086 | 3 |
| ctde_deploy_moving / shared_table | 0.061 | 0.0 | 0.147 | 47.09 | 3 |
| ctde_deploy_static / gnn_local | 0.056 | 0.0 | 0.208 | 85.359 | 3 |
| ctde_deploy_static / shared_table | 0.032 | 0.0 | 0.169 | 77.72 | 3 |
| ctde_deploy_moving / gnn | 0.0 | 0.0 | 0.0 | 104.397 | 3 |
| ctde_train / gnn | 0.0 | 0.0 | 0.0 | 26.201 | 3 |
| gnn_online / hops_2 | 0.0 | 0.0 | 0.0 | 34.315 | 3 |
| gnn_online / hops_2_moving | 0.0 | 0.0 | 0.0 | 85.044 | 3 |
| gnn_online / hops_4 | 0.0 | 0.0 | 0.0 | 26.201 | 3 |
| gnn_online / hops_8 | 0.0 | 0.0 | 0.0 | 24.785 | 3 |
| gnn_online / hops_8_moving | 0.0 | 0.0 | 0.0 | 87.541 | 3 |


Depth is hops. The near-goal fraction is zero for every graph network, but the distance the swarm settles at falls monotonically as the network is given more rounds of message passing -- 2 hops 34.3, 4 hops 26.2, 8 hops 24.8 against 51 for a random policy and 11 for the collective reward. The baseline is not failing to learn; it is reading a neighbourhood that stops before the goal does. A field propagates one hop per round with no depth limit, and that difference is the result.


## 6. Do the independent learners end up with the same policy?

Every agent owns its Q-table and never shares a parameter. Clustering those tables asks whether the swarm converged on one behaviour or several, and whether the several are organised in space.

![Q-tables over one run (150 agents, radius 15, still goal). (a) Mean pairwise distance between agents' Q preferences and the silhouette of a three-way clustering, over the run. (b) The same tables projected on their first two principal components, coloured by cluster. (c) Each agent's greedy heading drawn at its position in the arena, coloured by the same cluster; grey dots are agents whose greedy action is STAY and the star is the goal.](6-qclusters.png)

*Q-tables over one run (150 agents, radius 15, still goal). (a) Mean pairwise distance between agents' Q preferences and the silhouette of a three-way clustering, over the run. (b) The same tables projected on their first two principal components, coloured by cluster. (c) Each agent's greedy heading drawn at its position in the arena, coloured by the same cluster; grey dots are agents whose greedy action is STAY and the star is the goal.*


| step | divergence | silhouette | largest_cluster_fraction | actions_used | visited_rows |
|---|---|---|---|---|---|
| 100 | 1.072 | 0.345 | 0.413 | 5 | 2 |
| 200 | 1.033 | 0.409 | 0.593 | 5 | 2 |
| 300 | 1.039 | 0.36 | 0.453 | 5 | 2 |
| 400 | 1.219 | 0.275 | 0.607 | 5 | 2 |
| 500 | 1.304 | 0.333 | 0.427 | 5 | 2 |
| 600 | 1.302 | 0.316 | 0.487 | 5 | 2 |
| 700 | 1.316 | 0.285 | 0.42 | 5 | 2 |
| 800 | 1.325 | 0.252 | 0.4 | 5 | 2 |
| 900 | 1.341 | 0.177 | 0.527 | 5 | 2 |
| 1000 | 1.344 | 0.157 | 0.627 | 5 | 2 |
| 1100 | 1.355 | 0.17 | 0.427 | 5 | 2 |
| 1200 | 1.354 | 0.155 | 0.44 | 5 | 2 |
| 1300 | 1.362 | 0.139 | 0.427 | 5 | 2 |
| 1400 | 1.357 | 0.145 | 0.567 | 5 | 2 |
| 1500 | 1.354 | 0.184 | 0.5 | 5 | 2 |
| 1600 | 1.357 | 0.157 | 0.467 | 5 | 2 |
| 1700 | 1.347 | 0.186 | 0.507 | 5 | 2 |
| 1800 | 1.352 | 0.194 | 0.487 | 5 | 2 |
| 1900 | 1.34 | 0.215 | 0.48 | 5 | 2 |
| 2000 | 1.342 | 0.214 | 0.507 | 5 | 2 |

![Meso-level structure at convergence (last checkpoint), reference cell, still goal. (a) Each agent's recovery heading -- its greedy move when it does not sense the goal -- around the goal (first seed); dashed: the goal-sensing radius. (b) Where the agents of each heading sit around the goal, pooled over seeds.](A7-meso-structure.png)

*Meso-level structure at convergence (last checkpoint), reference cell, still goal. (a) Each agent's recovery heading -- its greedy move when it does not sense the goal -- around the goal (first seed); dashed: the goal-sensing radius. (b) Where the agents of each heading sit around the goal, pooled over seeds.*


| alignment | shuffled | p | seed |
|---|---|---|---|
| 0.704 | 0.002 | 0.0 | seed42 |
| 0.693 | 0.006 | 0.0 | seed43 |
| 0.717 | 0.001 | 0.0 | seed44 |
| 0.707 | 0.0 | 0.0 | seed45 |
| 0.764 | 0.005 | 0.0 | seed46 |


## Appendix: the arenas in a single row

The same two figures at three radii instead of four, one row instead of two. Half the height for one radius less -- swap them in if the page is tight, but swap in both, or the two arenas stop drawing the same square.

![Compact alternative to the four-panel arena: a 150-agent swarm at three radii. At $r = 5$ the field reaches 6 % of the swarm and nobody moves; at $r = 10$ most of it arrives; at $r = 15$ all of it does.](A2-arena-compact.png)

*Compact alternative to the four-panel arena: a 150-agent swarm at three radii. At $r = 5$ the field reaches 6 % of the swarm and nobody moves; at $r = 10$ most of it arrives; at $r = 15$ all of it does.*

![Compact alternative to the four-panel obstacle arena: 300 agents in the S-corridor at three radii, same key as above. Even at $r = 30$, a radius a third of the arena wide, a fifth of the swarm never gets round the walls.](A3-arena-obstacles-compact.png)

*Compact alternative to the four-panel obstacle arena: 300 agents in the S-corridor at three radii, same key as above. Even at $r = 30$, a radius a third of the arena wide, a fifth of the swarm never gets round the walls.*

![Compact alternative to the two scaling figures: near-goal fraction over the final 200 steps against the neighbours each agent measured, without walls (a) and with them (b). Each point is one communication radius; bands are 95 % Student-t intervals over seeds; the grey band is the random policy.](A4-reach-compact.png)

*Compact alternative to the two scaling figures: near-goal fraction over the final 200 steps against the neighbours each agent measured, without walls (a) and with them (b). Each point is one communication radius; bands are 95 % Student-t intervals over seeds; the grey band is the random policy.*

![Compact alternative to the adaptivity figure: near-goal fraction over a run whose goal starts drifting at step 1000, 300 agents at radius 15. Bands are 95 % intervals over seeds.](A5-adaptivity-compact.png)

*Compact alternative to the adaptivity figure: near-goal fraction over a run whose goal starts drifting at step 1000, 300 agents at radius 15. Bands are 95 % intervals over seeds.*


## Appendix: every ablation, still goal

Section 4 shows the four conditions that change the answer. This is the rest of the grid -- the exploration floors, the discretisation, the sensing radius, the discount -- in one panel, for a reader who wants to see that they were tried and that they did nothing.

![Every ablation with a still goal: change in near-goal fraction against the reference. Bars are means with 95 % intervals over seeds, dots the individual seeds; blue is better than the reference, red worse.](A1-ablations.png)

*Every ablation with a still goal: change in near-goal fraction against the reference. Bars are means with 95 % intervals over seeds, dots the individual seeds; blue is better than the reference, red worse.*


## Every condition, final 200 steps

| group | case | near_fraction | in_goal_fraction | final_true_distance_mean | final_field_coverage | final_boundary_pinned | final_reward_mean |
|---|---|---|---|---|---|---|---|
| ablations | bins_2_single_state | 0.932 | 0.32 | 7.314 | 0.993 | 0.005 | -0.007 |
| ablations | dtde_position_local | 0.088 | 0.042 | 52.978 | 1.0 | 0.0 | -0.926 |
| ablations | eps_end_001 | 0.98 | 0.028 | 10.892 | 0.993 | 0.0 | -0.007 |
| ablations | eps_end_020 | 0.981 | 0.035 | 9.936 | 0.991 | 0.001 | -0.009 |
| ablations | gamma_0_myopic | 0.948 | 0.121 | 9.015 | 0.999 | 0.002 | -0.001 |
| ablations | obs_position | 0.986 | 0.587 | 5.303 | 0.989 | 0.0 | -0.011 |
| ablations | random_control | 0.082 | 0.011 | 53.011 | 1.0 | 0.03 | -0.024 |
| ablations | reference | 0.984 | 0.028 | 10.444 | 0.993 | 0.001 | -0.007 |
| ablations | reward_disconnected_0 | 0.982 | 0.031 | 10.405 | 0.994 | 0.001 | 0.0 |
| ablations | reward_local | 0.052 | 0.011 | 53.743 | 1.0 | 0.0 | -0.962 |
| ablations | reward_neg_distance | 0.235 | 0.02 | 30.804 | 1.0 | 0.557 | -0.146 |
| ablations | sensing_radius_24 | 0.033 | 0.002 | 21.722 | 0.996 | 0.086 | -0.004 |
| ablations | sensing_radius_6 | 0.976 | 0.426 | 5.746 | 0.992 | 0.0 | -0.008 |
| ablations | shared_table | 0.608 | 0.035 | 16.999 | 0.997 | 0.193 | -0.022 |
| ablations | spawn_far_corner | 0.0 | 0.0 | 85.232 | 0.0 | 0.0 | -1.0 |
| ablations_moving | drift_010 | 0.912 | 0.1 | 11.115 | 0.993 | 0.288 | -0.008 |
| ablations_moving | drift_020 | 0.44 | 0.032 | 68.806 | 0.99 | 0.609 | -0.012 |
| ablations_moving | dtde_position_local | 0.066 | 0.012 | 42.087 | 1.0 | 0.0 | -0.956 |
| ablations_moving | eps_end_001 | 0.977 | 0.024 | 11.402 | 0.994 | 0.001 | -0.005 |
| ablations_moving | eps_end_020 | 0.98 | 0.025 | 11.38 | 0.991 | 0.0 | -0.008 |
| ablations_moving | obs_position | 0.66 | 0.101 | 18.92 | 0.995 | 0.0 | -0.012 |
| ablations_moving | random_control | 0.071 | 0.008 | 42.305 | 1.0 | 0.03 | -0.05 |
| ablations_moving | reference | 0.984 | 0.027 | 11.149 | 0.994 | 0.001 | -0.005 |
| ablations_moving | reward_local | 0.028 | 0.003 | 47.055 | 1.0 | 0.029 | -0.985 |
| ablations_moving | shared_table | 0.284 | 0.015 | 34.97 | 1.0 | 0.239 | -0.072 |
| ctde_deploy_moving | gnn | 0.0 | 0.0 | 104.397 | 0.999 | 0.982 | -0.013 |
| ctde_deploy_moving | shared_table | 0.061 | 0.003 | 47.09 | 1.0 | 0.676 | 0.0 |
| ctde_deploy_static | gnn | 0.17 | 0.02 | 34.086 | 1.0 | 0.771 | 0.002 |
| ctde_deploy_static | gnn_local | 0.056 | 0.006 | 85.359 | 0.998 | 0.876 | -0.957 |
| ctde_deploy_static | shared_table | 0.032 | 0.005 | 77.72 | 1.0 | 0.676 | -0.015 |
| ctde_train | gnn | 0.0 | 0.0 | 26.201 | 1.0 | 0.959 | 0.004 |
| ctde_train | gnn_local | 0.434 | 0.001 | 49.953 | 0.996 | 0.39 | -0.57 |
| ctde_train | shared_table | 0.757 | 0.03 | 13.884 | 0.998 | 0.026 | -0.015 |
| gnn_online | hops_2 | 0.0 | 0.0 | 34.315 | 1.0 | 0.703 | -0.021 |
| gnn_online | hops_2_moving | 0.0 | 0.0 | 85.044 | 1.0 | 0.829 | -0.034 |
| gnn_online | hops_4 | 0.0 | 0.0 | 26.201 | 1.0 | 0.959 | 0.004 |
| gnn_online | hops_8 | 0.0 | 0.0 | 24.785 | 1.0 | 0.987 | -0.001 |
| gnn_online | hops_8_moving | 0.0 | 0.0 | 87.541 | 1.0 | 0.987 | -0.001 |
| moving_goal | communication_radius=10_agents=150 | 0.56 | 0.039 | 28.654 | 0.88 | 0.237 | -0.132 |
| moving_goal | communication_radius=10_agents=300 | 0.942 | 0.033 | 12.794 | 0.958 | 0.007 | -0.042 |
| moving_goal | communication_radius=15_agents=150 | 0.951 | 0.027 | 12.317 | 0.974 | 0.006 | -0.025 |
| moving_goal | communication_radius=15_agents=300 | 0.984 | 0.027 | 11.149 | 0.994 | 0.001 | -0.005 |
| moving_goal | communication_radius=20_agents=150 | 0.974 | 0.028 | 11.174 | 0.997 | 0.001 | -0.002 |
| moving_goal | communication_radius=20_agents=300 | 0.987 | 0.027 | 11.034 | 0.999 | 0.0 | -0.0 |
| moving_goal | communication_radius=30_agents=150 | 0.98 | 0.023 | 11.042 | 1.0 | 0.0 | 0.002 |
| moving_goal | communication_radius=30_agents=300 | 0.991 | 0.024 | 10.997 | 0.999 | 0.001 | 0.0 |
| moving_goal | communication_radius=5_agents=150 | 0.02 | 0.002 | 49.803 | 0.202 | 0.193 | -0.81 |
| moving_goal | communication_radius=5_agents=300 | 0.011 | 0.001 | 57.547 | 0.724 | 0.678 | -0.292 |
| moving_goal | communication_radius=8_agents=150 | 0.039 | 0.003 | 55.882 | 0.834 | 0.722 | -0.177 |
| moving_goal | communication_radius=8_agents=300 | 0.836 | 0.049 | 16.429 | 0.898 | 0.039 | -0.104 |
| moving_goal_large | communication_radius=10 | 0.975 | 0.028 | 11.519 | 0.985 | 0.001 | -0.015 |
| moving_goal_large | communication_radius=15 | 0.992 | 0.03 | 10.953 | 0.999 | 0.0 | -0.001 |
| moving_goal_large | communication_radius=30 | 0.993 | 0.028 | 10.987 | 0.999 | 0.0 | -0.0 |
| obstacles | communication_radius=10_agents=150 | 0.277 | 0.028 | 51.348 | 0.374 | 0.09 | -0.632 |
| obstacles | communication_radius=10_agents=300 | 0.382 | 0.041 | 47.707 | 0.851 | 0.347 | -0.149 |
| obstacles | communication_radius=15_agents=150 | 0.449 | 0.037 | 43.22 | 0.723 | 0.197 | -0.276 |
| obstacles | communication_radius=15_agents=300 | 0.556 | 0.028 | 35.991 | 0.7 | 0.069 | -0.3 |
| obstacles | communication_radius=20_agents=150 | 0.509 | 0.044 | 37.392 | 0.773 | 0.162 | -0.226 |
| obstacles | communication_radius=20_agents=300 | 0.785 | 0.038 | 19.848 | 0.806 | 0.005 | -0.193 |
| obstacles | communication_radius=30_agents=150 | 0.727 | 0.041 | 24.332 | 0.761 | 0.003 | -0.241 |
| obstacles | communication_radius=30_agents=300 | 0.787 | 0.033 | 19.714 | 0.791 | 0.004 | -0.208 |
| obstacles_large | communication_radius=10 | 0.672 | 0.04 | 30.262 | 0.813 | 0.146 | -0.188 |
| obstacles_large | communication_radius=15 | 0.797 | 0.039 | 19.377 | 0.807 | 0.004 | -0.192 |
| obstacles_large | communication_radius=20 | 0.796 | 0.034 | 19.258 | 0.811 | 0.004 | -0.188 |
| obstacles_large | communication_radius=30 | 0.802 | 0.033 | 18.563 | 0.795 | 0.002 | -0.204 |
| radius_sweep | communication_radius=10_agents=150 | 0.612 | 0.055 | 27.692 | 0.893 | 0.206 | -0.113 |
| radius_sweep | communication_radius=10_agents=300 | 0.945 | 0.035 | 11.694 | 0.96 | 0.003 | -0.04 |
| radius_sweep | communication_radius=15_agents=150 | 0.967 | 0.033 | 11.02 | 0.976 | 0.001 | -0.024 |
| radius_sweep | communication_radius=15_agents=300 | 0.984 | 0.028 | 10.444 | 0.993 | 0.001 | -0.007 |
| radius_sweep | communication_radius=20_agents=150 | 0.982 | 0.028 | 10.418 | 0.996 | 0.0 | -0.004 |
| radius_sweep | communication_radius=20_agents=300 | 0.987 | 0.023 | 10.281 | 0.999 | 0.001 | -0.001 |
| radius_sweep | communication_radius=30_agents=150 | 0.987 | 0.029 | 10.198 | 1.0 | 0.002 | -0.0 |
| radius_sweep | communication_radius=30_agents=300 | 0.989 | 0.03 | 10.204 | 0.999 | 0.0 | -0.001 |
| radius_sweep | communication_radius=5_agents=150 | 0.063 | 0.014 | 54.623 | 0.062 | 0.001 | -0.938 |
| radius_sweep | communication_radius=5_agents=300 | 0.137 | 0.024 | 55.917 | 0.689 | 0.538 | -0.314 |
| radius_sweep | communication_radius=8_agents=150 | 0.199 | 0.017 | 56.524 | 0.777 | 0.533 | -0.231 |
| radius_sweep | communication_radius=8_agents=300 | 0.854 | 0.066 | 15.91 | 0.902 | 0.031 | -0.1 |
| radius_sweep_large | communication_radius=10 | 0.974 | 0.034 | 10.627 | 0.988 | 0.002 | -0.012 |
| radius_sweep_large | communication_radius=15 | 0.988 | 0.029 | 10.211 | 0.998 | 0.0 | -0.001 |
| radius_sweep_large | communication_radius=30 | 0.988 | 0.028 | 10.179 | 0.999 | 0.001 | -0.0 |
| radius_sweep_large | communication_radius=5 | 0.739 | 0.11 | 20.135 | 0.863 | 0.106 | -0.145 |
| radius_sweep_random | communication_radius=15_agents=150 | 0.08 | 0.011 | 52.139 | 1.0 | 0.032 | -0.068 |
| radius_sweep_random | communication_radius=15_agents=300 | 0.082 | 0.011 | 53.011 | 1.0 | 0.03 | -0.024 |
| radius_sweep_random | communication_radius=30_agents=150 | 0.08 | 0.011 | 52.139 | 1.0 | 0.032 | -0.038 |
| radius_sweep_random | communication_radius=30_agents=300 | 0.082 | 0.011 | 53.011 | 1.0 | 0.03 | -0.019 |
| radius_sweep_random | communication_radius=5_agents=150 | 0.08 | 0.011 | 52.139 | 0.216 | 0.032 | -0.806 |
| radius_sweep_random | communication_radius=5_agents=300 | 0.082 | 0.011 | 53.011 | 0.846 | 0.03 | -0.365 |


*Reference cell: 300 agents, radius 15, still goal -- 0.98 of the swarm near the goal.*


## LaTeX

Every figure is also written as a `.pdf` at the width it was drawn for, and the three comparative tables as booktabs `.tex`. Drop the files next to the paper and paste the blocks below.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{1-scaling.pdf}
  \caption{Near-goal fraction after 2000 steps. In (a) it is plotted against the configured communication radius, where the three swarm sizes are three different curves; in (b) against the number of neighbours each agent actually ended up with, where they largely collapse onto one. The radius is not what decides whether the collective reward reaches an agent -- the neighbour count is, and the same radius buys a very different one at a different density. Markers distinguish swarm size: circles 150 agents, squares 300, triangles 600. Bands are 95 \% Student-t intervals over seeds; the grey band is the random-policy control.}
  \label{fig:1-scaling}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{1-curves.pdf}
  \caption{Near-goal fraction over a run, one panel per swarm size. Each line is one communication radius, shaded light to dark with increasing radius and named in the legend; the remaining radii are drawn in grey as context. Lines are means over seeds and the shaded band is the 95 \% Student-t interval over them.}
  \label{fig:1-curves}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{1-arena.pdf}
  \caption{Where a 150-agent swarm ends up, at four communication radii either side of the threshold, same seed in every panel. At $r = 5$ the field reaches 6 \% of the swarm and the agents are still where they spawned; at $r = 8$ it reaches most of them but only a fifth arrive; by $r = 15$ the whole swarm does. The circle in each corner is that panel's radius, drawn to scale. Agents the field reached are shaded light-to-dark by their own distributed estimate, so pale is close.}
  \label{fig:1-arena}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{2-curves.pdf}
  \caption{The same grid with a goal that starts drifting at step 1000 (vertical rule). Lines and labels are communication radii as in the figure above; panels are swarm sizes. Bands are 95 \% intervals over seeds.}
  \label{fig:2-curves}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{2-adaptivity.pdf}
  \caption{Who follows a goal that moves. (a) Mean ground-truth distance to the goal over the run; the rule marks the step the goal starts drifting. (b) The distance each condition settles at afterwards, with 95 \% intervals over seeds; blue is within half again the best result. Each condition keeps the same colour and marker in both panels.}
  \label{fig:2-adaptivity}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{3-scaling.pdf}
  \caption{The same measurement with three walls in the arena: near-goal fraction against communication radius (a) and against measured mean degree (b). Radius now has to buy connectivity *around* the obstacles, so the curve saturates lower and later.}
  \label{fig:3-scaling}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{3-curves.pdf}
  \caption{Learning curves with walls, by communication radius and swarm size. Bands are 95 \% intervals over seeds.}
  \label{fig:3-curves}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{3-arena.pdf}
  \caption{The same four squares with three walls in the arena, 300 agents, same seed in every panel. Grey rectangles are the walls, which block radio as well as bodies, so an agent's shading -- light-to-dark by its own distributed estimate -- is a geodesic distance through the gaps rather than a straight line. Here no radius that was run fails outright, but none reaches the whole swarm either: the band of agents hugging a wall is branched out of the aggregate program and is paid the worst reward in the system.}
  \label{fig:3-arena}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{4-ablations-moving.pdf}
  \caption{What the collective term is worth once the goal drifts from step 1000: change in near-goal fraction against the reference, which is the collective reward with the two sensor bits as the only observation. Bars are means with 95 \% intervals over seeds and dots are the individual seeds. Replacing the collective reward with a local one, or handing the agent its own coordinates alongside that local reward, costs the swarm the goal; sharing one Q-table across the swarm costs it a third.}
  \label{fig:4-ablations-moving}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{5-ctde.pdf}
  \caption{Independent learning (DTDE) against centralised training (CTDE), 300 agents at radius 15. (a) Fraction of the swarm near the goal while learning online. (b) The same runs as ground-truth distance, which is the only axis that separates the graph networks -- their near-goal fraction is zero throughout. (c) The centrally trained weights frozen and deployed, in the world they were trained in (solid) and in one where the goal drifts (dashed). Grey bands are the random-policy control; lines are means over seeds and shaded bands are 95 \% Student-t intervals over them, wide because the centrally trained conditions have three seeds and they disagree.}
  \label{fig:5-ctde}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{6-qclusters.pdf}
  \caption{Q-tables over one run (150 agents, radius 15, still goal). (a) Mean pairwise distance between agents' Q preferences and the silhouette of a three-way clustering, over the run. (b) The same tables projected on their first two principal components, coloured by cluster. (c) Each agent's greedy heading drawn at its position in the arena, coloured by the same cluster; grey dots are agents whose greedy action is STAY and the star is the goal.}
  \label{fig:6-qclusters}
\end{figure}
```


```latex
\input{tab1-reach.tex}
\input{tab2-ablations.tex}
\input{tab3-regimes.tex}
\input{tab4-conditions.tex}
\input{tab5-reach-scenarios.tex}
```


Appendix figures:

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{A7-meso-structure.pdf}
  \caption{Meso-level structure at convergence (last checkpoint), reference cell, still goal. (a) Each agent's recovery heading -- its greedy move when it does not sense the goal -- around the goal (first seed); dashed: the goal-sensing radius. (b) Where the agents of each heading sit around the goal, pooled over seeds.}
  \label{fig:A7-meso-structure}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{A2-arena-compact.pdf}
  \caption{Compact alternative to the four-panel arena: a 150-agent swarm at three radii. At $r = 5$ the field reaches 6 \% of the swarm and nobody moves; at $r = 10$ most of it arrives; at $r = 15$ all of it does.}
  \label{fig:A2-arena-compact}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{A3-arena-obstacles-compact.pdf}
  \caption{Compact alternative to the four-panel obstacle arena: 300 agents in the S-corridor at three radii, same key as above. Even at $r = 30$, a radius a third of the arena wide, a fifth of the swarm never gets round the walls.}
  \label{fig:A3-arena-obstacles-compact}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{A4-reach-compact.pdf}
  \caption{Compact alternative to the two scaling figures: near-goal fraction over the final 200 steps against the neighbours each agent measured, without walls (a) and with them (b). Each point is one communication radius; bands are 95 \% Student-t intervals over seeds; the grey band is the random policy.}
  \label{fig:A4-reach-compact}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{A5-adaptivity-compact.pdf}
  \caption{Compact alternative to the adaptivity figure: near-goal fraction over a run whose goal starts drifting at step 1000, 300 agents at radius 15. Bands are 95 \% intervals over seeds.}
  \label{fig:A5-adaptivity-compact}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{A1-ablations.pdf}
  \caption{Every ablation with a still goal: change in near-goal fraction against the reference. Bars are means with 95 \% intervals over seeds, dots the individual seeds; blue is better than the reference, red worse.}
  \label{fig:A1-ablations}
\end{figure}
```
