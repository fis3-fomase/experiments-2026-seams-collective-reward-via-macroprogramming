# Campaign report: `runs/campaign-phyelds8`

252 completed runs across 11 groups. Every figure below reads ground truth; no agent ever did.

**Setup.** Mesa moves the bodies, a Phyelds aggregate program computes a distance-to-goal field hop by hop, and each agent runs its own learner. Unless a condition says otherwise: 2000 steps per run, seeds 42-46 (5 of them), tabular Q-learning, epsilon annealed 1.0 to 0.05 over 800 steps.

**The agents see two bits** -- their own goal sensor and their own obstacle sensor. No field value, no neighbour information, no coordinates. Everything the swarm computes collectively reaches a learner through one channel only: the reward, `r(t) = d(t-1) - d(t)`, where `d` is the distributed estimate and the difference is taken inside the aggregate program. An agent the field never reached is paid -1.

**The headline number** is the fraction of agents within three goal-radii of the goal, averaged over the final 200 steps, so swarms of 150, 300 and 600 are comparable. Intervals are 95 % Student-t over seeds.


## 1. Reach and scale across scenarios

The agents see two bits (goal sensor, obstacle sensor). Everything else they know about the goal arrives as a *reward* computed hop by hop by the swarm.

![Final positions in the static-goal scenario (S1) for a 150-agent swarm at three radii, same seed. At $r = 5$ the field reaches 6 % of the swarm and nobody moves; at $r = 10$ most of it arrives; at $r = 15$ all of it does.](A2-arena-compact.png)

*Final positions in the static-goal scenario (S1) for a 150-agent swarm at three radii, same seed. At $r = 5$ the field reaches 6 % of the swarm and nobody moves; at $r = 10$ most of it arrives; at $r = 15$ all of it does.*

![Final positions in the obstacle scenario (S3) for 300 agents in the S-corridor at three radii, same key as above.](A3-arena-obstacles-compact.png)

*Final positions in the obstacle scenario (S3) for 300 agents in the S-corridor at three radii, same key as above.*


## 2. Runtime adaptation when the goal drifts

From step 1000 the goal moves at 0.05 units/step and nobody is told. The sources lose sight of it and the field re-anchors on whoever sees it next.

![Near-goal fraction over a run whose goal starts drifting at step 1000, 300 agents at radius 15. Bands are 95 % intervals over seeds.](A5-adaptivity-compact.png)

*Near-goal fraction over a run whose goal starts drifting at step 1000, 300 agents at radius 15. Bands are 95 % intervals over seeds.*


## Every condition, final 200 steps

| group | case | near_fraction | in_goal_fraction | final_true_distance_mean | final_field_coverage | final_boundary_pinned | final_reward_mean |
|---|---|---|---|---|---|---|---|
| ablations | dtde_position_local | 0.088 | 0.042 | 52.978 | 1.0 | 0.0 | -0.926 |
| ablations | reference | 0.984 | 0.028 | 10.444 | 0.993 | 0.001 | -0.007 |
| ablations | reward_local | 0.052 | 0.011 | 53.743 | 1.0 | 0.0 | -0.962 |
| ablations | shared_table | 0.608 | 0.035 | 16.999 | 0.997 | 0.193 | -0.022 |
| ablations_moving | drift_010 | 0.912 | 0.1 | 11.115 | 0.993 | 0.288 | -0.008 |
| ablations_moving | drift_020 | 0.44 | 0.032 | 68.806 | 0.99 | 0.609 | -0.012 |
| ablations_moving | dtde_position_local | 0.066 | 0.012 | 42.087 | 1.0 | 0.0 | -0.956 |
| ablations_moving | reference | 0.984 | 0.027 | 11.149 | 0.994 | 0.001 | -0.005 |
| ablations_moving | reward_local | 0.028 | 0.003 | 47.055 | 1.0 | 0.029 | -0.985 |
| ablations_moving | shared_table | 0.284 | 0.015 | 34.97 | 1.0 | 0.239 | -0.072 |
| ctde_deploy_moving | shared_table | 0.061 | 0.003 | 47.09 | 1.0 | 0.676 | 0.0 |
| ctde_deploy_static | shared_table | 0.032 | 0.005 | 77.72 | 1.0 | 0.676 | -0.015 |
| ctde_train | shared_table | 0.757 | 0.03 | 13.884 | 0.998 | 0.026 | -0.015 |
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


*Reference cell: 300 agents, radius 15, still goal -- 0.98 of the swarm near the goal.*


## LaTeX

Every figure is written as a `.pdf` at the width it was drawn for, and the two comparative tables as booktabs `.tex`.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{A2-arena-compact.pdf}
  \caption{Final positions in the static-goal scenario (S1) for a 150-agent swarm at three radii, same seed. At $r = 5$ the field reaches 6 \% of the swarm and nobody moves; at $r = 10$ most of it arrives; at $r = 15$ all of it does.}
  \label{fig:A2-arena-compact}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{A3-arena-obstacles-compact.pdf}
  \caption{Final positions in the obstacle scenario (S3) for 300 agents in the S-corridor at three radii, same key as above.}
  \label{fig:A3-arena-obstacles-compact}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{A5-adaptivity-compact.pdf}
  \caption{Near-goal fraction over a run whose goal starts drifting at step 1000, 300 agents at radius 15. Bands are 95 \% intervals over seeds.}
  \label{fig:A5-adaptivity-compact}
\end{figure}
```


```latex
\input{tab4-conditions.tex}
\input{tab5-reach-scenarios.tex}
```
