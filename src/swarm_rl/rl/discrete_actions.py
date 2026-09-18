"""The discrete action set shared by the DQN and tabular learners."""

from __future__ import annotations

import numpy as np

ACTION_NAMES: tuple[str, ...] = ("NORTH", "SOUTH", "EAST", "WEST", "STAY")

ACTIONS: np.ndarray = np.array(
    [
        [0.0, 1.0],  # NORTH
        [0.0, -1.0],  # SOUTH
        [1.0, 0.0],  # EAST
        [-1.0, 0.0],  # WEST
        [0.0, 0.0],  # STAY
    ],
    dtype=np.float32,
)

N_ACTIONS = len(ACTIONS)
