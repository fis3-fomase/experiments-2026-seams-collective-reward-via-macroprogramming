"""Simulation environment defining ground-truth boundaries, goal, and kinematics."""


from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from swarm_rl.config import SimulationConfig


@dataclass(frozen=True, slots=True)
class Environment:
    """Bounds, goal and motion rules."""

    width: float
    height: float
    goal: np.ndarray
    goal_sensing_radius: float
    goal_region_radius: float
    communication_radius: float
    max_speed: float
    dt: float

    @classmethod
    def from_config(cls, config: SimulationConfig) -> Environment:
        return cls(
            width=float(config.environment_size[0]),
            height=float(config.environment_size[1]),
            goal=np.asarray(config.goal, dtype=np.float64),
            goal_sensing_radius=config.goal_sensing_radius,
            goal_region_radius=config.goal_region_radius,
            communication_radius=config.communication_radius,
            max_speed=config.max_speed,
            dt=config.dt,
        )

    @property
    def bounds(self) -> list[list[float]]:
        return [[0.0, self.width], [0.0, self.height]]

    def clip_position(self, position: np.ndarray) -> np.ndarray:
        return np.clip(position, [0.0, 0.0], [self.width, self.height])

    def drift_goal(self, velocity: np.ndarray) -> np.ndarray:
        """Move the goal by one step, bouncing off the walls. Returns the (possibly flipped) velocity.

        The goal array is mutated in place: everything that reads ``environment.goal`` -- the
        ``goal_detected`` sensor, the metrics, the plots -- follows it without any extra wiring.
        The agents are told nothing; the field has to rediscover where the goal went.
        """
        target = self.goal + velocity * self.dt
        outside = (target < 0.0) | (target > np.array([self.width, self.height]))
        velocity = np.where(outside, -velocity, velocity)
        self.goal[:] = self.clip_position(self.goal + velocity * self.dt)
        return velocity

    def senses_goal(self, position: np.ndarray) -> bool:
        """Local sensing: is this agent close enough to detect the goal itself?

        This boolean is the *only* goal-related quantity that crosses into the agent layer, and
        it is true for just the handful of agents near the goal. Everyone else has to rely on
        the field.
        """
        return bool(np.linalg.norm(position - self.goal) <= self.goal_sensing_radius)

    def integrate(self, position: np.ndarray, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Apply a velocity command, returning the new (position, velocity)."""
        command = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        velocity = command * self.max_speed
        return self.clip_position(position + velocity * self.dt), velocity

    # --- evaluation only, never part of an observation or reward -------------------------------

    def true_distance(self, position: np.ndarray) -> float:
        """EVALUATION ONLY. Real Euclidean distance to the goal."""
        return float(np.linalg.norm(position - self.goal))

    def in_goal_region(self, position: np.ndarray) -> bool:
        """EVALUATION ONLY. Whether the agent has actually arrived."""
        return self.true_distance(position) <= self.goal_region_radius
