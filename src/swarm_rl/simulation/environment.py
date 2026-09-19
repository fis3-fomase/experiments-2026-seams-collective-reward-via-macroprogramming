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
    obstacles: np.ndarray
    """(k, 4) array of (x_min, y_min, x_max, y_max) rectangles. Empty when there are none."""
    obstacle_sensing_radius: float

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
            obstacles=np.asarray(config.obstacles, dtype=np.float64).reshape(-1, 4),
            obstacle_sensing_radius=config.obstacle_sensing_radius,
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

    # --- obstacles -----------------------------------------------------------------------------

    def clearance(self, position: np.ndarray) -> float:
        """Distance to the nearest obstacle, ``0.0`` inside one and ``inf`` when there are none."""
        if self.obstacles.size == 0:
            return float("inf")
        dx = np.maximum(self.obstacles[:, 0] - position[0], position[0] - self.obstacles[:, 2])
        dy = np.maximum(self.obstacles[:, 1] - position[1], position[1] - self.obstacles[:, 3])
        return float(np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0)).min())

    def senses_obstacle(self, position: np.ndarray) -> bool:
        """Local sensing: is an obstacle within reach of our proximity sensor?

        The twin of ``senses_goal``: one bit, produced by the agent's own hardware. It is what the
        aggregate program branches on, so a node that feels an obstacle stops relaying the field.
        """
        return bool(self.clearance(position) <= self.obstacle_sensing_radius)

    def occluded_links(self, positions: np.ndarray) -> np.ndarray:
        """(n, n) mask of links whose straight line crosses an obstacle. Radio does not pass walls.

        This is what makes the collective estimate a geodesic distance rather than a Euclidean one.
        """
        n = len(positions)
        if self.obstacles.size == 0 or n == 0:
            return np.zeros((n, n), dtype=bool)
        # ponytail: 5-point sampling along each link. Exact segment/AABB clipping only if an
        # obstacle ever gets thinner than a fifth of the communication radius.
        t = np.linspace(0.0, 1.0, 5).reshape(-1, 1, 1, 1)
        points = positions[None, :, None, :] * (1.0 - t) + positions[None, None, :, :] * t
        inside = np.zeros(points.shape[:3], dtype=bool)
        for x_min, y_min, x_max, y_max in self.obstacles:
            inside |= (
                (points[..., 0] >= x_min) & (points[..., 0] <= x_max)
                & (points[..., 1] >= y_min) & (points[..., 1] <= y_max)
            )
        return inside.any(axis=0)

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
        target = self.clip_position(position + velocity * self.dt)
        # Walking into an obstacle simply does not move the agent. One step is at most `max_speed`
        # long and obstacles are far wider, so there is nothing to tunnel through.
        if self.clearance(target) <= 0.0:
            return position, np.zeros(2, dtype=np.float64)
        return target, velocity

    # --- evaluation only, never part of an observation or reward -------------------------------

    def true_distance(self, position: np.ndarray) -> float:
        """EVALUATION ONLY. Real Euclidean distance to the goal."""
        return float(np.linalg.norm(position - self.goal))

    def in_goal_region(self, position: np.ndarray) -> bool:
        """EVALUATION ONLY. Whether the agent has actually arrived."""
        return self.true_distance(position) <= self.goal_region_radius
