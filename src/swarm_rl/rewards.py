"""Reward functions derived exclusively from collective Phyelds field output."""


from __future__ import annotations

from collections.abc import Callable

from swarm_rl.config import PhyeldsConfig, RewardConfig
from swarm_rl.fields.gradient import FieldOutput

RewardFn = Callable[[FieldOutput], float]


def make_reward_fn(reward: RewardConfig, phyelds: PhyeldsConfig) -> RewardFn:
    """Build the configured reward function."""
    if reward.kind == "delta":

        def delta_reward(field: FieldOutput) -> float:
            """r(t) = d(t-1) - d(t), where the delta itself came out of the aggregate program."""
            if not field.is_connected:
                return reward.disconnected_value
            scaled = field.delta * phyelds.delta_scale
            return float(max(-reward.clip, min(reward.clip, scaled)))

        return delta_reward

    def negative_distance(field: FieldOutput) -> float:
        """r(t) = -d(t), normalised. Unreached agents get the worst possible value."""
        if not field.is_connected:
            return -reward.clip
        normalised = min(field.distance / phyelds.max_distance, 1.0)
        return float(-reward.clip * normalised)

    return negative_distance
