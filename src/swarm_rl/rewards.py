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

    if reward.kind == "local_goal":

        def local_goal(field: FieldOutput) -> float:
            """r(t) = 0 while our own goal sensor fires, -1 otherwise.

            The ablation: no collective term at all. The field is still computed around this agent,
            it simply stops paying for it. Sparse and unshaped, which is the point -- it is what a
            single robot with a proximity sensor and no swarm would have to learn from.
            """
            return 0.0 if field.is_source else -reward.clip

        return local_goal

    def negative_distance(field: FieldOutput) -> float:
        """r(t) = -d(t), normalised. Unreached agents get the worst possible value."""
        if not field.is_connected:
            return -reward.clip
        normalised = min(field.distance / phyelds.max_distance, 1.0)
        return float(-reward.clip * normalised)

    return negative_distance
