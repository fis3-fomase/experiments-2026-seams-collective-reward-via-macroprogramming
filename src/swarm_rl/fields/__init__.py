"""The distributed coordination layer: the aggregate program the swarm runs via phyelds-mesa."""

from swarm_rl.fields.gradient import FieldOutput, collective_reward

__all__ = ["FieldOutput", "collective_reward"]
