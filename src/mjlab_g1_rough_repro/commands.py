"""Velocity commands for the G1 Rough task."""

from dataclasses import dataclass

import torch
from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand,
    UniformVelocityCommandCfg,
)
from mjlab.utils.lab_api.math import quat_apply


class SpawnHeadingCommand(UniformVelocityCommand):
    """Follow the episode's initial heading in the world frame."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.spawn_heading_w = torch.zeros_like(self.heading_target)

    def reset(self, env_ids):
        quaternion = self._env.sim.data.qpos[
            :, self.robot.indexing.free_joint_q_adr[3:7]
        ]
        forward = quat_apply(quaternion, self.robot.data.forward_vec_b)
        yaw = torch.atan2(forward[:, 1], forward[:, 0])
        self.spawn_heading_w[env_ids] = yaw[env_ids]
        return super().reset(env_ids)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        yaw = self.spawn_heading_w[env_ids]
        self.heading_target[env_ids] = yaw
        sampled = self.vel_command_w[env_ids, :2]
        sin_yaw, cos_yaw = yaw.sin(), yaw.cos()
        self.vel_command_w[env_ids, :2] = torch.stack(
            (
                cos_yaw * sampled[:, 0] - sin_yaw * sampled[:, 1],
                sin_yaw * sampled[:, 0] + cos_yaw * sampled[:, 1],
            ),
            dim=-1,
        )


@dataclass(kw_only=True)
class SpawnHeadingCommandCfg(UniformVelocityCommandCfg):
    def build(self, env):
        return SpawnHeadingCommand(self, env)
