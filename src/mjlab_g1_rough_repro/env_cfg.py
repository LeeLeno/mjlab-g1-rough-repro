"""Environment presets for contact, fixed-speed, and heading training."""

from dataclasses import fields

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_rough_env_cfg
from mjlab.tasks.velocity.mdp.terminations import illegal_contact
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommandCfg

from .commands import SpawnHeadingCommandCfg

SPEED = 0.6
HIP_CONTACT = "hip_ground_contact"


def rough_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = unitree_g1_rough_env_cfg(play=play)
    add_hip_termination(cfg)
    cfg.scene.num_envs = 1 if play else 4096
    if play:
        set_fixed_speed(cfg, world_frame=True)
    return cfg


def add_hip_termination(cfg: ManagerBasedRlEnvCfg) -> None:
    sensor = ContactSensorCfg(
        name=HIP_CONTACT,
        primary=ContactMatch(
            mode="body",
            pattern=("pelvis", "left_hip_roll_link", "right_hip_roll_link"),
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="maxforce",
        history_length=4,
    )
    cfg.scene.sensors = (*(cfg.scene.sensors or ()), sensor)
    cfg.terminations[HIP_CONTACT] = TerminationTermCfg(
        func=illegal_contact,
        params={"sensor_name": HIP_CONTACT, "force_threshold": 10.0},
    )


def set_fixed_speed(cfg: ManagerBasedRlEnvCfg, *, world_frame: bool) -> None:
    cfg.curriculum.pop("command_vel", None)
    cfg.rewards["track_linear_velocity"].weight = 4.0
    command = cfg.commands["twist"]
    assert isinstance(command, UniformVelocityCommandCfg)
    command.rel_standing_envs = 0.0
    command.rel_forward_envs = 0.0
    command.rel_heading_envs = float(world_frame)
    command.rel_world_envs = float(world_frame)
    command.heading_command = world_frame
    command.ranges.lin_vel_x = (SPEED, SPEED)
    command.ranges.lin_vel_y = (0.0, 0.0)
    if world_frame:
        command.heading_control_stiffness = 1.0
        command.ranges.heading = (0.0, 0.0)
        command.ranges.ang_vel_z = (-0.6, 0.6)
        cfg.commands["twist"] = SpawnHeadingCommandCfg(
            **{field.name: getattr(command, field.name) for field in fields(command)}
        )
    else:
        command.ranges.heading = None
        command.ranges.ang_vel_z = (0.0, 0.0)
