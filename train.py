"""Train the three-stage G1 Rough recipe against the pinned mjlab checkout."""

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

import mjlab.tasks  # noqa: F401  # Registers the upstream Rough task.
import torch
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scripts.train import TrainConfig, launch_training
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity.mdp.terminations import illegal_contact
from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand,
    UniformVelocityCommandCfg,
)
from mjlab.utils.lab_api.math import quat_apply

TASK = "Mjlab-Velocity-Rough-Unitree-G1"
SPEED = 0.6
HIP_CONTACT = "hip_ground_contact"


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


def add_hip_termination(cfg):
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
    cfg.scene.sensors = (*cfg.scene.sensors, sensor)
    cfg.terminations[HIP_CONTACT] = TerminationTermCfg(
        func=illegal_contact,
        params={"sensor_name": HIP_CONTACT, "force_threshold": 10.0},
    )


def set_fixed_speed(cfg, world_frame):
    cfg.curriculum.pop("command_vel")
    cfg.rewards["track_linear_velocity"].weight = 4.0
    command = cfg.commands["twist"]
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


def train_stage(stage, output, checkpoint, smoke):
    config = TrainConfig.from_task(TASK)
    if "height_scan" not in config.env.observations["actor"].terms:
        raise RuntimeError(f"{TASK} must provide actor height_scan observations")

    output.mkdir(parents=True, exist_ok=False)
    add_hip_termination(config.env)
    config.env.scene.num_envs = 32 if smoke else 4096
    config.agent.seed = 42
    config.agent.logger = "tensorboard"
    config.agent.run_name = stage
    config.agent.max_iterations, config.agent.save_interval = {
        "contact": (1500, 500),
        "fixed": (252, 250),
        "world": (500, 250),
    }[stage]
    if smoke:
        config.agent.max_iterations = 2
        config.agent.save_interval = 1

    if checkpoint is not None:
        set_fixed_speed(config.env, world_frame=stage == "world")
        reference = output / config.agent.experiment_name / "resume_checkpoint"
        reference.mkdir(parents=True)
        (reference / checkpoint.name).symlink_to(checkpoint)
        config.agent.resume = True
        config.agent.load_run = r"^resume_checkpoint$"
        config.agent.load_checkpoint = rf"^{re.escape(checkpoint.name)}$"

    print(f"Training stage {stage}, starting checkpoint {checkpoint}", flush=True)
    launch_training(TASK, replace(config, log_root=str(output)))


def run_all(output, smoke):
    output.mkdir(parents=True, exist_ok=False)
    checkpoints = (1, 2, 3) if smoke else (1499, 1750, 2249)
    checkpoint = None
    for stage, step in zip(("contact", "fixed", "world"), checkpoints, strict=True):
        stage_dir = output / stage
        command = [sys.executable, __file__, str(stage_dir), "--stage", stage]
        if checkpoint is not None:
            command += ["--checkpoint", str(checkpoint)]
        if smoke:
            command.append("--smoke")
        subprocess.run(command, check=True)
        candidates = list(stage_dir.glob(f"g1_velocity/*_{stage}/model_{step}.pt"))
        if len(candidates) != 1 or not candidates[0].stat().st_size:
            raise RuntimeError(f"Expected a single model_{step}.pt under {stage_dir}")
        checkpoint = candidates[0]
    final = output / checkpoint.name
    final.symlink_to(checkpoint.relative_to(output))
    print(f"Final checkpoint {final}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument(
        "--stage", choices=("all", "contact", "fixed", "world"), default="all"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Input for the fixed or world stage"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Run each stage for two updates"
    )
    args = parser.parse_args()
    if (args.stage in {"fixed", "world"}) != (args.checkpoint is not None):
        parser.error("--checkpoint is required for fixed and world stages only")
    checkpoint = None
    if args.checkpoint is not None:
        checkpoint = args.checkpoint.resolve()
        if not checkpoint.is_file():
            parser.error(f"Checkpoint not found: {checkpoint}")
    output = args.output.resolve()
    if args.stage == "all":
        run_all(output, args.smoke)
    else:
        train_stage(args.stage, output, checkpoint, args.smoke)


if __name__ == "__main__":
    main()
