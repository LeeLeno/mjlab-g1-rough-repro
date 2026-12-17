"""Benchmark a G1 Rough checkpoint on flat terrain and both pyramid slopes."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import mjlab.tasks  # noqa: F401  # Registers the upstream Rough task.
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Velocity-Rough-Unitree-G1"
TERRAINS = ("flat", "hf_pyramid_slope", "hf_pyramid_slope_inv")
TARGET_SPEED = 0.6
DURATION = 5.0
ENVS_PER_TERRAIN = 32
DIFFICULTY = 0.30
SEED = 1729


def evaluate(checkpoint: Path, command_frame: str) -> dict:
    torch.manual_seed(SEED)
    cfg = load_env_cfg(TASK, play=True)
    agent_cfg = load_rl_cfg(TASK)
    agent_cfg.logger = "tensorboard"
    cfg.seed = SEED
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 256)
    cfg.scene.num_envs = len(TERRAINS) * ENVS_PER_TERRAIN
    cfg.events.pop("randomize_terrain", None)
    cfg.events["reset_base"].params["pose_range"]["yaw"] = (0.0, 0.0)

    terrain = cfg.scene.terrain
    generator = terrain.terrain_generator
    generator.seed = SEED
    generator.curriculum = True
    generator.num_rows = 1
    generator.num_cols = len(TERRAINS)
    generator.difficulty_range = (DIFFICULTY, DIFFICULTY)
    generator.sub_terrains = {name: generator.sub_terrains[name] for name in TERRAINS}
    for sub_terrain in generator.sub_terrains.values():
        sub_terrain.proportion = 1.0

    world_frame = command_frame == "world"
    command = cfg.commands["twist"]
    command.rel_standing_envs = 0.0
    command.rel_heading_envs = float(world_frame)
    command.rel_forward_envs = 0.0
    command.rel_world_envs = float(world_frame)
    command.heading_command = world_frame
    if world_frame:
        command.heading_control_stiffness = 1.0
    command.ranges.heading = (0.0, 0.0) if world_frame else None
    command.ranges.lin_vel_x = (TARGET_SPEED, TARGET_SPEED)
    command.ranges.lin_vel_y = (0.0, 0.0)
    command.ranges.ang_vel_z = (-0.6, 0.6) if world_frame else (0.0, 0.0)
    command.resampling_time_range = (DURATION * 2, DURATION * 2)

    device = "cuda:0"
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    try:
        runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
        runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
        runner.load(
            str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device
        )
        policy = runner.get_inference_policy(device=device)
        robot = env.scene["robot"]
        with torch.inference_mode():
            obs = wrapped.get_observations()
            initial_pos = robot.data.root_link_pos_w[:, :2].clone()
            heading = robot.data.heading_w.clone()
            direction = torch.stack((heading.cos(), heading.sin()), dim=-1)
            lateral_direction = torch.stack((-heading.sin(), heading.cos()), dim=-1)
            types = env.scene.terrain.terrain_types.clone()
            alive = torch.ones(cfg.scene.num_envs, dtype=torch.bool, device=device)
            sum_squared_error = torch.zeros(cfg.scene.num_envs, device=device)
            sum_body_vx = torch.zeros_like(sum_squared_error)
            sample_count = torch.zeros_like(sum_squared_error)
            progress = torch.zeros_like(sum_squared_error)
            lateral_progress = torch.zeros_like(progress)
            yaw_error = torch.zeros_like(progress)
            spawn_origin_z = env.scene.env_origins[:, 2]
            pelvis_height = robot.data.root_link_pos_w[:, 2] - spawn_origin_z
            min_pelvis_height = pelvis_height.clone()
            for _ in range(round(DURATION / env.step_dt)):
                obs, _, done, _ = wrapped.step(policy(obs))
                alive &= ~done.bool()
                body_vx = robot.data.root_link_lin_vel_b[:, 0]
                velocity_error = body_vx - TARGET_SPEED
                sum_squared_error += torch.where(alive, velocity_error.square(), 0.0)
                sum_body_vx += torch.where(alive, body_vx, 0.0)
                sample_count += alive
                displacement = robot.data.root_link_pos_w[:, :2] - initial_pos
                progress = torch.where(
                    alive, (displacement * direction).sum(-1), progress
                )
                lateral_progress = torch.where(
                    alive, (displacement * lateral_direction).sum(-1), lateral_progress
                )
                delta_yaw = robot.data.heading_w - heading
                yaw_error = torch.where(
                    alive,
                    torch.atan2(delta_yaw.sin(), delta_yaw.cos()).abs().rad2deg(),
                    yaw_error,
                )
                pelvis_height = robot.data.root_link_pos_w[:, 2] - spawn_origin_z
                min_pelvis_height = torch.where(
                    alive,
                    torch.minimum(min_pelvis_height, pelvis_height),
                    min_pelvis_height,
                )

            threshold = 0.8 * TARGET_SPEED * DURATION
            results = {}
            for i, name in enumerate(TERRAINS):
                mask = types == i
                count = int(mask.sum().item())
                if count != ENVS_PER_TERRAIN:
                    raise RuntimeError(
                        f"Unexpected terrain allocation for {name}: {count}"
                    )
                passed = alive[mask] & (progress[mask] >= threshold)
                active_samples = sample_count[mask].sum()
                results[name] = {
                    "episodes": count,
                    "survived": int(alive[mask].sum().item()),
                    "passed": int(passed.sum().item()),
                    "mean_projected_progress_m": float(progress[mask].mean().item()),
                    "body_forward_speed_rmse_mps_while_active": float(
                        (sum_squared_error[mask].sum() / active_samples).sqrt().item()
                    )
                    if active_samples.item() > 0
                    else None,
                    "mean_body_vx_mps_while_active": (
                        float(sum_body_vx[mask].sum() / active_samples)
                        if active_samples.item() > 0
                        else None
                    ),
                    "mean_absolute_lateral_displacement_m": float(
                        lateral_progress[mask].abs().mean()
                    ),
                    "mean_absolute_final_yaw_error_deg": float(yaw_error[mask].mean()),
                }
                if name == "flat":
                    survivors = mask & alive
                    results[name]["pelvis_below_0_2m"] = int(
                        (min_pelvis_height[mask] < 0.2).sum().item()
                    )
                    results[name]["final_pelvis_height_m_survivors"] = (
                        float(pelvis_height[survivors].mean())
                        if survivors.any()
                        else None
                    )
        return {
            "task": TASK,
            "checkpoint": checkpoint.name,
            "seed": SEED,
            "target_forward_mps": TARGET_SPEED,
            "duration_s": DURATION,
            "pass_projected_progress_m": threshold,
            "terrain_difficulty": DIFFICULTY,
            "heading_feedback": (
                {"target_yaw_rad": 0.0, "kp": 1.0, "max_abs_yaw_rate_rad_s": 0.6}
                if world_frame
                else None
            ),
            "command_frame": command_frame,
            "terrains": results,
        }
    finally:
        wrapped.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--command-frame", choices=("world", "body"), default="world")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    result = evaluate(args.checkpoint.resolve(), args.command_frame)
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
