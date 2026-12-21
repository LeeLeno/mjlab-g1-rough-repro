"""Continue the G1 Rough recipe from a local mjlab training checkpoint."""

import os
import re
import sys
from dataclasses import replace
from pathlib import Path

import tyro
from mjlab import TYRO_FLAGS
from mjlab.scripts.train import TrainConfig, run_train

from . import TASK_ID
from .env_cfg import set_fixed_speed
from .rl_cfg import ContinuationPhase, G1RoughRunnerCfg


def continue_training(
    phase: ContinuationPhase, checkpoint: Path, run_dir: Path, cli_args: list[str]
) -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to a single GPU for checkpoint replay.")

    cfg = TrainConfig.from_task(TASK_ID)
    if cli_args:
        cfg = tyro.cli(TrainConfig, args=cli_args, default=cfg, config=TYRO_FLAGS)
    agent = cfg.agent
    assert isinstance(agent, G1RoughRunnerCfg)

    set_fixed_speed(cfg.env, world_frame=phase == "world")
    agent.recipe_phase = phase
    agent.recipe_cli_args = tuple(cli_args)
    agent.max_iterations = (
        agent.world_iterations if phase == "world" else agent.fixed_iterations
    )
    agent.save_interval = min(250, agent.save_interval)
    agent.run_name = phase
    agent.resume = True

    stage_dir = run_dir / phase
    stage_dir.mkdir(parents=True, exist_ok=False)
    reference = run_dir / f".{phase}-input"
    reference.mkdir()
    (reference / checkpoint.name).symlink_to(checkpoint)
    agent.load_run = rf"^{re.escape(reference.name)}$"
    agent.load_checkpoint = rf"^{re.escape(checkpoint.name)}$"

    # Preserve the GPU selected by native train and use the previous local checkpoint.
    run_train(TASK_ID, replace(cfg, wandb_run_path=None), stage_dir)


def main() -> None:
    if len(sys.argv) < 4 or sys.argv[1] not in {"fixed", "world"}:
        raise SystemExit(
            f"Usage: {__package__}.training {{fixed,world}} CHECKPOINT RUN_DIR [train options]"
        )
    phase, previous, output, *cli_args = sys.argv[1:]
    next_phase: ContinuationPhase = "fixed" if phase == "fixed" else "world"
    checkpoint = Path(previous).resolve()
    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint is not a file: {checkpoint}")
    continue_training(next_phase, checkpoint, Path(output).resolve(), cli_args)


if __name__ == "__main__":
    main()
