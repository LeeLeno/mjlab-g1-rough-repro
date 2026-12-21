"""Run the native first stage and hand off to fresh training processes."""

import os
import sys
from pathlib import Path

from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from . import TASK_ID


class G1RoughRunner(VelocityOnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        self.phase = train_cfg.pop("recipe_phase")
        self.cli_args = train_cfg.pop("recipe_cli_args")
        self.full_recipe = train_cfg.pop("full_recipe")
        self.fixed_iterations = train_cfg.pop("fixed_iterations")
        self.world_iterations = train_cfg.pop("world_iterations")
        self.phase_dir = Path(log_dir).resolve() if log_dir is not None else None
        super().__init__(env, train_cfg, log_dir, device)

    def learn(
        self, num_learning_iterations: int, init_at_random_ep_len: bool = False
    ) -> None:
        if self.full_recipe:
            if (
                self.phase_dir is None
                or self.is_distributed
                or not str(self.device).startswith("cuda")
            ):
                raise ValueError("The full G1 Rough recipe requires logging and one CUDA GPU.")
            if min(num_learning_iterations, self.fixed_iterations, self.world_iterations) < 1:
                raise ValueError("All three recipe phases require at least one PPO update.")

        super().learn(num_learning_iterations, init_at_random_ep_len)
        if not self.full_recipe:
            return

        assert self.phase_dir is not None
        checkpoint = self.phase_dir / f"model_{self.current_learning_iteration}.pt"
        if not checkpoint.is_file() or not checkpoint.stat().st_size:
            raise RuntimeError(f"Missing {self.phase} checkpoint: {checkpoint}")

        if self.phase == "world":
            print(f"Final G1 Rough checkpoint: {checkpoint}", flush=True)
            return

        if self.phase == "contact":
            next_phase = "fixed"
            run_dir = self.phase_dir
            # Native train parses all overrides following the task ID.
            if sys.argv[1:2] == [TASK_ID]:
                self.cli_args = tuple(sys.argv[2:])
        else:
            next_phase = "world"
            run_dir = self.phase_dir.parent

        # Relaunch with a fresh environment and CUDA context, restoring the exact
        # checkpoint through mjlab's normal resume path.
        self.env.close()
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(
            sys.executable,
            [
                sys.executable, "-m", "mjlab_g1_rough_repro.training",
                next_phase, str(checkpoint), str(run_dir), *self.cli_args,
            ],
        )
