"""PPO defaults and stage budgets for the registered task."""

from dataclasses import dataclass, fields
from typing import Literal

from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from tyro.conf import Suppress

ContinuationPhase = Literal["fixed", "world"]
RecipePhase = Literal["contact", ContinuationPhase]


@dataclass
class G1RoughRunnerCfg(RslRlOnPolicyRunnerCfg):
    max_iterations: int = 1500
    """PPO updates in the contact phase."""
    fixed_iterations: int = 252
    """PPO updates in the fixed body-frame speed phase."""
    world_iterations: int = 500
    """PPO updates in the world-frame speed and heading phase."""
    full_recipe: bool = True
    """Continue into fixed-speed and heading training after the contact phase."""
    recipe_phase: Suppress[RecipePhase] = "contact"
    recipe_cli_args: Suppress[tuple[str, ...]] = ()


def rough_runner_cfg() -> G1RoughRunnerCfg:
    base = unitree_g1_ppo_runner_cfg()
    kwargs = {field.name: getattr(base, field.name) for field in fields(base)}
    kwargs.update(
        seed=42,
        logger="tensorboard",
        experiment_name="g1_rough_repro",
        run_name="contact",
        max_iterations=1500,
        save_interval=500,
    )
    return G1RoughRunnerCfg(**kwargs)
