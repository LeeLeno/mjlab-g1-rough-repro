"""The mjlab entry point registers a single G1 Rough reproduction task."""

from mjlab.tasks.registry import register_mjlab_task

from . import TASK_ID
from .env_cfg import rough_env_cfg
from .rl_cfg import rough_runner_cfg
from .runner import G1RoughRunner

register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=rough_env_cfg(),
    play_env_cfg=rough_env_cfg(play=True),
    rl_cfg=rough_runner_cfg(),
    runner_cls=G1RoughRunner,
)
