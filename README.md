# Unitree G1 Rough terrain reproduction

This mjlab plugin registers `Mjlab-Velocity-Rough-Unitree-G1-Repro`, a
single Unitree G1 locomotion task. Its PPO policy uses a 187-value
ray-cast height scan alongside proprioception. The final stage trains
forward walking at 0.6 m/s along the robot's heading at episode reset.

## 克隆后用 mjlab 原生命令启动

需要 `uv`、Linux x86-64 和一张驱动支持 CUDA 13 的 NVIDIA 显卡。依次执行以下命令即可安装依赖、确认任务已注册并启动默认训练。

```bash
git clone https://github.com/LeeLeno/mjlab-g1-rough-repro.git
cd mjlab-g1-rough-repro
uv sync --locked
uv run --locked list-envs --keyword G1-Repro
CUDA_VISIBLE_DEVICES=0 uv run --locked train Mjlab-Velocity-Rough-Unitree-G1-Repro
```

将 `CUDA_VISIBLE_DEVICES=0` 中的 `0` 改为可用的 GPU 编号。训练会自动完成三个阶段，并在终端打印最终权重 `model_2249.pt` 的路径。

全量复现的曲线、用时和设备见 [训练记录](results/README.md)。

### Reference environment and training stages

Use Linux x86-64, `uv`, and one NVIDIA GPU with a CUDA 13-compatible
driver. The reference run used an RTX 5090. The lockfile pins Python
packages to the reference versions, including mjlab commit
[`033ae22a2`](https://github.com/mujocolab/mjlab/tree/033ae22a2c7a30a25a6fa77b16c113ed88dd1b55),
MuJoCo and MuJoCo Warp 3.11.0, Warp 1.14.0, RSL-RL 5.5.1, and PyTorch
2.14.0 with CUDA 13.0. `.python-version` selects CPython 3.13.15.

The package registers its task through mjlab's `mjlab.tasks` entry point.
Task registration, environment and PPO defaults, and checkpoint hand-offs
live in `src/mjlab_g1_rough_repro/`. The task reuses mjlab's G1 robot,
terrain generator and ray-cast sensor.

The native `train` command uses 4,096 environments and seed 42 by default.
It runs the three stages in order and resumes the complete PPO checkpoint
at each hand-off, including optimizer state and iteration count.

| Stage | PPO updates | Output | Training configuration |
| --- | ---: | --- | --- |
| Contact termination | 1,500 | `model_1499.pt` | Keep the upstream commands. End an episode when a hip or the pelvis contacts terrain above 10 N. |
| Fixed body-frame speed | 252 | `fixed/model_1750.pt` | Command +0.6 m/s forward, with zero lateral speed and yaw rate. Disable the velocity-command curriculum and raise the linear tracking reward weight from 2 to 4. |
| World-frame speed and heading | 500 | `world/model_2249.pt` | Track the initial heading in world coordinates. Use yaw-rate feedback with gain 1 and a limit of ±0.6 rad/s. |

The terminal prints the final checkpoint path. By default it is
`logs/rsl_rl/g1_rough_repro/<timestamp>_contact/world/model_2249.pt`. Each
stage writes its own configuration and TensorBoard events. Run
`uv run --locked tensorboard --logdir logs/rsl_rl/g1_rough_repro` to view
all three stages.

### Quick check and playback

Run two PPO updates per stage on 32 environments to exercise the native
entry point and both checkpoint transfers.

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked train Mjlab-Velocity-Rough-Unitree-G1-Repro \
  --log-root logs/smoke --env.scene.num-envs 32 \
  --agent.max-iterations 2 --agent.fixed-iterations 2 \
  --agent.world-iterations 2 --agent.save-interval 1
```

Set `CHECKPOINT` to the final checkpoint path printed by training.
`play` uses one environment and the final stage's world-frame command.

```bash
uv run --locked play Mjlab-Velocity-Rough-Unitree-G1-Repro --checkpoint-file "$CHECKPOINT"
uv run --locked g1-rough-eval "$CHECKPOINT" evaluation.json
```

You can replay only the last 500 updates with a full fixed-stage checkpoint.
Use a fresh output directory.

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked python -m mjlab_g1_rough_repro.training \
  world /path/to/model_1750.pt logs/world-replay
```

## Check slope walking

The benchmark uses 32 trials each on flat terrain, `hf_pyramid_slope` and
`hf_pyramid_slope_inv`, with terrain difficulty 0.30 and evaluation seed
1729. Each trial commands +0.6 m/s for 5 seconds. A trial passes if the
robot survives and travels at least 2.4 m along its initial heading.

| Reference checkpoint | Flat | Pyramid slope | Inverted pyramid slope | Total |
| --- | ---: | ---: | ---: | ---: |
| Fresh locked environment, all three stages from scratch | 32/32 | 24/32 | 32/32 | **88/96** |
| Tuned `model_2249.pt` | 32/32 | 20/32 | 32/32 | **84/96** |
| Repeat of final 500 updates from `model_1750.pt` | 30/32 | 16/32 | 30/32 | **76/96** |
| Official default `model_29999.pt` | 7/32 | 15/32 | 0/32 | **22/96** |

The from-scratch run completed all three stages and saved `model_2249.pt`.
All 96 trials survived. Mean forward progress was 2.64 m on flat ground,
2.49 m on the pyramid slope, and 2.70 m on the inverted slope.

Rerunning `g1-rough-eval` on the original tuned and default checkpoints
gave **83/96** and **21/96**, respectively. These results cover one training
seed. The benchmark uses the upstream evaluation terminations. The tuned runs
use world-frame velocity and heading feedback. The default run uses a body-frame
velocity command and zero commanded yaw rate. The shared score uses distance
projected along the initial heading, so walking in a circle earns less forward
progress.

## Recreate the 30,000-update upstream control

The 30k comparison used the upstream task `Mjlab-Velocity-Rough-Unitree-G1`
at mjlab commit [`447b0edb`](https://github.com/mujocolab/mjlab/tree/447b0edb93844cc6ea25ff1a0aab8dd8ee173730),
with MuJoCo Warp 4.0.1, 4,096 environments and seed 42. Run this control
in a separate checkout with its own lockfile.

```bash
git clone https://github.com/mujocolab/mjlab.git mjlab-default
git -C mjlab-default checkout --detach 447b0edb93844cc6ea25ff1a0aab8dd8ee173730
cd mjlab-default
uv sync --locked --no-dev --extra cu130 --python 3.13.15
CUDA_VISIBLE_DEVICES=0 uv run --locked train Mjlab-Velocity-Rough-Unitree-G1 \
  --env.scene.num-envs 4096 --agent.seed 42 --agent.max-iterations 30000 \
  --agent.logger tensorboard --agent.save-interval 500
```

From this plugin repository, pass the upstream `model_29999.pt` to
`uv run --locked g1-rough-eval "$CHECKPOINT" baseline.json --command-frame body`.
