# Unitree G1 Rough terrain reproduction

This example trains `Mjlab-Velocity-Rough-Unitree-G1` with PPO and the
upstream G1 Rough terrain curriculum. The policy receives a 187-value
ray-cast height scan along with the standard proprioceptive observations.
The tuned recipe targets forward walking at **0.6 m/s** along the heading
at the start of each episode.

## Train from scratch

The reference runs used Linux, one NVIDIA RTX 5090, 4,096 environments,
training seed 42, CPython 3.13.15, and mjlab commit
[`033ae22a2`](https://github.com/mujocolab/mjlab/tree/033ae22a2c7a30a25a6fa77b16c113ed88dd1b55).
The upstream lockfile selects MuJoCo and MuJoCo Warp 3.11.0, Warp 1.14.0,
RSL-RL 5.5.1, and PyTorch 2.14.0 with CUDA 13.0.

Clone this repository and choose an available GPU index and a new working
directory. The commands use `uv` and a CUDA 13-compatible driver.

```bash
git clone https://github.com/LeeLeno/mjlab-g1-rough-repro.git
cd mjlab-g1-rough-repro
REPRO="$PWD"
WORK="$HOME/g1-rough-reproduction"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
mkdir -p "$WORK"
git clone https://github.com/mujocolab/mjlab.git "$WORK/mjlab"
git -C "$WORK/mjlab" checkout --detach 033ae22a2c7a30a25a6fa77b16c113ed88dd1b55
cd "$WORK/mjlab"
uv sync --locked --no-dev --extra cu130 --python 3.13.15
uv run --no-sync python "$REPRO/train.py" "$WORK/tuned"
uv run --no-sync python "$REPRO/evaluate.py" \
  "$WORK/tuned/model_2249.pt" "$WORK/tuned/evaluation.json"
```

Use `train.py "$WORK/smoke" --smoke` for a quick check of imports, GPU
execution, and checkpoint hand-off. The smoke run uses 32 environments and
two updates per stage.

| Stage | PPO updates | Checkpoint used next | Training configuration |
| --- | ---: | --- | --- |
| Contact termination | 1,500 | `model_1499.pt` | Keep the upstream commands. End the episode on hip or pelvis contact with terrain above 10 N. |
| Fixed body-frame speed | 252 | `model_1750.pt` | Resume the contact-stage checkpoint. Set forward speed to +0.6 m/s, lateral speed and yaw rate to zero, disable the velocity-command curriculum, and increase the linear tracking reward weight from 2 to 4. |
| World-frame speed and heading | 500 | `model_2249.pt` | Resume the fixed-speed checkpoint. Keep the velocity target aligned with the startup heading in world coordinates. Apply yaw-rate feedback with gain 1 and a limit of ±0.6 rad/s. |

The stage hand-off uses the upstream full training checkpoint, including
the optimizer and iteration counter. The fixed-speed reference run
continued past update 1,750 during exploration. This recipe stops that stage
at its selected checkpoint. Each stage has a separate TensorBoard directory
under `"$WORK/tuned"`.

To repeat the final 500 updates from an existing fixed-speed stage checkpoint,
pass that checkpoint to the world-frame stage explicitly.

```bash
uv run --no-sync python "$REPRO/train.py" "$WORK/world-replay" \
  --stage world --checkpoint /path/to/model_1750.pt
CHECKPOINT=$(find "$WORK/world-replay" -name model_2249.pt -type f)
uv run --no-sync python "$REPRO/evaluate.py" "$CHECKPOINT" \
  "$WORK/world-replay/evaluation.json"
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

Rerunning the evaluation script on the original tuned and default checkpoints
gave **83/96** and **21/96**, respectively. These results cover one training
seed. The benchmark uses the upstream evaluation terminations. The tuned runs
use world-frame velocity and heading feedback. The default run uses a body-frame
velocity command and zero commanded yaw rate. The shared score uses distance
projected along the initial heading, so walking in a circle earns less forward
progress.

## Recreate the 30,000-update upstream control

The default 30k comparison used mjlab commit
[`447b0edb`](https://github.com/mujocolab/mjlab/tree/447b0edb93844cc6ea25ff1a0aab8dd8ee173730)
and its own lockfile with MuJoCo Warp 4.0.1. The upstream command trains
the default task with 4,096 environments from seed 42.

```bash
git -C "$WORK/mjlab" worktree add --detach "$WORK/mjlab-default" \
  447b0edb93844cc6ea25ff1a0aab8dd8ee173730
cd "$WORK/mjlab-default"
uv sync --locked --no-dev --extra cu130 --python 3.13.15
uv run --no-sync train Mjlab-Velocity-Rough-Unitree-G1 \
  --env.scene.num-envs 4096 --agent.seed 42 --agent.max-iterations 30000 \
  --agent.logger tensorboard --agent.save-interval 500 --log-root "$WORK/default"
CHECKPOINT=$(find "$WORK/default" -name model_29999.pt -type f)
uv run --no-sync python "$REPRO/evaluate.py" "$CHECKPOINT" \
  "$WORK/default/evaluation.json" --command-frame body
```
