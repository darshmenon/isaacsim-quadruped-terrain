# isaacsim-quadruped-terrain

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-4.x-76b900?logo=nvidia)](https://developer.nvidia.com/isaac-sim)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)

Reinforcement learning for ANYmal C quadruped locomotion across multiple terrain types in **NVIDIA Isaac Sim**, using **PPO** (Stable Baselines 3) with a custom gym environment backed by the Isaac Sim physics engine.

---

## What it does

- Trains a PPO policy to walk an ANYmal C quadruped forward
- Six terrain lanes built once per run — **flat**, **slope**, **stairs**, **rubble**, **bumps**, **slope_rubble** (rubble scattered on the incline) — with a random lane picked each episode
- Variable impedance control: the policy outputs per-joint stiffness/damping alongside position targets, so it can soften on impact (stairs/rubble) and stiffen for a stable stance
- Reward: velocity tracking + staying upright, penalized for jerky actions/gain changes and falling
- Saves checkpoints every 50k steps; best model picked by evaluating between training chunks (not via a mid-rollout callback — see note below)
- Runs trained policies in visual or headless mode

---

## Isaac Lab quick check: ANYmal-D flat walking (Isaac Sim 4.5 / Isaac Lab 2.1, headless)

![ANYmal-D walking in Isaac Lab](docs/anymal_d_isaaclab_walk.gif)

Same recipe on other robots: Unitree Go2 (300 iterations, about 4 minutes, mean reward -0.54 to 29.0) and Boston Dynamics Spot (300 iterations, about 14 minutes, mean reward to 217.6).

![Go2 walking](docs/go2_flat_walk.gif)
![Spot walking](docs/spot_flat_walk.gif)

Trained with Isaac Lab's built-in `Isaac-Velocity-Flat-Anymal-D-v0` and `rsl_rl` PPO (2048 environments, 250 iterations, about 6 minutes on an RTX 3500 Ada). Mean reward went from -0.73 to 11.74. `scripts/train_play_record.sh` trains a task, plays it back with video and writes an MP4 and a GIF:

```bash
# from the Isaac Lab clone, with the Isaac env active
scripts/train_play_record.sh anymal_d Isaac-Velocity-Flat-Anymal-D-v0 Isaac-Velocity-Flat-Anymal-D-Play-v0 2048 250
```
This is separate from the terrain and impedance work above, which uses its own environment.

## Structure

```
isaacsim-quadruped-terrain/
├── train.py                   # PPO training entry point
├── run_policy.py               # Load and visualize a trained policy
├── envs/
│   └── anymal_terrain_env.py   # ANYmal C multi-terrain gym environment
├── configs/
│   └── ppo_terrain.yaml        # Hyperparameters and env config
├── models/                     # Saved policy checkpoints (gitignored)
└── logs/                       # TensorBoard training logs
```

---

## Requirements

- NVIDIA Isaac Sim 4.x (via Omniverse launcher or pip install)
- Python 3.10+
- CUDA-capable GPU

```bash
pip install -r requirements.txt
```

---

## Train

```bash
# Headless (faster)
python train.py --headless --timesteps 1000000

# With GUI
python train.py --timesteps 500000

# Custom config
python train.py --headless --config configs/ppo_terrain.yaml
```

Checkpoints saved to `models/`. Best model: `models/best_model.zip`.

---

## Run a Trained Policy

```bash
python run_policy.py --model models/best_model.zip --episodes 10

# Headless inference
python run_policy.py --model models/best_model.zip --headless
```

---

## Config

Edit `configs/ppo_terrain.yaml` to tune hyperparameters:

```yaml
policy: MlpPolicy
learning_rate: 0.0003
n_steps: 2048
batch_size: 256
n_epochs: 10
gamma: 0.99
gae_lambda: 0.95
clip_range: 0.2
ent_coef: 0.0
eval_freq: 20000
n_eval_episodes: 5

env:
  action_scale: 0.5
  target_velocity: 1.0
  vel_tracking_sigma: 0.5
  forward_vel_weight: 1.0
  upright_weight: 0.5
  alive_bonus: 0.5
  action_rate_weight: 0.01
  joint_vel_weight: 0.0005
  ang_vel_weight: 0.02
  fall_penalty: 20.0
  kp_scale_min: 0.2   # impedance: per-joint stiffness range, as a multiple
  kp_scale_max: 2.0   # of the USD asset's nominal kp
  kd_scale_min: 0.2   # impedance: per-joint damping range, as a multiple
  kd_scale_max: 2.0   # of the USD asset's nominal kd
  max_episode_steps: 1000
```

---

## Resume Training

```bash
python train.py --headless --resume models/anymal_terrain_final.zip --timesteps 300000
```

> Checkpoints are tied to the env's observation/action space. Since the
> impedance-control change enlarged the action space (12 → 36 dims: position
> + stiffness + damping per joint), checkpoints saved before that change
> can't be resumed — start a fresh run instead.
>
> Same applies to the two new terrain lanes (`bumps`, `slope_rubble`): the
> lane one-hot in the observation grew from 4 to 6 dims, so checkpoints
> saved before this change can't be resumed either.

---

## Note: Evaluation Timing

Earlier versions used SB3's `EvalCallback`, which checks `eval_freq` after
*every* training step — including mid-rollout. Since the eval and training
envs are necessarily the same live Isaac Sim instance (only one `World` can
exist per process), a mid-rollout eval would reset/step the shared
simulation out from under an in-progress training episode, corrupting the
next recorded transition. `train.py` now trains in `eval_freq`-sized chunks
and only evaluates between chunks, when no rollout is in flight.

---

## Author

**darshmenon** — [github.com/darshmenon](https://github.com/darshmenon)
