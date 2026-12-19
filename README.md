# isaacsim-quadruped-terrain

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-4.x-76b900?logo=nvidia)](https://developer.nvidia.com/isaac-sim)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)

Reinforcement learning for ANYmal C quadruped locomotion across multiple terrain types in **NVIDIA Isaac Sim**, using **PPO** (Stable Baselines 3) with a custom gym environment backed by the Isaac Sim physics engine.

---

<details>
<summary><strong>Contents</strong></summary>

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Status](#status-read-this-first)
- [Isaac Lab quick check](#isaac-lab-21-quick-check-stock-flat-ground-walking-headless)
- [Structure](#structure)
- [Requirements](#requirements)
- [Train](#train)
- [Run a Trained Policy](#run-a-trained-policy)
- [Config](#config)
- [Resume Training](#resume-training)
- [Note: Evaluation Timing](#note-evaluation-timing)
- [Status and limits](#status-and-limits)
- [Author](#author)

</details>

## What it does

- Trains a PPO policy to walk an ANYmal C quadruped forward
- Six terrain lanes built once per run — **flat**, **slope**, **stairs**, **rubble**, **bumps**, **slope_rubble** (rubble scattered on the incline) — with a random lane picked each episode
- Variable impedance control: the policy outputs per-joint stiffness/damping alongside position targets, so it can soften on impact (stairs/rubble) and stiffen for a stable stance
- Reward: velocity tracking + staying upright, penalized for jerky actions/gain changes and falling
- Saves checkpoints every 50k steps; best model picked by evaluating between training chunks (not via a mid-rollout callback — see note below)
- Runs trained policies with or without a window

---

## Architecture

![Architecture of training: config, train.py, the Isaac Sim environment, the PPO policy and variable impedance, with saved models and evaluation scripts](docs/architecture.svg)

## Status (read this first)

- The custom PPO environment in this repo (`envs/anymal_terrain_env.py`, ANYmal C, six terrain lanes, variable impedance) is here to run, but **no trained model and no results table are committed**. `models/best_model.zip`, used in the commands below, does not exist until you train one. I did not re-run this training for this update, so no terrain result is claimed.
- The Isaac Lab clips further down are a **different thing**: Isaac Lab's stock flat-ground tasks (ANYmal-D, Go2, Spot), not the terrain environment above.

---

## Isaac Lab 2.1 quick check: stock flat-ground walking (headless)

Isaac Lab's built-in `Isaac-Velocity-Flat-*` tasks with `rsl_rl` PPO, 2048 environments, one seed, last-training-iteration numbers (no separate evaluation):

| Robot | Iterations (time) | Mean reward | Velocity error xy (m/s) | `base_contact` terminations per reset step (a log value, not a fall rate) |
|---|---|---|---|---|
| ANYmal-D | 250 (6 min 40 s) | 11.7 | 0.53 | 0.375, the highest of all runs |
| Unitree Go2 | 300 (4 min) | 29.0 | 0.28 | none |
| Spot | 500 (resumed after a reboot) | 229.8 | **1.28** | some falls (episodes 886 of 1000 steps) |
| Go2, rough terrain (`Isaac-Velocity-Rough-Unitree-Go2-v0`, 1024 envs) | 400 | 9.8 | **1.33** | 0 at the end; average terrain level only 0.27 |

Rewards are not comparable across robots. Spot still follows the commanded speed badly (1.28 m/s error after a longer second run) and falls in some episodes. ANYmal-D was stopped early. Flat ground only. Full details and caveats: [isaac-sim-robots](https://github.com/darshmenon/isaac-sim-robots). The Go2 rough run tracks the command poorly (1.33 m/s error) and mostly stays on easy terrain levels; its clip is the best of four robots I looked at, not typical. The same repo also has Cassie, Unitree H1 and G1 (bipeds).

| ANYmal-D | Go2 | Spot |
|:-:|:-:|:-:|
| <img src="docs/anymal_d_isaaclab_walk.gif" width="260"> | <img src="docs/go2_flat_walk.gif" width="260"> | <img src="docs/spot_flat_walk.gif" width="260"> |

| Go2 on rough terrain |
|:-:|
| <img src="docs/go2_rough_walk.gif" width="260"> |

```bash
# from the Isaac Lab clone, with the Isaac env active
scripts/train_play_record.sh anymal_d Isaac-Velocity-Flat-Anymal-D-v0 Isaac-Velocity-Flat-Anymal-D-Play-v0 2048 250
```
Related: [quadruped-robotics-stack](https://github.com/darshmenon/quadruped-robotics-stack) (Go2 in MuJoCo and Gazebo) and [rosnav](https://github.com/darshmenon/rosnav) (Nav2 for the ROS 2 side).

---

## Structure

```
isaacsim-quadruped-terrain/
├── train.py                     # PPO training entry point (Isaac Sim ANYmal C terrain)
├── run_policy.py                # Load and visualize a trained policy
├── queued_start.sh              # Wait for another GPU job, then resume training
├── envs/
│   ├── anymal_terrain_env.py    # ANYmal C multi-terrain gym environment
│   ├── msd_compliance.py        # Mass-spring-damper impedance model
│   └── mujoco_quad_env.py       # MuJoCo toy quadruped environment
├── configs/ppo_terrain.yaml     # Hyperparameters and env config
├── analyze_impedance.py         # Motor torque and foot contact force estimates
├── eval_impedance_ab.py         # Fixed gain vs variable impedance, per terrain lane
├── visualize_motor_stress.py    # Plots from the impedance analysis CSV
├── demo_fk.py                   # Forward kinematics snapshot across terrain lanes
├── premiere_demo.py             # Isaac Sim impedance A/B showcase
├── run_mujoco_demo.py           # MuJoCo toy quadruped: open-loop trot + impedance A/B
├── assets/quad_toy.xml          # Toy quadruped model for MuJoCo
├── ros2_bridge/                 # Publish joint states to ROS 2 (see its README)
├── scripts/train_play_record.sh # Isaac Lab train, play, record helper
├── docs/                        # Recorded GIFs used in this README, and architecture.svg
├── tests/                       # Lane one-hot checks on the MuJoCo toy env (CPU only)
├── STATUS.md, SIM_COVERAGE.md   # Notes on impedance results and simulator options
├── models/                      # Saved checkpoints (gitignored)
└── logs/                        # TensorBoard logs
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
# Train
python train.py --timesteps 1000000

# Shorter run
python train.py --timesteps 500000

# Custom config
python train.py --config configs/ppo_terrain.yaml
```

Checkpoints saved to `models/`. Best model: `models/best_model.zip`.

---

## Run a Trained Policy

```bash
python run_policy.py --model models/best_model.zip --episodes 10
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
python train.py --resume models/anymal_terrain_final.zip --timesteps 300000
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


## Status and limits

- **No results table yet.** Mean reward and fall rate per terrain lane have not been measured, so this README makes no performance claim.
- **Not done:** retraining on all six lanes and evaluating each lane (including `bumps` and `slope_rubble`), a fixed-gain against variable-impedance comparison on the same seeds (`eval_impedance_ab.py` exists), and a demo clip per terrain. All three need Isaac Sim and a GPU.
- **Tests cover the MuJoCo toy environment only** (`tests/test_lane_onehot.py`): lane one-hot and a finite step reward. The Isaac reward code is not covered.
- **Old checkpoints do not resume.** Checkpoints saved before the 12-to-36 action change or the six-lane observation cannot be resumed.

## Author

**darshmenon** — [github.com/darshmenon](https://github.com/darshmenon)
