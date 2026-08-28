# isaacsim-quadruped-terrain

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-4.x-76b900?logo=nvidia)](https://developer.nvidia.com/isaac-sim)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)

Reinforcement learning for ANYmal C quadruped locomotion across multiple terrain types in **NVIDIA Isaac Sim**, using **PPO** (Stable Baselines 3) with a custom gym environment backed by the Isaac Sim physics engine.

---

## What it does

- Trains a PPO policy to walk an ANYmal C quadruped forward
- Four terrain lanes built once per run — **flat**, **slope**, **stairs**, **rubble** — with a random lane picked each episode
- Reward: forward velocity + staying upright, penalized for jerky actions and falling
- Saves checkpoints every 50k steps; best model saved automatically via `EvalCallback`
- Runs trained policies in visual or headless mode

---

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
  max_episode_steps: 1000
```

---

## Resume Training

```bash
python train.py --headless --resume models/anymal_terrain_final.zip --timesteps 300000
```

---

## Author

**darshmenon** — [github.com/darshmenon](https://github.com/darshmenon)
