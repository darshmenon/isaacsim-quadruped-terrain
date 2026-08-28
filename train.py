#!/usr/bin/env python3
"""Train a PPO policy on the ANYmal C multi-terrain locomotion task in Isaac Sim.

Usage
-----
    python train.py [--headless] [--timesteps 1000000] [--config configs/ppo_terrain.yaml]

Isaac Sim's SimulationApp MUST be created before any omni/isaacsim imports,
so this file handles that at the very top.
"""

import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true", help="Run without GUI")
parser.add_argument("--timesteps", type=int, default=1_000_000)
parser.add_argument("--config", default="configs/ppo_terrain.yaml")
parser.add_argument("--resume", default=None, help="Path to a checkpoint to continue training from")
args, unknown = parser.parse_known_args()

# --- Launch Isaac Sim (must happen before all other imports) ---------------
from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": args.headless})
# ---------------------------------------------------------------------------

import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

from envs.anymal_terrain_env import AnymalTerrainEnv

LOG_DIR = "logs"
MODEL_DIR = "models"
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Load config
with open(args.config) as f:
    cfg = yaml.safe_load(f)
env_cfg = cfg.get("env", {})

# Build env
env = AnymalTerrainEnv(
    render_mode="human" if not args.headless else None,
    action_scale=env_cfg.get("action_scale", 0.5),
    target_velocity=env_cfg.get("target_velocity", 1.0),
    vel_tracking_sigma=env_cfg.get("vel_tracking_sigma", 0.5),
    forward_vel_weight=env_cfg.get("forward_vel_weight", 1.0),
    upright_weight=env_cfg.get("upright_weight", 0.5),
    alive_bonus=env_cfg.get("alive_bonus", 0.5),
    action_rate_weight=env_cfg.get("action_rate_weight", 0.01),
    joint_vel_weight=env_cfg.get("joint_vel_weight", 0.0005),
    ang_vel_weight=env_cfg.get("ang_vel_weight", 0.02),
    fall_penalty=env_cfg.get("fall_penalty", 20.0),
    max_episode_steps=env_cfg.get("max_episode_steps", 1000),
)

print("Checking environment...")
check_env(env, warn=True)

# Isaac Sim's World is a process-wide singleton (one USD stage), so a second
# AnymalTerrainEnv can't build its own robot/terrain without colliding with
# the training env's prims. Reuse the same env for evaluation instead.
eval_env = env

callbacks = [
    EvalCallback(
        eval_env,
        best_model_save_path=MODEL_DIR,
        log_path=LOG_DIR,
        eval_freq=cfg.get("eval_freq", 20_000),
        n_eval_episodes=cfg.get("n_eval_episodes", 5),
        deterministic=True,
        verbose=1,
    ),
    CheckpointCallback(
        save_freq=50_000,
        save_path=MODEL_DIR,
        name_prefix="anymal_terrain",
    ),
]

if args.resume:
    print(f"Resuming from {args.resume}")
    model = PPO.load(args.resume, env=env, tensorboard_log=LOG_DIR, device="cpu")
else:
    model = PPO(
        cfg.get("policy", "MlpPolicy"),
        env,
        verbose=1,
        tensorboard_log=LOG_DIR,
        learning_rate=cfg.get("learning_rate", 3e-4),
        n_steps=cfg.get("n_steps", 2048),
        batch_size=cfg.get("batch_size", 256),
        n_epochs=cfg.get("n_epochs", 10),
        gamma=cfg.get("gamma", 0.99),
        gae_lambda=cfg.get("gae_lambda", 0.95),
        clip_range=cfg.get("clip_range", 0.2),
        ent_coef=cfg.get("ent_coef", 0.0),
        device="cpu",  # MLP policies train faster on CPU than GPU with SB3's PPO
    )

print(f"Starting PPO training — {args.timesteps:,} steps on ANYmal multi-terrain task...")
model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=True, reset_num_timesteps=not args.resume)
model.save(f"{MODEL_DIR}/anymal_terrain_final")
print("Training complete. Model saved to models/anymal_terrain_final.zip")

env.close()
simulation_app.close()
