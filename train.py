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
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.evaluation import evaluate_policy

from envs.anymal_terrain_env import AnymalTerrainEnv

LOG_DIR = "logs"
MODEL_DIR = "models"
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Load config
with open(args.config) as f:
    cfg = yaml.safe_load(f)
env_cfg = cfg.get("env", {})

# Build env — pass known AnymalTerrainEnv kwargs from YAML (ignore extras).
_ENV_KEYS = {
    "action_scale", "target_velocity", "vel_tracking_sigma",
    "forward_vel_weight", "upright_weight", "alive_bonus",
    "action_rate_weight", "joint_vel_weight", "ang_vel_weight",
    "torque_weight", "slip_weight", "fall_penalty",
    "kp_scale_min", "kp_scale_max", "kd_scale_min", "kd_scale_max",
    "enable_foot_forces", "force_clip", "fixed_impedance",
    "contact_soften_gain", "control_mode", "max_effort",
    "enable_domain_rand", "friction_static_range", "friction_dynamic_range",
    "mass_delta_kg", "push_velocity_xy", "push_interval_steps",
    "enable_msd", "msd_mass", "msd_stiffness", "msd_soften_scale",
    "max_episode_steps", "physics_dt", "rendering_dt",
}
env_kwargs = {k: env_cfg[k] for k in _ENV_KEYS if k in env_cfg}
env = AnymalTerrainEnv(
    render_mode="human" if not args.headless else None,
    **env_kwargs,
)

print("Checking environment...")
check_env(env, warn=True)

# Isaac Sim's World is a process-wide singleton (one USD stage), so a second
# AnymalTerrainEnv can't build its own robot/terrain without colliding with
# the training env's prims. Reuse the same env for evaluation instead — but
# only ever evaluate between model.learn() calls (i.e. at a rollout
# boundary), never via EvalCallback. EvalCallback checks eval_freq after
# every single training step, so it can trigger mid-rollout and reset/step
# this shared env out from under an in-progress training episode, silently
# corrupting the transition recorded right after.
eval_env = env

callbacks = [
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

eval_freq = cfg.get("eval_freq", 20_000)
n_eval_episodes = cfg.get("n_eval_episodes", 5)
best_mean_reward = -float("inf")
reset_num_timesteps = not args.resume
steps_done = 0

while steps_done < args.timesteps:
    chunk = min(eval_freq, args.timesteps - steps_done)
    model.learn(total_timesteps=chunk, callback=callbacks, progress_bar=True, reset_num_timesteps=reset_num_timesteps)
    reset_num_timesteps = False
    steps_done += chunk

    # Safe to evaluate here: collect_rollouts() has returned, so stepping the
    # shared env for eval episodes can't collide with an in-progress rollout.
    mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=n_eval_episodes, deterministic=True)
    print(f"Eval at {model.num_timesteps:,} steps: mean_reward={mean_reward:.2f} +/- {std_reward:.2f}")
    if mean_reward > best_mean_reward:
        best_mean_reward = mean_reward
        model.save(f"{MODEL_DIR}/best_model")
        print(f"New best model saved (mean_reward={mean_reward:.2f})")

model.save(f"{MODEL_DIR}/anymal_terrain_final")
print("Training complete. Model saved to models/anymal_terrain_final.zip")

env.close()
simulation_app.close()
