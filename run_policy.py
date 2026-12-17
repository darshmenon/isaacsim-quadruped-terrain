#!/usr/bin/env python3
"""Run a trained PPO policy in Isaac Sim (visual inference).

Usage
-----
    python run_policy.py --model models/best_model.zip [--headless]
"""

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="models/best_model.zip")
parser.add_argument("--headless", action="store_true")
parser.add_argument("--episodes", type=int, default=10)
parser.add_argument("--config", default="configs/ppo_terrain.yaml")
parser.add_argument(
    "--fixed-impedance",
    action="store_true",
    help="Ignore policy kp/kd and use nominal USD gains",
)
args, unknown = parser.parse_known_args()

import os, sys
if not os.path.isfile(args.model):  # fail before the slow Isaac Sim start-up
    sys.exit(f"Model not found: {args.model}. Train one with train.py first, or pass --model PATH.")

from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": args.headless})

import yaml
from stable_baselines3 import PPO
from envs.anymal_terrain_env import AnymalTerrainEnv

with open(args.config) as f:
    cfg = yaml.safe_load(f)
env_cfg = cfg.get("env", {})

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
if args.fixed_impedance:
    env_kwargs["fixed_impedance"] = True

env = AnymalTerrainEnv(
    render_mode="human" if not args.headless else None,
    **env_kwargs,
)
model = PPO.load(args.model, env=env)

print(f"Loaded policy from {args.model}")

for ep in range(args.episodes):
    obs, _ = env.reset()
    done = False
    total_reward = 0.0

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated

    print(
        f"  Episode {ep + 1:3d} | lane={info['lane']:12s} | "
        f"reward={total_reward:8.2f} | fell={info['fell']} | "
        f"dist_x={info['base_x']:6.2f} | |F|={info['foot_force_mean']:6.1f}"
    )

env.close()
simulation_app.close()
