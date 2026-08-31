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

from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": args.headless})

import yaml
from stable_baselines3 import PPO
from envs.anymal_terrain_env import AnymalTerrainEnv

with open(args.config) as f:
    cfg = yaml.safe_load(f)
env_cfg = cfg.get("env", {})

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
    kp_scale_min=env_cfg.get("kp_scale_min", 0.2),
    kp_scale_max=env_cfg.get("kp_scale_max", 2.0),
    kd_scale_min=env_cfg.get("kd_scale_min", 0.2),
    kd_scale_max=env_cfg.get("kd_scale_max", 2.0),
    enable_foot_forces=env_cfg.get("enable_foot_forces", False),
    force_clip=env_cfg.get("force_clip", 200.0),
    fixed_impedance=args.fixed_impedance or env_cfg.get("fixed_impedance", False),
    contact_soften_gain=env_cfg.get("contact_soften_gain", 0.0),
    control_mode=env_cfg.get("control_mode", "position"),
    max_effort=env_cfg.get("max_effort", 80.0),
    max_episode_steps=env_cfg.get("max_episode_steps", 1000),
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
