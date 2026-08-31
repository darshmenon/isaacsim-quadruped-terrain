#!/usr/bin/env python3
"""Isaac Sim premiere demo — interview-ready impedance A/B showcase.

Cycles every terrain lane under variable impedance, then again under fixed
nominal gains, and prints a clean scoreboard. Prefer GUI (no --headless)
when showing this live.

Usage
-----
    python premiere_demo.py --model models/best_model.zip
    python premiere_demo.py --model models/best_model.zip --headless
"""

from __future__ import annotations

import argparse
from collections import defaultdict

parser = argparse.ArgumentParser(description="Isaac Sim premiere: variable vs fixed impedance")
parser.add_argument("--model", default="models/best_model.zip")
parser.add_argument("--headless", action="store_true")
parser.add_argument("--episodes-per-lane", type=int, default=1)
parser.add_argument("--config", default="configs/ppo_terrain.yaml")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless})

import yaml
from stable_baselines3 import PPO

from envs.anymal_terrain_env import LANES, AnymalTerrainEnv

BANNER = r"""
╔══════════════════════════════════════════════════════════════╗
║   ANYmal C × Isaac Sim — Premiere Demo                       ║
║   Variable impedance vs fixed PD across 6 terrain lanes      ║
╚══════════════════════════════════════════════════════════════╝
"""


def build_env(fixed: bool):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    env_cfg = cfg.get("env", {})
    return AnymalTerrainEnv(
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
        enable_foot_forces=False,
        force_clip=env_cfg.get("force_clip", 200.0),
        fixed_impedance=fixed,
        max_episode_steps=env_cfg.get("max_episode_steps", 1000),
    )


print(BANNER)
env = build_env(fixed=False)
model = PPO.load(args.model, env=env)
print(f"Policy: {args.model}")
print(f"Lanes:  {', '.join(LANES)}")
print(f"Episodes per lane / mode: {args.episodes_per_lane}\n")


def run_mode(fixed_impedance: bool):
    env._fixed_impedance = fixed_impedance
    label = "VARIABLE impedance (policy kp/kd)" if not fixed_impedance else "FIXED impedance (nominal USD gains)"
    print(f"── {label} ──")
    stats = defaultdict(list)

    for lane in LANES:
        for ep in range(args.episodes_per_lane):
            obs, _ = env.reset(options={"lane": lane})
            start_x = float(env._robot.get_world_pose()[0][0])
            total_reward = 0.0
            fell = False
            end_x = start_x
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                fell = bool(info["fell"])
                end_x = float(info["base_x"])
                done = terminated or truncated

            dist = end_x - start_x
            stats[lane].append({"reward": total_reward, "distance": dist, "fell": fell})
            status = "FALL" if fell else "ok"
            print(
                f"  {lane:12s}  reward={total_reward:8.2f}  "
                f"dist={dist:6.2f} m  [{status}]"
            )
    print()
    return stats


def scoreboard(variable_stats, fixed_stats):
    print("╔══════════════╤═══════════════╤═══════════════╤══════════╗")
    print("║ lane         │ var reward    │ fixed reward  │ winner   ║")
    print("╠══════════════╪═══════════════╪═══════════════╪══════════╣")
    var_wins = 0
    for lane in LANES:
        vr = sum(r["reward"] for r in variable_stats[lane]) / len(variable_stats[lane])
        fr = sum(r["reward"] for r in fixed_stats[lane]) / len(fixed_stats[lane])
        if vr > fr:
            winner, var_wins = "variable", var_wins + 1
        elif fr > vr:
            winner = "fixed"
        else:
            winner = "tie"
        print(f"║ {lane:12s} │ {vr:13.2f} │ {fr:13.2f} │ {winner:8s} ║")
    print("╚══════════════╧═══════════════╧═══════════════╧══════════╝")
    print(f"\nVariable impedance won {var_wins}/{len(LANES)} lanes.")
    print("Premiere complete.\n")


variable_stats = run_mode(fixed_impedance=False)
fixed_stats = run_mode(fixed_impedance=True)
scoreboard(variable_stats, fixed_stats)

env.close()
simulation_app.close()
