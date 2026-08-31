#!/usr/bin/env python3
"""Compare fixed-gain vs variable-impedance control on each terrain lane.

Loads one trained PPO policy and runs it twice on the shared Isaac Sim env:
  1. variable impedance — policy kp/kd applied as trained
  2. fixed impedance    — same position actions, USD nominal kp/kd only

Reports per-lane mean reward, distance traveled (+x), and fall rate.

Usage
-----
    python eval_impedance_ab.py --model models/best_model.zip --headless
    python eval_impedance_ab.py --model models/best_model.zip --episodes-per-lane 3
"""

import argparse
from collections import defaultdict

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="models/best_model.zip")
parser.add_argument("--headless", action="store_true")
parser.add_argument("--episodes-per-lane", type=int, default=3)
parser.add_argument("--config", default="configs/ppo_terrain.yaml")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless})

import yaml
from stable_baselines3 import PPO

from envs.anymal_terrain_env import LANES, AnymalTerrainEnv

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
    # Keep obs dim matching existing impedance checkpoints.
    enable_foot_forces=False,
    force_clip=env_cfg.get("force_clip", 200.0),
    fixed_impedance=False,
    max_episode_steps=env_cfg.get("max_episode_steps", 1000),
)

model = PPO.load(args.model, env=env)
print(f"Loaded {args.model}")
print(f"Running {args.episodes_per_lane} episode(s) per lane x 2 modes x {len(LANES)} lanes")


def run_mode(fixed_impedance: bool):
    env._fixed_impedance = fixed_impedance
    mode_name = "fixed" if fixed_impedance else "variable"
    stats = defaultdict(list)

    for lane in LANES:
        for _ in range(args.episodes_per_lane):
            obs, _ = env.reset(options={"lane": lane})
            start_x = float(env._robot.get_world_pose()[0][0])
            done = False
            total_reward = 0.0
            fell = False
            end_x = start_x

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                fell = bool(info["fell"])
                end_x = float(info["base_x"])
                done = terminated or truncated

            stats[lane].append(
                {
                    "reward": total_reward,
                    "distance": end_x - start_x,
                    "fell": fell,
                    "foot_force_mean": float(info.get("foot_force_mean", 0.0)),
                }
            )
            print(
                f"  [{mode_name:8s}] lane={lane:12s} "
                f"reward={total_reward:8.2f} dist={end_x - start_x:6.2f}m "
                f"fell={fell}"
            )

    return stats


def summarize(label, stats):
    print(f"\n=== {label} ===")
    print(f"{'lane':12s} {'mean_r':>8s} {'mean_dist':>10s} {'fall_rate':>10s} {'|F|_mean':>10s}")
    all_rewards, all_dists, all_falls = [], [], []
    for lane in LANES:
        rows = stats[lane]
        mean_r = sum(r["reward"] for r in rows) / len(rows)
        mean_d = sum(r["distance"] for r in rows) / len(rows)
        fall_rate = sum(1 for r in rows if r["fell"]) / len(rows)
        mean_f = sum(r["foot_force_mean"] for r in rows) / len(rows)
        print(f"{lane:12s} {mean_r:8.2f} {mean_d:10.2f} {fall_rate:10.2f} {mean_f:10.2f}")
        all_rewards.append(mean_r)
        all_dists.append(mean_d)
        all_falls.append(fall_rate)
    print(
        f"{'OVERALL':12s} {sum(all_rewards)/len(all_rewards):8.2f} "
        f"{sum(all_dists)/len(all_dists):10.2f} "
        f"{sum(all_falls)/len(all_falls):10.2f}"
    )


print("\n--- Variable impedance (policy kp/kd) ---")
variable_stats = run_mode(fixed_impedance=False)

print("\n--- Fixed impedance (nominal USD kp/kd) ---")
fixed_stats = run_mode(fixed_impedance=True)

summarize("Variable impedance", variable_stats)
summarize("Fixed impedance", fixed_stats)

env.close()
simulation_app.close()
