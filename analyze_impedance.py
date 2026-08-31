#!/usr/bin/env python3
"""Analyze impedance control: motor torque estimates + foot contact forces.

Runs a trained policy under variable and fixed impedance on each terrain lane,
logs per-step CSV rows, and prints a summary comparing:
  - estimated motor torque (RMS / mean |tau|)
  - foot contact force (mean / peak)
  - commanded kp (mean)

Estimated torque uses the impedance law:
    tau ≈ kp * (q_des - q) + kd * (0 - qdot)

Usage
-----
    python analyze_impedance.py --model models/best_model.zip --headless
    python analyze_impedance.py --model models/best_model.zip --lane stairs --out logs/impedance_analysis
    python analyze_impedance.py --model models/best_model.zip --soften 0.01
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="models/best_model.zip")
parser.add_argument("--headless", action="store_true")
parser.add_argument("--config", default="configs/ppo_terrain.yaml")
parser.add_argument("--episodes-per-lane", type=int, default=1)
parser.add_argument("--lane", default=None, help="Single lane name, or all lanes")
parser.add_argument("--out", default="logs/impedance_analysis")
parser.add_argument(
    "--soften",
    type=float,
    default=None,
    help="Override contact_soften_gain (kp /= 1+gain*|F|)",
)
parser.add_argument(
    "--plot",
    action="store_true",
    help="After logging, run visualize_motor_stress.py on the CSV",
)
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless})

import yaml
from stable_baselines3 import PPO

from envs.anymal_terrain_env import LANES, AnymalTerrainEnv

with open(args.config) as f:
    cfg = yaml.safe_load(f)
env_cfg = cfg.get("env", {})
soften = (
    args.soften
    if args.soften is not None
    else float(env_cfg.get("contact_soften_gain", 0.0))
)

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
    enable_foot_forces=False,
    force_clip=env_cfg.get("force_clip", 200.0),
    fixed_impedance=False,
    contact_soften_gain=soften,
    max_episode_steps=env_cfg.get("max_episode_steps", 1000),
)

model = PPO.load(args.model, env=env, device="cpu")
os.makedirs(args.out, exist_ok=True)
csv_path = os.path.join(args.out, "steps.csv")

lanes = [args.lane] if args.lane else list(LANES)
if args.lane and args.lane not in LANES:
    raise SystemExit(f"Unknown lane {args.lane!r}; choose from {LANES}")

print("=" * 64)
print("  Impedance analysis — motor tau + foot contact")
print(f"  model={args.model}")
print(f"  soften_gain={soften}  lanes={lanes}")
print("=" * 64)

fieldnames = [
    "mode",
    "lane",
    "episode",
    "step",
    "reward",
    "forward_vel",
    "base_x",
    "kp_mean",
    "kd_mean",
    "tau_est_rms",
    "tau_est_abs_mean",
    "tau_est_abs_max",
    "tau_hot_joint",
    "foot_force_mean",
    "foot_force_max",
    "LF_FOOT",
    "RF_FOOT",
    "LH_FOOT",
    "RH_FOOT",
    "LF_Fx",
    "LF_Fy",
    "LF_Fz",
    "RF_Fx",
    "RF_Fy",
    "RF_Fz",
    "LH_Fx",
    "LH_Fy",
    "LH_Fz",
    "RH_Fx",
    "RH_Fy",
    "RH_Fz",
    "fell",
]

summary = defaultdict(list)

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

    for fixed in (False, True):
        env._fixed_impedance = fixed
        mode = "fixed" if fixed else "variable"
        print(f"\n── mode={mode} ──")

        for lane in lanes:
            for ep in range(args.episodes_per_lane):
                obs, _ = env.reset(options={"lane": lane})
                done = False
                step_i = 0
                ep_rows = []

                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    mags = np.asarray(info["foot_force_mags"], dtype=float)
                    forces = np.asarray(info["foot_forces"], dtype=float).reshape(4, 3)
                    row = {
                        "mode": mode,
                        "lane": lane,
                        "episode": ep,
                        "step": step_i,
                        "reward": float(reward),
                        "forward_vel": float(info["forward_vel"]),
                        "base_x": float(info["base_x"]),
                        "kp_mean": float(info["kp_mean"]),
                        "kd_mean": float(info["kd_mean"]),
                        "tau_est_rms": float(info["tau_est_rms"]),
                        "tau_est_abs_mean": float(info["tau_est_abs_mean"]),
                        "tau_est_abs_max": float(info["tau_est_abs_max"]),
                        "tau_hot_joint": int(info["tau_hot_joint"]),
                        "foot_force_mean": float(info["foot_force_mean"]),
                        "foot_force_max": float(info["foot_force_max"]),
                        "LF_FOOT": float(mags[0]),
                        "RF_FOOT": float(mags[1]),
                        "LH_FOOT": float(mags[2]),
                        "RH_FOOT": float(mags[3]),
                        "LF_Fx": float(forces[0, 0]),
                        "LF_Fy": float(forces[0, 1]),
                        "LF_Fz": float(forces[0, 2]),
                        "RF_Fx": float(forces[1, 0]),
                        "RF_Fy": float(forces[1, 1]),
                        "RF_Fz": float(forces[1, 2]),
                        "LH_Fx": float(forces[2, 0]),
                        "LH_Fy": float(forces[2, 1]),
                        "LH_Fz": float(forces[2, 2]),
                        "RH_Fx": float(forces[3, 0]),
                        "RH_Fy": float(forces[3, 1]),
                        "RH_Fz": float(forces[3, 2]),
                        "fell": int(bool(info["fell"])),
                    }
                    writer.writerow(row)
                    ep_rows.append(row)
                    step_i += 1
                    done = terminated or truncated

                summary[(mode, lane)].append(ep_rows)
                print(
                    f"  {lane:12s} ep={ep} steps={step_i:4d} "
                    f"|tau|_mean={np.mean([r['tau_est_abs_mean'] for r in ep_rows]):6.2f}  "
                    f"|tau|_peak={np.max([r['tau_est_abs_max'] for r in ep_rows]):6.2f}  "
                    f"|F|_mean={np.mean([r['foot_force_mean'] for r in ep_rows]):6.1f}  "
                    f"|F|_peak={np.max([r['foot_force_max'] for r in ep_rows]):6.1f}  "
                    f"kp={np.mean([r['kp_mean'] for r in ep_rows]):7.1f}  "
                    f"fell={bool(ep_rows[-1]['fell'])}"
                )

print("\n=== Summary (mean over episodes) ===")
print(
    f"{'mode':8s} {'lane':12s} {'|tau|':>8s} {'tau_pk':>8s} "
    f"{'|F|_mean':>9s} {'|F|_peak':>9s} {'kp':>8s} {'fall%':>6s}"
)

for mode in ("variable", "fixed"):
    for lane in lanes:
        eps = summary[(mode, lane)]
        if not eps:
            continue
        flat = [r for ep in eps for r in ep]
        falls = sum(1 for ep in eps if ep and ep[-1]["fell"]) / len(eps)
        print(
            f"{mode:8s} {lane:12s} "
            f"{np.mean([r['tau_est_abs_mean'] for r in flat]):8.2f} "
            f"{np.max([r['tau_est_abs_max'] for r in flat]):8.2f} "
            f"{np.mean([r['foot_force_mean'] for r in flat]):9.2f} "
            f"{np.max([r['foot_force_max'] for r in flat]):9.2f} "
            f"{np.mean([r['kp_mean'] for r in flat]):8.1f} "
            f"{100.0 * falls:5.0f}%"
        )

print(f"\nCSV written to {csv_path}")

if args.plot:
    # Defer until after Isaac closes so matplotlib doesn't fight the Kit process.
    plot_csv = csv_path
    plot_out = args.out
else:
    plot_csv = None

env.close()
simulation_app.close()

if plot_csv is not None:
    from visualize_motor_stress import render_report

    print("Rendering motor-stress figures...")
    render_report(plot_csv, plot_out)
    print(f"Figures written under {plot_out}/")
