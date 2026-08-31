#!/usr/bin/env python3
"""MuJoCo toy quadruped demo — open-loop trot + impedance A/B.

No Isaac Sim required. Uses the 8-DoF MJCF robot in assets/quad_toy.xml.

Usage
-----
    python run_mujoco_demo.py                  # headless scoreboard
    python run_mujoco_demo.py --viewer         # interactive MuJoCo viewer
    python run_mujoco_demo.py --lane stairs --fixed-impedance
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from envs.mujoco_quad_env import LANES, MujocoQuadEnv


def open_loop_trot(t: float, n_dof: int = 8) -> np.ndarray:
    """Simple phase-offset sine targets around the crouch pose (pos + soft kp/kd)."""
    action = np.zeros(n_dof * 3, dtype=np.float32)
    # legs: LF RF LH RH — each (hip, knee)
    phase = [0.0, np.pi, np.pi, 0.0]  # trot pairs
    for leg, ph in enumerate(phase):
        hip = 0.35 * np.sin(2.2 * t + ph)
        knee = -0.25 * np.sin(2.2 * t + ph)
        action[2 * leg] = np.clip(hip / 0.4, -1.0, 1.0)
        action[2 * leg + 1] = np.clip(knee / 0.4, -1.0, 1.0)
    # mid-range compliance
    action[n_dof : 2 * n_dof] = 0.0
    action[2 * n_dof :] = 0.0
    return action


def run_episode(env: MujocoQuadEnv, lane: str, viewer: bool, max_steps: int):
    obs, info = env.reset(options={"lane": lane})
    start_x = float(info.get("base_x", 0.0)) if "base_x" in info else float(env._data.qpos[0])
    start_x = float(env._data.qpos[0])
    total_r = 0.0
    fell = False
    t0 = time.time()
    for step in range(max_steps):
        t = step * env._model.opt.timestep * env._frame_skip
        action = open_loop_trot(t)
        obs, reward, terminated, truncated, info = env.step(action)
        total_r += reward
        fell = bool(info["fell"])
        if viewer:
            time.sleep(env._model.opt.timestep * env._frame_skip)
        if terminated or truncated:
            break
    dist = float(info["base_x"]) - start_x
    return total_r, dist, fell, time.time() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--lane", default=None, choices=LANES)
    parser.add_argument("--fixed-impedance", action="store_true")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--episodes-per-lane", type=int, default=1)
    args = parser.parse_args()

    env = MujocoQuadEnv(
        render_mode="human" if args.viewer else None,
        fixed_impedance=args.fixed_impedance,
        max_episode_steps=args.steps,
    )

    mode = "fixed" if args.fixed_impedance else "variable"
    lanes = [args.lane] if args.lane else list(LANES)
    print("=" * 60)
    print("  MuJoCo quad toy — open-loop trot + impedance")
    print(f"  mode={mode}  lanes={lanes}")
    print("=" * 60)

    for lane in lanes:
        for ep in range(args.episodes_per_lane):
            r, dist, fell, dt = run_episode(env, lane, args.viewer, args.steps)
            print(
                f"  [{mode:8s}] lane={lane:8s} ep={ep+1} "
                f"reward={r:7.2f} dist={dist:6.2f}m fell={fell} ({dt:.1f}s)"
            )

    env.close()
    print("Done.")


if __name__ == "__main__":
    main()
