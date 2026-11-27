#!/usr/bin/env python3
"""Explicit forward-kinematics snapshot for ANYmal C across terrain lanes.

Prints base pose and each foot world pose (FK from the articulation state).

Usage
-----
    OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python demo_fk.py --headless
    OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python demo_fk.py --headless --lane stairs
"""

from __future__ import annotations

import argparse

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--steps", type=int, default=20, help="Steps per lane")
parser.add_argument(
    "--lane",
    default=None,
    help="Single lane name, or omit to walk all six terrains",
)
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless})

from envs.anymal_terrain_env import LANES, AnymalTerrainEnv

FOOT_LINKS = ("LF_FOOT", "RF_FOOT", "LH_FOOT", "RH_FOOT")


def link_pose(robot, link_name: str):
    """World pose of a named rigid link via the articulation view."""
    try:
        view = robot._articulation_view  # noqa: SLF001
        names = [str(n).lower() for n in view.body_names]
        if link_name.lower() in names:
            idx = names.index(link_name.lower())
            pos = np.asarray(view.get_body_poses()[0][idx][:3])  # noqa: SLF001
            return pos
    except Exception:
        pass
    from isaacsim.core.prims import XFormPrim

    prim = XFormPrim(f"/World/Anymal/{link_name}")
    positions, _ = prim.get_world_poses()
    return np.asarray(positions[0], dtype=np.float64)


lanes = [args.lane] if args.lane else list(LANES)
if args.lane and args.lane not in LANES:
    raise SystemExit(f"Unknown lane {args.lane!r}; choose from {LANES}")

env = AnymalTerrainEnv(render_mode=None if args.headless else "human", fixed_impedance=True)

print("=" * 60)
print("  ANYmal C — multi-terrain FK")
print(f"  lanes={lanes}")
print("=" * 60)

for lane in lanes:
    obs, _ = env.reset(options={"lane": lane})
    print(f"\n### lane={lane}")
    for step in range(args.steps):
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        if step == args.steps - 1 or terminated or truncated:
            base_pos, base_quat = env._robot.get_world_pose()
            print(f"  step={step} fell={info['fell']} base={np.asarray(base_pos)}")
            for name in FOOT_LINKS:
                try:
                    print(f"    {name:8s} {link_pose(env._robot, name)}")
                except Exception as exc:
                    print(f"    {name:8s} FAILED: {exc}")
        if terminated or truncated:
            break

env.close()
simulation_app.close()
