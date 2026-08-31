# Robot description / URDF notes

## What ships here

| Asset | Format | Path |
|---|---|---|
| ANYmal C (Isaac) | USD (Omniverse asset) | loaded at runtime via `get_assets_root_path()/Isaac/Robots/ANYbotics/anymal_c.usd` |
| MuJoCo toy quadruped | MJCF | [`quad_toy.xml`](quad_toy.xml) |

This repo does **not** invent a custom ANYmal URDF. For ROS 2 / MoveIt-style
workflows, use a community ANYmal C URDF (e.g. ANYmal C from common legged-gym
resources) and import it into Isaac, or keep driving the stock USD.

## Suggested URDF → Isaac flow

1. Obtain `anymal_c.urdf` (+ meshes).
2. In Isaac Sim: **File → Import → URDF**, or use the Robot Description Editor.
3. Save as USD under a local `assets/` path and point `AnymalTerrainEnv` at it.
4. For ROS 2: load the same URDF in `robot_state_publisher` so TF link names
   match the sim (see `../ros2_bridge/`).

## MuJoCo

`quad_toy.xml` is a minimal 8-DoF stand-in (not ANYmal kinematics). Use it for
MuJoCo multi-sim demos (`run_mujoco_demo.py`), not as a drop-in ANYmal model.
