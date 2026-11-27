#!/usr/bin/env python3
"""ROS 2 bridge stub: publish ANYmal joint_states (+ optional TF) from Isaac.

Requires ROS 2 Humble on the host. Isaac and rclpy share this process.

Cycles all six multi-terrain lanes by default (same set as Isaac).

Usage
-----
    # Terminal A
    source /opt/ros/humble/setup.bash
    OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python ros2_bridge/publish_joint_states.py \
      --headless --tf --lanes all --seconds-per-lane 8 --duration 60

    # Terminal B
    source /opt/ros/humble/setup.bash
    ros2 topic echo /joint_states --once
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true", default=True)
parser.add_argument("--rate", type=float, default=50.0)
parser.add_argument("--duration", type=float, default=20.0, help="Seconds to publish (0 = forever)")
parser.add_argument("--tf", action="store_true", help="Also publish base TF odom→base")
parser.add_argument("--model", default="models/best_model.zip")
parser.add_argument("--no-policy", action="store_true", help="Hold default pose (no PPO)")
parser.add_argument(
    "--lanes",
    default="all",
    help="Comma-separated lanes or 'all' (flat,slope,stairs,rubble,bumps,slope_rubble)",
)
parser.add_argument(
    "--seconds-per-lane",
    type=float,
    default=8.0,
    help="How long to stay on each lane before rotating",
)
args, _ = parser.parse_known_args()

# ROS before Isaac so rclpy finds system packages; Isaac still owns the process.
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from tf2_ros import TransformBroadcaster

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless})

import numpy as np
from stable_baselines3 import PPO

from envs.anymal_terrain_env import AnymalTerrainEnv


class JointStateBridge(Node):
    def __init__(self, joint_names: list[str]):
        super().__init__("anymal_joint_state_bridge")
        self._pub = self.create_publisher(JointState, "joint_states", 10)
        self._joint_names = list(joint_names)
        self._tf = TransformBroadcaster(self) if args.tf else None
        self.get_logger().info(
            f"Publishing /joint_states ({len(self._joint_names)} joints) @ {args.rate:.0f} Hz"
        )

    def publish(self, q, qd, base_pos=None, base_quat=None):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base"
        msg.name = self._joint_names
        msg.position = [float(x) for x in q]
        msg.velocity = [float(x) for x in qd]
        self._pub.publish(msg)

        if self._tf is not None and base_pos is not None and base_quat is not None:
            t = TransformStamped()
            t.header.stamp = msg.header.stamp
            t.header.frame_id = "odom"
            t.child_frame_id = "base"
            t.transform.translation.x = float(base_pos[0])
            t.transform.translation.y = float(base_pos[1])
            t.transform.translation.z = float(base_pos[2])
            # Isaac quat is (w, x, y, z)
            t.transform.rotation.w = float(base_quat[0])
            t.transform.rotation.x = float(base_quat[1])
            t.transform.rotation.y = float(base_quat[2])
            t.transform.rotation.z = float(base_quat[3])
            self._tf.sendTransform(t)


def main():
    from envs.anymal_terrain_env import LANES as ISAAC_LANES

    if args.lanes.strip().lower() == "all":
        lane_list = list(ISAAC_LANES)
    else:
        lane_list = [s.strip() for s in args.lanes.split(",") if s.strip()]
        bad = [l for l in lane_list if l not in ISAAC_LANES]
        if bad:
            raise SystemExit(f"Unknown lanes {bad}; choose from {ISAAC_LANES}")

    env = AnymalTerrainEnv(render_mode=None, fixed_impedance=False)
    lane_i = 0
    obs, _ = env.reset(options={"lane": lane_list[lane_i]})
    print(f"Multi-terrain bridge lanes: {lane_list}")

    # Prefer DOF names from the articulation when available.
    try:
        joint_names = list(env._robot.dof_names)
    except Exception:
        joint_names = [f"joint_{i}" for i in range(env._n_dof)]

    model = None
    if not args.no_policy:
        try:
            model = PPO.load(args.model, env=env, device="cpu")
            print(f"Loaded policy {args.model}")
        except Exception as exc:
            print(f"Policy load failed ({exc}); holding default pose")
            args.no_policy = True

    rclpy.init(args=None)
    node = JointStateBridge(joint_names)

    period = 1.0 / max(args.rate, 1.0)
    t0 = time.time()
    lane_t0 = t0
    try:
        while rclpy.ok():
            if args.no_policy:
                action = np.zeros(env.action_space.shape, dtype=np.float32)
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            q = env._robot.get_joint_positions()
            qd = env._robot.get_joint_velocities()
            base_pos, base_quat = env._robot.get_world_pose()
            node.publish(q, qd, base_pos, base_quat)
            rclpy.spin_once(node, timeout_sec=0.0)

            rotate = (time.time() - lane_t0) >= args.seconds_per_lane
            if terminated or truncated or rotate:
                lane_i = (lane_i + 1) % len(lane_list)
                lane_t0 = time.time()
                print(f"  → lane={lane_list[lane_i]} (prev fell={info.get('fell')})")
                obs, _ = env.reset(options={"lane": lane_list[lane_i]})
            if args.duration > 0 and (time.time() - t0) >= args.duration:
                break
            time.sleep(period)
    finally:
        node.destroy_node()
        rclpy.shutdown()
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
