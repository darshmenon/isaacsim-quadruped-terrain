"""Lightweight MuJoCo quadruped toy — variable-impedance PD locomotion.

Mirrors the Isaac ANYmal env's control idea (position targets + per-joint
kp/kd) on a simpler 8-DoF MJCF robot so the repo covers MuJoCo as well as
Isaac Sim for multi-sim robotics coverage.
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

LANES = ["flat", "slope", "stairs", "rubble", "bumps", "slope_rubble"]
# Spawn (x, y, z) per lane — matches terrain placement in assets/quad_toy.xml
_LANE_SPAWNS = {
    "flat": np.array([0.0, 0.0, 0.35], dtype=np.float64),
    "slope": np.array([0.5, 3.5, 0.45], dtype=np.float64),
    "stairs": np.array([0.3, -3.5, 0.40], dtype=np.float64),
    "rubble": np.array([0.5, 7.0, 0.40], dtype=np.float64),
    "bumps": np.array([0.5, -7.0, 0.40], dtype=np.float64),
    "slope_rubble": np.array([0.5, 10.5, 0.50], dtype=np.float64),
}

_ASSET = Path(__file__).resolve().parent.parent / "assets" / "quad_toy.xml"

# Standing pose: slight crouch (hip, knee) × 4 legs
_DEFAULT_QPOS = np.array(
    [0.15, -0.9, 0.15, -0.9, 0.15, -0.9, 0.15, -0.9], dtype=np.float64
)


class MujocoQuadEnv(gym.Env):
    """8-DoF toy quadruped with variable impedance torque control."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        render_mode: str | None = None,
        action_scale: float = 0.4,
        target_velocity: float = 0.6,
        kp_nominal: float = 40.0,
        kd_nominal: float = 1.5,
        kp_scale_min: float = 0.2,
        kp_scale_max: float = 2.0,
        kd_scale_min: float = 0.2,
        kd_scale_max: float = 2.0,
        fixed_impedance: bool = False,
        max_episode_steps: int = 1000,
        frame_skip: int = 10,
    ):
        super().__init__()
        self.render_mode = render_mode
        self._action_scale = action_scale
        self._target_velocity = target_velocity
        self._kp_nominal = float(kp_nominal)
        self._kd_nominal = float(kd_nominal)
        self._kp_lo = self._kp_nominal * kp_scale_min
        self._kp_hi = self._kp_nominal * kp_scale_max
        self._kd_lo = self._kd_nominal * kd_scale_min
        self._kd_hi = self._kd_nominal * kd_scale_max
        self._fixed_impedance = fixed_impedance
        self._max_episode_steps = max_episode_steps
        self._frame_skip = frame_skip

        self._model = mujoco.MjModel.from_xml_path(str(_ASSET))
        self._data = mujoco.MjData(self._model)
        self._n_dof = 8
        self._num_lanes = len(LANES)
        self._lane_idx = 0
        self._step_count = 0
        self._prev_action = np.zeros(self._n_dof * 3, dtype=np.float32)
        self._viewer = None

        obs_dim = 3 + 3 + 3 + self._n_dof * 2 + self._n_dof * 3 + self._num_lanes
        obs_hi = np.concatenate(
            [
                np.full(3, 10.0, dtype=np.float32),
                np.full(3, 20.0, dtype=np.float32),
                np.full(3, 1.5, dtype=np.float32),
                np.full(self._n_dof, np.pi, dtype=np.float32),
                np.full(self._n_dof, 30.0, dtype=np.float32),
                np.full(self._n_dof * 3, 1.0, dtype=np.float32),
                np.full(self._num_lanes, 1.0, dtype=np.float32),
            ]
        )
        self.observation_space = spaces.Box(-obs_hi, obs_hi, dtype=np.float32)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self._n_dof * 3,), dtype=np.float32
        )

    def _joint_qposadr(self) -> np.ndarray:
        # freejoint uses qpos[0:7]; hinge joints follow
        return np.arange(7, 7 + self._n_dof)

    def _joint_qveladr(self) -> np.ndarray:
        return np.arange(6, 6 + self._n_dof)

    def _get_projected_gravity(self) -> np.ndarray:
        # freejoint quat is qpos[3:7] (w, x, y, z)
        w, x, y, z = self._data.qpos[3:7]
        # body z-axis of world gravity [0,0,-1] into body frame
        # R from body->world; g_body = R.T @ g_world
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
        return (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)

    def _get_obs(self) -> np.ndarray:
        qadr = self._joint_qposadr()
        vadr = self._joint_qveladr()
        lin_vel = self._data.qvel[0:3].astype(np.float32)
        ang_vel = self._data.qvel[3:6].astype(np.float32)
        proj = self._get_projected_gravity()
        qpos = self._data.qpos[qadr].astype(np.float32)
        qvel = self._data.qvel[vadr].astype(np.float32)
        lane = np.zeros(self._num_lanes, dtype=np.float32)
        lane[self._lane_idx] = 1.0
        obs = np.concatenate([lin_vel, ang_vel, proj, qpos, qvel, self._prev_action, lane])
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self._model, self._data)
        self._step_count = 0
        self._prev_action = np.zeros(self._n_dof * 3, dtype=np.float32)

        if options and "lane" in options:
            lane = options["lane"]
            self._lane_idx = LANES.index(lane) if isinstance(lane, str) else int(lane) % self._num_lanes
        else:
            self._lane_idx = int(self.np_random.integers(0, self._num_lanes))

        spawn = _LANE_SPAWNS[LANES[self._lane_idx]].copy()
        self._data.qpos[0:3] = spawn
        self._data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])  # identity quat
        self._data.qpos[self._joint_qposadr()] = _DEFAULT_QPOS
        self._data.qvel[:] = 0.0
        mujoco.mj_forward(self._model, self._data)

        for _ in range(20):
            self._apply_impedance(np.zeros(self._n_dof * 3, dtype=np.float32))
            mujoco.mj_step(self._model, self._data)

        return self._get_obs(), {"lane": LANES[self._lane_idx]}

    def _apply_impedance(self, action: np.ndarray):
        pos_a = action[: self._n_dof]
        kp_a = action[self._n_dof : 2 * self._n_dof]
        kd_a = action[2 * self._n_dof :]
        q_des = _DEFAULT_QPOS + pos_a * self._action_scale
        if self._fixed_impedance:
            kp = np.full(self._n_dof, self._kp_nominal)
            kd = np.full(self._n_dof, self._kd_nominal)
        else:
            kp = self._kp_lo + (kp_a + 1.0) * 0.5 * (self._kp_hi - self._kp_lo)
            kd = self._kd_lo + (kd_a + 1.0) * 0.5 * (self._kd_hi - self._kd_lo)

        q = self._data.qpos[self._joint_qposadr()]
        qd = self._data.qvel[self._joint_qveladr()]
        tau = kp * (q_des - q) + kd * (0.0 - qd)
        self._data.ctrl[:] = np.clip(tau, -40.0, 40.0)

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        for _ in range(self._frame_skip):
            self._apply_impedance(action)
            mujoco.mj_step(self._model, self._data)

        self._step_count += 1
        obs = self._get_obs()
        proj = self._get_projected_gravity()
        forward_vel = float(self._data.qvel[0])
        height = float(self._data.qpos[2])
        upright = float(-proj[2])
        vel_track = float(
            np.exp(-((forward_vel - self._target_velocity) ** 2) / 0.25)
        )
        reward = 1.0 * vel_track + 0.5 * upright + 0.2
        fell = bool(height < 0.12 or proj[2] > -0.2)
        if fell:
            reward -= 10.0

        self._prev_action = action.copy()
        terminated = fell
        truncated = self._step_count >= self._max_episode_steps

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, {
            "lane": LANES[self._lane_idx],
            "forward_vel": forward_vel,
            "fell": fell,
            "base_x": float(self._data.qpos[0]),
            "fixed_impedance": self._fixed_impedance,
        }

    def render(self):
        if self.render_mode != "human":
            return None
        if self._viewer is None:
            import mujoco.viewer

            self._viewer = mujoco.viewer.launch_passive(self._model, self._data)
        if self._viewer.is_running():
            self._viewer.sync()
        return None

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
