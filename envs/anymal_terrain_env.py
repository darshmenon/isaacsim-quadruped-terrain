# ANYmal C multi-terrain locomotion — Isaac Sim RL environment
# Gymnasium-compatible wrapper around Isaac Sim for PPO training.
#
# The Isaac Sim SimulationApp must be launched BEFORE importing this module.
# See train.py for the correct launch pattern.

import numpy as np
import gymnasium as gym
from gymnasium import spaces

LANES = ["flat", "slope", "stairs", "rubble", "bumps", "slope_rubble"]
LANE_WIDTH = 3.0
LANE_GAP = 0.5
LANE_LENGTH = 12.0


class AnymalTerrainEnv(gym.Env):
    """ANYmal C quadruped locomotion across randomized terrain lanes.

    Each episode spawns the robot on one of several terrain lanes
    (flat / slope / stairs / rubble / bumps / slope_rubble) built once at
    construction time.

    Observation:
        base linear velocity   (3)
        base angular velocity  (3)
        projected gravity      (3)  — body-frame gravity direction, upright == [0, 0, -1]
        joint positions        (n_dof)
        joint velocities       (n_dof)
        previous action        (n_dof)
        lane one-hot            (num_lanes)

    Action (in [-1, 1], length 3 * n_dof):
        joint position deltas   (n_dof) — around the default (standing)
                                  pose, scaled by ``action_scale`` (rad)
        joint stiffness (kp)    (n_dof) — scaled into [kp_scale_min, kp_scale_max]
                                  times each joint's nominal USD stiffness
        joint damping (kd)      (n_dof) — scaled into [kd_scale_min, kd_scale_max]
                                  times each joint's nominal USD damping

    Letting the policy vary per-joint gains (not just position targets)
    gives it variable impedance control — it can stiffen for a stable
    stance and soften on impact (e.g. stairs/rubble contact), instead of
    fighting a fixed PD gain with every touchdown.

    Reward:
        + forward (world +x) base velocity
        + upright bonus
        - action-rate penalty
        - joint velocity penalty
        - fall penalty on termination
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        render_mode: str = "human",
        action_scale: float = 0.5,
        target_velocity: float = 1.0,
        vel_tracking_sigma: float = 0.5,
        forward_vel_weight: float = 1.0,
        upright_weight: float = 0.5,
        alive_bonus: float = 0.5,
        action_rate_weight: float = 0.01,
        joint_vel_weight: float = 0.0005,
        ang_vel_weight: float = 0.02,
        fall_penalty: float = 20.0,
        fall_height: float = 0.35,
        fall_projected_gravity_z: float = -0.3,
        kp_scale_min: float = 0.2,
        kp_scale_max: float = 2.0,
        kd_scale_min: float = 0.2,
        kd_scale_max: float = 2.0,
        max_episode_steps: int = 1000,
        physics_dt: float = 1 / 200,
        rendering_dt: float = 1 / 50,
    ):
        super().__init__()

        # Deferred Isaac Sim imports (SimulationApp must already be running)
        from isaacsim.core.api import World
        from isaacsim.core.api.robots import Robot
        from isaacsim.core.api.objects import FixedCuboid
        from isaacsim.core.utils.rotations import euler_angles_to_quat
        from isaacsim.core.utils.stage import add_reference_to_stage
        from isaacsim.core.utils.types import ArticulationAction
        from isaacsim.storage.native import get_assets_root_path

        self._ArticulationAction = ArticulationAction

        self.render_mode = render_mode
        self._action_scale = action_scale
        self._target_velocity = target_velocity
        self._vel_tracking_sigma = vel_tracking_sigma
        self._forward_vel_weight = forward_vel_weight
        self._upright_weight = upright_weight
        self._alive_bonus = alive_bonus
        self._action_rate_weight = action_rate_weight
        self._joint_vel_weight = joint_vel_weight
        self._ang_vel_weight = ang_vel_weight
        self._fall_penalty = fall_penalty
        self._fall_height = fall_height
        self._fall_projected_gravity_z = fall_projected_gravity_z
        self._kp_scale_min = kp_scale_min
        self._kp_scale_max = kp_scale_max
        self._kd_scale_min = kd_scale_min
        self._kd_scale_max = kd_scale_max
        self._max_episode_steps = max_episode_steps
        self._step_count = 0

        # --- World & terrain ------------------------------------------------
        self._world = World(
            stage_units_in_meters=1.0,
            physics_dt=physics_dt,
            rendering_dt=rendering_dt,
        )

        self._world.scene.add_default_ground_plane(
            z_position=0.0,
            static_friction=0.8,
            dynamic_friction=0.8,
            restitution=0.0,
        )

        self._num_lanes = len(LANES)
        self._lane_y = [
            (i - (self._num_lanes - 1) / 2.0) * (LANE_WIDTH + LANE_GAP)
            for i in range(self._num_lanes)
        ]
        rng = np.random.RandomState(42)  # deterministic terrain layout
        for i, lane in enumerate(LANES):
            self._build_lane(lane, self._lane_y[i], i, FixedCuboid, euler_angles_to_quat, rng)

        # --- Robot ------------------------------------------------------
        assets_root_path = get_assets_root_path()
        usd_path = assets_root_path + "/Isaac/Robots/ANYbotics/anymal_c.usd"
        self._spawn_height = 0.7
        add_reference_to_stage(usd_path=usd_path, prim_path="/World/Anymal")
        self._robot = self._world.scene.add(
            Robot(
                prim_path="/World/Anymal",
                name="anymal",
                position=np.array([0.5, self._lane_y[0], self._spawn_height]),
            )
        )

        self._world.reset()

        self._n_dof = self._robot.num_dof
        self._default_joint_pos = self._robot.get_joint_positions().copy()
        self._prev_action = np.zeros(self._n_dof * 3, dtype=np.float32)

        # --- Impedance gains ------------------------------------------------
        # Scale the policy's per-step kp/kd around each joint's nominal (USD)
        # gains, rather than a fixed absolute range, so this adapts to
        # whatever drive stiffness/damping the ANYmal C asset ships with.
        self._controller = self._robot.get_articulation_controller()
        kp_nominal, kd_nominal = self._controller.get_gains()
        self._kp_nominal = np.array(kp_nominal, dtype=np.float32)
        self._kd_nominal = np.array(kd_nominal, dtype=np.float32)
        self._kp_lo = self._kp_nominal * self._kp_scale_min
        self._kp_hi = self._kp_nominal * self._kp_scale_max
        self._kd_lo = self._kd_nominal * self._kd_scale_min
        self._kd_hi = self._kd_nominal * self._kd_scale_max

        # --- Spaces -------------------------------------------------------
        obs_dim = 3 + 3 + 3 + self._n_dof * 5 + self._num_lanes

        obs_hi = np.concatenate(
            [
                np.full(3, 10.0, dtype=np.float32),   # base lin vel
                np.full(3, 20.0, dtype=np.float32),   # base ang vel
                np.full(3, 1.5, dtype=np.float32),    # projected gravity
                np.full(self._n_dof, 2 * np.pi, dtype=np.float32),  # joint pos
                np.full(self._n_dof, 30.0, dtype=np.float32),       # joint vel
                np.full(self._n_dof * 3, 1.0, dtype=np.float32),    # prev action (pos + kp + kd)
                np.full(self._num_lanes, 1.0, dtype=np.float32),    # lane one-hot
            ]
        )
        self.observation_space = spaces.Box(
            low=-obs_hi, high=obs_hi, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self._n_dof * 3,), dtype=np.float32
        )

        self._lane_idx = 0

    # ------------------------------------------------------------------
    # Terrain construction
    # ------------------------------------------------------------------

    def _add_box(self, FixedCuboid, quat_fn, path, position, size, quat=None, color=None):
        # Isaac Sim's scene requires globally unique object names, but several
        # lanes reuse leaf names (e.g. "ramp" in both slope and slope_rubble,
        # "rock_N" in both rubble and slope_rubble) — use the full prim path
        # so names stay unique across lanes, not just the leaf segment.
        kwargs = dict(
            prim_path=path,
            name=path.lstrip("/").replace("/", "_"),
            position=np.array(position, dtype=np.float32),
            scale=np.array(size, dtype=np.float32),
            color=np.array(color if color is not None else [0.5, 0.5, 0.5], dtype=np.float32),
        )
        if quat is not None:
            kwargs["orientation"] = quat
        self._world.scene.add(FixedCuboid(**kwargs))

    def _build_lane(self, lane, y_center, lane_idx, FixedCuboid, euler_angles_to_quat, rng):
        base_path = f"/World/Terrain/lane_{lane_idx}_{lane}"

        if lane == "flat":
            return  # default ground plane is enough

        if lane in ("slope", "slope_rubble"):
            rise = 1.0
            length = LANE_LENGTH - 2.0
            angle = np.arctan2(rise, length)
            quat = euler_angles_to_quat(np.array([0.0, -angle, 0.0]))
            ramp_len = length / np.cos(angle)
            self._add_box(
                FixedCuboid, euler_angles_to_quat,
                f"{base_path}/ramp",
                position=[1.0 + length / 2.0, y_center, rise / 2.0],
                size=[ramp_len, LANE_WIDTH, 0.05],
                quat=quat,
                color=[0.6, 0.4, 0.2],
            )
            if lane == "slope_rubble":
                # Scatter rubble on top of the ramp surface (not the flat
                # ground), so this lane stacks two terrain challenges —
                # uneven footing on an incline — instead of just one.
                n_rocks = 16
                for r in range(n_rocks):
                    x = rng.uniform(1.0, LANE_LENGTH - 1.0)
                    y = y_center + rng.uniform(-LANE_WIDTH / 2 + 0.2, LANE_WIDTH / 2 - 0.2)
                    ramp_h = rise * np.clip((x - 1.0) / length, 0.0, 1.0)
                    h = rng.uniform(0.03, 0.1)
                    w = rng.uniform(0.12, 0.25)
                    self._add_box(
                        FixedCuboid, euler_angles_to_quat,
                        f"{base_path}/rock_{r}",
                        position=[x, y, ramp_h + h / 2.0],
                        size=[w, w, h],
                        color=[0.35, 0.3, 0.28],
                    )
            return

        if lane == "bumps":
            n_bumps = 6
            bump_width = 0.25
            bump_height = 0.08
            spacing = (LANE_LENGTH - 2.0) / n_bumps
            for b in range(n_bumps):
                x = 1.0 + spacing * b + spacing / 2.0
                self._add_box(
                    FixedCuboid, euler_angles_to_quat,
                    f"{base_path}/bump_{b}",
                    position=[x, y_center, bump_height / 2.0],
                    size=[bump_width, LANE_WIDTH, bump_height],
                    color=[0.45, 0.42, 0.3],
                )
            return

        if lane == "stairs":
            n_steps = 8
            step_depth = (LANE_LENGTH - 2.0) / n_steps
            step_height = 0.09
            for s in range(n_steps):
                h = step_height * (s + 1)
                x = 1.0 + step_depth * s + step_depth / 2.0
                self._add_box(
                    FixedCuboid, euler_angles_to_quat,
                    f"{base_path}/step_{s}",
                    position=[x, y_center, h / 2.0],
                    size=[step_depth, LANE_WIDTH, h],
                    color=[0.4, 0.4, 0.45],
                )
            return

        if lane == "rubble":
            n_rocks = 24
            for r in range(n_rocks):
                x = rng.uniform(1.0, LANE_LENGTH - 1.0)
                y = y_center + rng.uniform(-LANE_WIDTH / 2 + 0.2, LANE_WIDTH / 2 - 0.2)
                h = rng.uniform(0.03, 0.12)
                w = rng.uniform(0.15, 0.35)
                self._add_box(
                    FixedCuboid, euler_angles_to_quat,
                    f"{base_path}/rock_{r}",
                    position=[x, y, h / 2.0],
                    size=[w, w, h],
                    color=[0.35, 0.3, 0.28],
                )
            return

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_projected_gravity(self) -> np.ndarray:
        from isaacsim.core.utils.rotations import quat_to_rot_matrix

        _, orientation = self._robot.get_world_pose()
        rot = quat_to_rot_matrix(orientation)
        return (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)

    def _get_obs(self) -> np.ndarray:
        lin_vel = self._robot.get_linear_velocity().astype(np.float32)
        ang_vel = self._robot.get_angular_velocity().astype(np.float32)
        proj_grav = self._get_projected_gravity()
        qpos = self._robot.get_joint_positions().astype(np.float32)
        qvel = self._robot.get_joint_velocities().astype(np.float32)
        lane_onehot = np.zeros(self._num_lanes, dtype=np.float32)
        lane_onehot[self._lane_idx] = 1.0

        obs = np.concatenate([lin_vel, ang_vel, proj_grav, qpos, qvel, self._prev_action, lane_onehot])
        # Physics can produce transient outliers (contact events, drive
        # saturation) that briefly exceed the declared space bounds.
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._world.reset()
        self._step_count = 0
        self._prev_action = np.zeros(self._n_dof * 3, dtype=np.float32)

        self._lane_idx = int(self.np_random.integers(0, self._num_lanes))
        self._robot.set_world_pose(
            position=np.array([0.5, self._lane_y[self._lane_idx], self._spawn_height])
        )
        self._robot.set_joint_positions(self._default_joint_pos)
        # Start each episode from nominal compliance rather than whatever
        # gains the previous episode's last action left the joints at.
        self._controller.set_gains(kps=self._kp_nominal, kds=self._kd_nominal)

        for _ in range(10):  # settle
            self._world.step(render=False)

        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        pos_action = action[: self._n_dof]
        kp_action = action[self._n_dof : 2 * self._n_dof]
        kd_action = action[2 * self._n_dof :]

        target = self._default_joint_pos + pos_action * self._action_scale
        kp = self._kp_lo + (kp_action + 1.0) * 0.5 * (self._kp_hi - self._kp_lo)
        kd = self._kd_lo + (kd_action + 1.0) * 0.5 * (self._kd_hi - self._kd_lo)

        self._controller.set_gains(kps=kp, kds=kd)
        self._robot.apply_action(self._ArticulationAction(joint_positions=target))

        self._world.step(render=(self.render_mode == "human"))
        self._step_count += 1

        obs = self._get_obs()
        proj_grav = self._get_projected_gravity()
        base_pos, _ = self._robot.get_world_pose()
        lin_vel = self._robot.get_linear_velocity()
        ang_vel = self._robot.get_angular_velocity()
        qvel = self._robot.get_joint_velocities()

        forward_vel = float(lin_vel[0])
        # Track a target speed rather than reward raw velocity, so the policy
        # can't farm reward with a single fast lurch right before falling —
        # it has to sustain a matching pace over time.
        vel_tracking = float(np.exp(-((forward_vel - self._target_velocity) ** 2) / self._vel_tracking_sigma ** 2))
        upright = float(-proj_grav[2])
        action_rate = float(np.sum((action - self._prev_action) ** 2))
        joint_vel_cost = float(np.sum(qvel ** 2))
        ang_vel_cost = float(np.sum(ang_vel ** 2))

        reward = (
            self._forward_vel_weight * vel_tracking
            + self._upright_weight * upright
            + self._alive_bonus
            - self._action_rate_weight * action_rate
            - self._joint_vel_weight * joint_vel_cost
            - self._ang_vel_weight * ang_vel_cost
        )

        fell = bool(base_pos[2] < self._fall_height or proj_grav[2] > self._fall_projected_gravity_z)
        if fell:
            reward -= self._fall_penalty

        self._prev_action = action.astype(np.float32).copy()

        terminated = fell
        truncated = self._step_count >= self._max_episode_steps

        return obs, reward, terminated, truncated, {
            "lane": LANES[self._lane_idx],
            "forward_vel": forward_vel,
            "fell": fell,
        }

    def render(self):
        pass  # rendering is driven by world.step when render_mode="human"

    def close(self):
        self._world.stop()
