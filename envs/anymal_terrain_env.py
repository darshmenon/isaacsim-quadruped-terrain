# ANYmal C multi-terrain locomotion — Isaac Sim RL environment
# Gymnasium-compatible wrapper around Isaac Sim for PPO training.
#
# The Isaac Sim SimulationApp must be launched BEFORE importing this module.
# See train.py for the correct launch pattern.

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from envs.msd_compliance import MassSpringDamper3D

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
        previous action        (3 * n_dof)
        lane one-hot            (num_lanes)
        foot contact forces    (12) — optional, 4 feet x xyz when
                                  ``enable_foot_forces`` is True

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

    Set ``fixed_impedance=True`` to ignore the policy's kp/kd outputs and
    hold the USD nominal gains (used by ``eval_impedance_ab.py``).

    ``control_mode``:
      - ``"position"`` (default): PhysX drive PD via ``set_gains`` + joint
        position targets (variable impedance through kp/kd).
      - ``"effort"``: ``switch_control_mode("effort")`` and apply computed
        torques ``tau = kp*(q_des-q) + kd*(0-qd)`` clipped to ``max_effort``.

    Domain randomization (optional, from extended-DR Anymal configs):
      - ground friction ranges each reset
      - base mass perturbation each reset
      - random horizontal velocity pushes mid-episode

    MSD compliance (optional, from force-adaptive compliant locomotion):
      - foot contact force drives a virtual mass-spring-damper
      - deformation further softens commanded kp under load

    Reward:
        + forward (world +x) base velocity tracking
        + upright bonus
        + alive bonus
        - action-rate / joint-vel / ang-vel / torque / slip penalties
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
        torque_weight: float = 0.0,
        slip_weight: float = 0.0,
        fall_penalty: float = 20.0,
        fall_height: float = 0.35,
        fall_projected_gravity_z: float = -0.3,
        kp_scale_min: float = 0.2,
        kp_scale_max: float = 2.0,
        kd_scale_min: float = 0.2,
        kd_scale_max: float = 2.0,
        enable_foot_forces: bool = False,
        force_clip: float = 200.0,
        fixed_impedance: bool = False,
        contact_soften_gain: float = 0.0,
        control_mode: str = "position",
        max_effort: float = 80.0,
        # Domain randomization (ported from anymal extended-DR ranges)
        enable_domain_rand: bool = False,
        friction_static_range=(0.2, 1.5),
        friction_dynamic_range=(0.1, 1.2),
        mass_delta_kg: float = 10.0,
        push_velocity_xy: float = 1.5,
        push_interval_steps=(1000, 2000),
        # Virtual MSD force-yield compliance
        enable_msd: bool = False,
        msd_mass: float = 5.0,
        msd_stiffness: float = 800.0,
        msd_soften_scale: float = 8.0,
        max_episode_steps: int = 1000,
        physics_dt: float = 1 / 200,
        rendering_dt: float = 1 / 50,
    ):
        super().__init__()

        # Deferred Isaac Sim imports (SimulationApp must already be running)
        from isaacsim.core.api import World
        from isaacsim.core.api.robots import Robot
        from isaacsim.core.api.objects import FixedCuboid
        from isaacsim.core.api.sensors import RigidContactView
        from isaacsim.core.utils.rotations import euler_angles_to_quat
        from isaacsim.core.utils.stage import add_reference_to_stage
        from isaacsim.core.utils.types import ArticulationAction
        from isaacsim.storage.native import get_assets_root_path

        self._ArticulationAction = ArticulationAction

        if control_mode not in ("position", "effort"):
            raise ValueError("control_mode must be 'position' or 'effort'")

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
        self._torque_weight = float(torque_weight)
        self._slip_weight = float(slip_weight)
        self._fall_penalty = fall_penalty
        self._fall_height = fall_height
        self._fall_projected_gravity_z = fall_projected_gravity_z
        self._kp_scale_min = kp_scale_min
        self._kp_scale_max = kp_scale_max
        self._kd_scale_min = kd_scale_min
        self._kd_scale_max = kd_scale_max
        self._enable_foot_forces = enable_foot_forces
        self._force_clip = force_clip
        self._fixed_impedance = fixed_impedance
        # Soften commanded kp when mean foot |F| rises: kp /= (1 + gain * |F|).
        # 0 disables (default). Mirrors virtual compliance in isaacsim-ur-rl.
        self._contact_soften_gain = float(contact_soften_gain)
        self._control_mode = control_mode
        self._max_effort = float(max_effort)
        self._enable_domain_rand = bool(enable_domain_rand)
        self._friction_static_range = tuple(friction_static_range)
        self._friction_dynamic_range = tuple(friction_dynamic_range)
        self._mass_delta_kg = float(mass_delta_kg)
        self._push_velocity_xy = float(push_velocity_xy)
        lo, hi = push_interval_steps
        self._push_interval_lo = int(lo)
        self._push_interval_hi = int(max(hi, lo))
        self._enable_msd = bool(enable_msd)
        self._msd_soften_scale = float(msd_soften_scale)
        self._physics_dt = float(physics_dt)
        self._max_episode_steps = max_episode_steps
        self._step_count = 0
        self._steps_until_push = 10**9
        self._foot_names = ("LF_FOOT", "RF_FOOT", "LH_FOOT", "RH_FOOT")
        self._num_feet = len(self._foot_names)
        self._last_foot_forces = np.zeros(self._num_feet * 3, dtype=np.float32)
        self._last_kp = None
        self._last_kd = None
        self._last_q_des = None
        self._last_tau_est = None
        self._last_msd_x = np.zeros(3, dtype=np.float32)
        self._dr_static_friction = 0.8
        self._dr_dynamic_friction = 0.8
        self._dr_mass_delta = 0.0

        self._msd = MassSpringDamper3D(
            mass=msd_mass,
            stiffness=msd_stiffness,
            dt=self._physics_dt,
            force_clip=force_clip * self._num_feet,
        )

        # --- World & terrain ------------------------------------------------
        self._world = World(
            stage_units_in_meters=1.0,
            physics_dt=physics_dt,
            rendering_dt=rendering_dt,
        )

        self._ground = self._world.scene.add_default_ground_plane(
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

        # Foot contact views — one RigidContactView per foot (same API as the
        # UR wrist sensor in isaacsim-ur-rl). get_net_contact_forces() reports
        # net force on the body regardless of filter_paths_expr.
        self._foot_contacts = [
            RigidContactView(
                prim_paths_expr=f"/World/Anymal/{name}",
                filter_paths_expr=["/World/defaultGroundPlane"],
            )
            for name in self._foot_names
        ]

        self._world.reset()
        for view in self._foot_contacts:
            view.initialize()

        self._n_dof = self._robot.num_dof
        self._default_joint_pos = self._robot.get_joint_positions().copy()
        self._prev_action = np.zeros(self._n_dof * 3, dtype=np.float32)

        # Cache nominal body masses for DR (base link preferred).
        self._base_body_idx = 0
        self._nominal_body_masses = None
        try:
            view = self._robot._articulation_view  # noqa: SLF001
            names = [str(n).lower() for n in view.body_names]
            for key in ("base", "trunk", "body"):
                if key in names:
                    self._base_body_idx = names.index(key)
                    break
            masses = np.asarray(view.get_body_masses(), dtype=np.float32)
            # API may return (num_envs, num_bodies) or (num_bodies,).
            self._nominal_body_masses = masses.reshape(-1, masses.shape[-1])[0].copy()
        except Exception as exc:  # noqa: BLE001 — optional DR path
            print(f"[AnymalTerrainEnv] body-mass DR unavailable: {exc}")

        # --- Impedance gains ------------------------------------------------
        # Scale the policy's per-step kp/kd around each joint's nominal (USD)
        # gains, rather than a fixed absolute range, so this adapts to
        # whatever drive stiffness/damping the ANYmal C asset ships with.
        self._controller = self._robot.get_articulation_controller()
        kp_nominal, kd_nominal = self._controller.get_gains()
        self._kp_nominal = np.asarray(kp_nominal, dtype=np.float32).reshape(-1)
        self._kd_nominal = np.asarray(kd_nominal, dtype=np.float32).reshape(-1)
        # Some Isaac builds / ANYmal USD setups report zeros from get_gains()
        # even though PhysX position drives are active. Fall back so variable
        # impedance and tau estimates are meaningful.
        if self._kp_nominal.size != self._n_dof or float(np.max(np.abs(self._kp_nominal))) < 1e-3:
            print(
                "[AnymalTerrainEnv] get_gains() returned empty/zero stiffness; "
                "falling back to kp=100, kd=5 for impedance control."
            )
            self._kp_nominal = np.full(self._n_dof, 100.0, dtype=np.float32)
            self._kd_nominal = np.full(self._n_dof, 5.0, dtype=np.float32)
            self._controller.set_gains(kps=self._kp_nominal, kds=self._kd_nominal)
        self._kp_lo = self._kp_nominal * self._kp_scale_min
        self._kp_hi = self._kp_nominal * self._kp_scale_max
        self._kd_lo = self._kd_nominal * self._kd_scale_min
        self._kd_hi = self._kd_nominal * self._kd_scale_max
        self._last_kp = self._kp_nominal.copy()
        self._last_kd = self._kd_nominal.copy()
        self._last_q_des = self._default_joint_pos.copy()
        self._last_tau_est = np.zeros(self._n_dof, dtype=np.float32)

        if self._control_mode == "effort":
            # Zero internal drive PD so our computed torque is not fought.
            self._controller.switch_control_mode("effort")
            self._controller.set_gains(
                kps=np.zeros(self._n_dof, dtype=np.float32),
                kds=np.zeros(self._n_dof, dtype=np.float32),
            )

        # --- Spaces -------------------------------------------------------
        # Base proprioception + prev action + lane one-hot; foot forces are
        # optional so existing impedance checkpoints stay loadable when
        # enable_foot_forces is False (default).
        obs_dim = 3 + 3 + 3 + self._n_dof * 5 + self._num_lanes
        if self._enable_foot_forces:
            obs_dim += self._num_feet * 3

        obs_parts = [
            np.full(3, 10.0, dtype=np.float32),   # base lin vel
            np.full(3, 20.0, dtype=np.float32),   # base ang vel
            np.full(3, 1.5, dtype=np.float32),    # projected gravity
            np.full(self._n_dof, 2 * np.pi, dtype=np.float32),  # joint pos
            np.full(self._n_dof, 30.0, dtype=np.float32),       # joint vel
            np.full(self._n_dof * 3, 1.0, dtype=np.float32),    # prev action (pos + kp + kd)
            np.full(self._num_lanes, 1.0, dtype=np.float32),    # lane one-hot
        ]
        if self._enable_foot_forces:
            obs_parts.append(np.full(self._num_feet * 3, self._force_clip, dtype=np.float32))
        obs_hi = np.concatenate(obs_parts)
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

    def _get_foot_forces(self) -> np.ndarray:
        """Net contact force on each foot (4 x xyz), world frame, clipped."""
        forces = []
        for view in self._foot_contacts:
            force = view.get_net_contact_forces()
            force = np.asarray(force, dtype=np.float32).reshape(-1)[:3]
            force = np.clip(force, -self._force_clip, self._force_clip)
            forces.append(force)
        out = np.concatenate(forces).astype(np.float32)
        self._last_foot_forces = out
        return out

    def _sample_uniform(self, lo_hi) -> float:
        lo, hi = float(lo_hi[0]), float(lo_hi[1])
        return float(self.np_random.uniform(lo, hi))

    def _apply_domain_rand(self) -> None:
        """Resample friction / base mass for this episode (extended-DR ranges)."""
        if not self._enable_domain_rand:
            self._dr_static_friction = 0.8
            self._dr_dynamic_friction = 0.8
            self._dr_mass_delta = 0.0
            return

        self._dr_static_friction = self._sample_uniform(self._friction_static_range)
        self._dr_dynamic_friction = self._sample_uniform(self._friction_dynamic_range)
        # Keep dynamic <= static for a plausible Coulomb model.
        self._dr_dynamic_friction = min(self._dr_dynamic_friction, self._dr_static_friction)

        try:
            mat = self._ground.get_applied_physics_material()
            if mat is not None:
                mat.set_static_friction(self._dr_static_friction)
                mat.set_dynamic_friction(self._dr_dynamic_friction)
        except Exception as exc:  # noqa: BLE001
            print(f"[AnymalTerrainEnv] friction DR failed: {exc}")

        self._dr_mass_delta = 0.0
        if self._nominal_body_masses is not None and self._mass_delta_kg > 0.0:
            try:
                masses = self._nominal_body_masses.copy()
                delta = float(self.np_random.uniform(-self._mass_delta_kg, self._mass_delta_kg))
                masses[self._base_body_idx] = max(1.0, masses[self._base_body_idx] + delta)
                self._robot._articulation_view.set_body_masses(  # noqa: SLF001
                    masses.reshape(1, -1)
                )
                self._dr_mass_delta = delta
            except Exception as exc:  # noqa: BLE001
                print(f"[AnymalTerrainEnv] mass DR failed: {exc}")

        if self._push_velocity_xy > 0.0:
            self._steps_until_push = int(
                self.np_random.integers(self._push_interval_lo, self._push_interval_hi + 1)
            )
        else:
            self._steps_until_push = 10**9

    def _maybe_push(self) -> None:
        if not self._enable_domain_rand or self._push_velocity_xy <= 0.0:
            return
        self._steps_until_push -= 1
        if self._steps_until_push > 0:
            return
        # Add a horizontal velocity impulse (Isaac Lab style push_by_setting_velocity).
        vel = self._robot.get_linear_velocity().astype(np.float32).copy()
        vel[0] += float(self.np_random.uniform(-self._push_velocity_xy, self._push_velocity_xy))
        vel[1] += float(self.np_random.uniform(-self._push_velocity_xy, self._push_velocity_xy))
        self._robot.set_linear_velocity(vel)
        self._steps_until_push = int(
            self.np_random.integers(self._push_interval_lo, self._push_interval_hi + 1)
        )

    def _update_msd(self) -> float:
        """Integrate virtual MSD from net foot force; return ||x_def||."""
        if not self._enable_msd:
            self._last_msd_x[:] = 0.0
            return 0.0
        forces = self._last_foot_forces.reshape(self._num_feet, 3)
        f_net = forces.sum(axis=0)
        self._last_msd_x = self._msd.step(f_net)
        return self._msd.deformation_norm

    def _get_obs(self) -> np.ndarray:
        lin_vel = self._robot.get_linear_velocity().astype(np.float32)
        ang_vel = self._robot.get_angular_velocity().astype(np.float32)
        proj_grav = self._get_projected_gravity()
        qpos = self._robot.get_joint_positions().astype(np.float32)
        qvel = self._robot.get_joint_velocities().astype(np.float32)
        lane_onehot = np.zeros(self._num_lanes, dtype=np.float32)
        lane_onehot[self._lane_idx] = 1.0

        parts = [lin_vel, ang_vel, proj_grav, qpos, qvel, self._prev_action, lane_onehot]
        if self._enable_foot_forces:
            parts.append(self._get_foot_forces())
        else:
            # Still sample forces for info metrics without changing obs dim.
            self._get_foot_forces()
        obs = np.concatenate(parts)
        # Physics can produce transient outliers (contact events, drive
        # saturation) that briefly exceed the declared space bounds.
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._world.reset()
        # world.reset() invalidates the physics simulation view, so contact
        # views must be re-initialized after every hard reset.
        for view in self._foot_contacts:
            view.initialize()
        self._step_count = 0
        self._prev_action = np.zeros(self._n_dof * 3, dtype=np.float32)
        self._last_foot_forces = np.zeros(self._num_feet * 3, dtype=np.float32)
        self._msd.reset()
        self._last_msd_x[:] = 0.0

        if options and "lane" in options:
            lane = options["lane"]
            if isinstance(lane, str):
                if lane not in LANES:
                    raise ValueError(f"Unknown lane {lane!r}; expected one of {LANES}")
                self._lane_idx = LANES.index(lane)
            else:
                self._lane_idx = int(lane) % self._num_lanes
        else:
            self._lane_idx = int(self.np_random.integers(0, self._num_lanes))
        self._robot.set_world_pose(
            position=np.array([0.5, self._lane_y[self._lane_idx], self._spawn_height])
        )
        self._robot.set_joint_positions(self._default_joint_pos)
        # Start each episode from nominal compliance rather than whatever
        # gains the previous episode's last action left the joints at.
        if self._control_mode == "position":
            self._controller.set_gains(kps=self._kp_nominal, kds=self._kd_nominal)

        self._apply_domain_rand()

        for _ in range(10):  # settle
            self._world.step(render=False)

        return self._get_obs(), {
            "lane": LANES[self._lane_idx],
            "dr_static_friction": self._dr_static_friction,
            "dr_dynamic_friction": self._dr_dynamic_friction,
            "dr_mass_delta": self._dr_mass_delta,
            "enable_domain_rand": self._enable_domain_rand,
            "enable_msd": self._enable_msd,
        }

    def step(self, action: np.ndarray):
        pos_action = action[: self._n_dof]
        kp_action = action[self._n_dof : 2 * self._n_dof]
        kd_action = action[2 * self._n_dof :]

        target = self._default_joint_pos + pos_action * self._action_scale
        if self._fixed_impedance:
            kp = self._kp_nominal.copy()
            kd = self._kd_nominal.copy()
        else:
            kp = self._kp_lo + (kp_action + 1.0) * 0.5 * (self._kp_hi - self._kp_lo)
            kd = self._kd_lo + (kd_action + 1.0) * 0.5 * (self._kd_hi - self._kd_lo)

        # Contact-aware softening: reduce stiffness when feet are loaded.
        # Uses previous-step foot forces (forces are measured after the step).
        if self._contact_soften_gain > 0.0:
            foot_mags = np.linalg.norm(
                self._last_foot_forces.reshape(self._num_feet, 3), axis=1
            )
            mean_f = float(np.mean(foot_mags))
            soften = 1.0 / (1.0 + self._contact_soften_gain * mean_f)
            kp = kp * soften

        # MSD yield: further soften kp when virtual deformation grows under force.
        msd_norm = float(np.linalg.norm(self._last_msd_x))
        if self._enable_msd and self._msd_soften_scale > 0.0 and msd_norm > 0.0:
            kp = kp / (1.0 + self._msd_soften_scale * msd_norm)

        qpos = self._robot.get_joint_positions()
        qvel = self._robot.get_joint_velocities()
        tau = kp * (target - qpos) + kd * (0.0 - qvel)

        if self._control_mode == "effort":
            tau = np.clip(tau, -self._max_effort, self._max_effort)
            self._robot.apply_action(self._ArticulationAction(joint_efforts=tau))
        else:
            self._controller.set_gains(kps=kp, kds=kd)
            self._robot.apply_action(self._ArticulationAction(joint_positions=target))

        self._maybe_push()
        self._world.step(render=(self.render_mode == "human"))
        self._step_count += 1

        obs = self._get_obs()
        msd_norm = self._update_msd()
        proj_grav = self._get_projected_gravity()
        base_pos, _ = self._robot.get_world_pose()
        lin_vel = self._robot.get_linear_velocity()
        ang_vel = self._robot.get_angular_velocity()
        qpos = self._robot.get_joint_positions()
        qvel = self._robot.get_joint_velocities()

        # Commanded impedance torque (effort mode applies this directly;
        # position mode estimates the drive law for analysis).
        self._last_kp = np.asarray(kp, dtype=np.float32).copy()
        self._last_kd = np.asarray(kd, dtype=np.float32).copy()
        self._last_q_des = np.asarray(target, dtype=np.float32).copy()
        self._last_tau_est = np.asarray(tau, dtype=np.float32).copy()

        forward_vel = float(lin_vel[0])
        # Track a target speed rather than reward raw velocity, so the policy
        # can't farm reward with a single fast lurch right before falling —
        # it has to sustain a matching pace over time.
        vel_tracking = float(np.exp(-((forward_vel - self._target_velocity) ** 2) / self._vel_tracking_sigma ** 2))
        upright = float(-proj_grav[2])
        action_rate = float(np.sum((action - self._prev_action) ** 2))
        joint_vel_cost = float(np.sum(qvel ** 2))
        ang_vel_cost = float(np.sum(ang_vel ** 2))
        torque_cost = float(np.sum(self._last_tau_est ** 2))

        # Slip proxy: large horizontal foot force while loaded (fighting the ground).
        foot_f = self._last_foot_forces.reshape(self._num_feet, 3)
        foot_mags = np.linalg.norm(foot_f, axis=1)
        contact = foot_mags > 5.0
        lateral = np.linalg.norm(foot_f[:, :2], axis=1)
        slip_cost = float(np.sum(lateral[contact] ** 2)) if np.any(contact) else 0.0

        reward = (
            self._forward_vel_weight * vel_tracking
            + self._upright_weight * upright
            + self._alive_bonus
            - self._action_rate_weight * action_rate
            - self._joint_vel_weight * joint_vel_cost
            - self._ang_vel_weight * ang_vel_cost
            - self._torque_weight * torque_cost
            - self._slip_weight * slip_cost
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
            "base_x": float(base_pos[0]),
            "foot_force_mean": float(np.mean(foot_mags)),
            "foot_force_max": float(np.max(foot_mags)),
            "foot_forces": self._last_foot_forces.copy(),
            "foot_force_mags": foot_mags.astype(np.float32),
            "kp_mean": float(np.mean(self._last_kp)),
            "kd_mean": float(np.mean(self._last_kd)),
            "tau_est_rms": float(np.sqrt(np.mean(self._last_tau_est ** 2))),
            "tau_est_abs_mean": float(np.mean(np.abs(self._last_tau_est))),
            "tau_est_abs_max": float(np.max(np.abs(self._last_tau_est))),
            "tau_hot_joint": int(np.argmax(np.abs(self._last_tau_est))),
            "tau_est": self._last_tau_est.copy(),
            "kp": self._last_kp.copy(),
            "kd": self._last_kd.copy(),
            "q_des": self._last_q_des.copy(),
            "fixed_impedance": self._fixed_impedance,
            "contact_soften_gain": self._contact_soften_gain,
            "control_mode": self._control_mode,
            "msd_deform": self._last_msd_x.copy(),
            "msd_deform_norm": float(msd_norm),
            "slip_cost": slip_cost,
            "dr_static_friction": self._dr_static_friction,
            "dr_dynamic_friction": self._dr_dynamic_friction,
            "dr_mass_delta": self._dr_mass_delta,
            "enable_domain_rand": self._enable_domain_rand,
            "enable_msd": self._enable_msd,
        }

    def render(self):
        pass  # rendering is driven by world.step when render_mode="human"

    def close(self):
        self._world.stop()
