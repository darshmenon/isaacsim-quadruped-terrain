# Status: Isaac Sim impedance, force analysis & sim coverage

**Date:** 2026-08-31  
**Repo:** `isaacsim-quadruped-terrain`  
**Note:** Nothing from this work has been committed/pushed (by request).

**Deeper sim coverage research (what we *can* do across stacks + both repos):** [SIM_COVERAGE.md](SIM_COVERAGE.md)

---

## Goal

Map robotics skills onto what we can do in **Isaac Sim** (and a light **MuJoCo** toy), then extend this quadruped project with:

- foot contact sensing  
- impedance A/B validation  
- motor torque + contact force analysis & plots  

---

## Done

### 1. Skill coverage (Isaac Sim)

| Theme | Status in this repo |
|---|---|
| Joints / links / physics load | Yes — ANYmal C USD |
| Position + variable impedance (kp/kd) | Yes |
| Effort / torque control mode | Yes — `control_mode: effort` |
| FK / dynamics | Explicit FK demo (`demo_fk.py`) + PhysX |
| Motion / trajectories | RL locomotion policy |
| URDF/SDF authoring workflow | Notes in `assets/README.md` + MJCF toy |
| Encoders / IMU-like state | Yes (joint + base obs) |
| Foot contact forces | Yes (`RigidContactView`) |
| Cameras | Not here (UR project has wrist cam) |
| VLA / manipulation | Not here — use `isaacsim-ur-rl` |
| ROS 2 / MoveIt / TF2 | Stub: `ros2_bridge/publish_joint_states.py` |
| Validate / tune / iterate | Train + eval + analysis scripts |

### 2. Foot contacts + impedance controls

**Files:** `envs/anymal_terrain_env.py`, `configs/ppo_terrain.yaml`, `train.py`, `run_policy.py`

- Per-foot `RigidContactView` on `LF/RF/LH/RH_FOOT`
- Forces always sampled for metrics; optional in obs via `enable_foot_forces` (default **false** so old checkpoints load)
- `fixed_impedance` — ignore policy kp/kd, use nominal gains
- `contact_soften_gain` — soften kp when mean foot `|F|` rises: `kp /= (1 + gain·|F|)`
- `reset(options={"lane": ...})` for per-lane eval
- Step `info` now includes: `kp`, `kd`, `tau_est`, foot forces (xyz + mags), stress-related scalars
- Fallback if `get_gains()` returns zeros: **kp=100, kd=5** (needed on this ANYmal asset/build)
- `control_mode: position | effort` — effort applies `tau = kp*(q_des−q)+kd*(−qd)` clipped to `max_effort`

### 3. Eval / premiere scripts

| Script | Purpose |
|---|---|
| `eval_impedance_ab.py` | Per-lane variable vs fixed impedance scoreboard |
| `premiere_demo.py` | Interview-style A/B showcase |
| `analyze_impedance.py` | Headless CSV log of τ + force (+ `--plot`) |
| `visualize_motor_stress.py` | Offline motor + force PNGs from CSV |
| `demo_fk.py` | Explicit base + foot FK snapshot |
| `ros2_bridge/publish_joint_states.py` | Publish `/joint_states` (+ optional TF) |

### 4. Motor stress + force visualization

From `logs/impedance_analysis/steps.csv`:

**Motor**

- `stress_timeseries_<lane>.png`
- `stress_bars.png`
- `stress_scatter.png` (force vs torque)
- `hot_joints.png`

**Force**

- `force_per_foot_<lane>.png`
- `force_share_<lane>.png`
- `force_bars.png`
- `force_vertical_<lane>.png` (Fz when xyz logged)

### 5. MuJoCo toy (multi-sim coverage)

| File | Purpose |
|---|---|
| `assets/quad_toy.xml` | 8-DoF toy quadruped + **6** lanes (flat/slope/stairs/rubble/bumps/slope_rubble) |
| `envs/mujoco_quad_env.py` | Impedance-style PD gym env |
| `run_mujoco_demo.py` | Open-loop trot demo (no Isaac) |

`mujoco>=3.1.0` added to `requirements.txt` (installed in shared `.venv`).

### 6. Headless run check (2026-08-31)

Command used:

```bash
OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python -u analyze_impedance.py \
  --model models/best_model.zip --headless --episodes-per-lane 1 \
  --plot --out logs/impedance_analysis
```

**Result (re-run after kp fallback):** non-zero kp/τ, **0% falls** on sampled lanes (variable + fixed). Full 6×2 + plots re-running in background (`logs/impedance_analysis/run_all.log`).

Earlier broken run had `kp=0` / `|τ|=0` before the fallback fix.

### 7. Also added

- Effort-mode impedance (`control_mode: effort`)
- FK demo (`demo_fk.py`)
- URDF/import notes (`assets/README.md`)
- ROS 2 joint_states bridge stub (`ros2_bridge/`)

---

## Left to do

### High priority

1. **Confirm analyze+plot finished** — check `run_all.log` for `EXIT:0` and PNGs under `logs/impedance_analysis/`
2. **Smoke-test ROS bridge** — `publish_joint_states.py` + `ros2 topic echo`
3. **Smoke-test FK demo** — `demo_fk.py --headless`
4. **Continue training** if you want a stronger locomotion policy than the ~150k checkpoint

### Medium priority

5. MoveIt 2 planning on top of the ROS bridge  
6. Domain randomization on terrain  
7. Base camera on ANYmal  
8. Train with `enable_foot_forces: true` (new obs dim → fresh run)

### Lower / other repo

9. Closed-loop ACT / VLA — `isaacsim-ur-rl`  
10. Gazebo twin (optional)  
11. CAD/FEA — not a sim task

### Process

12. **Commit when you ask** — large uncommitted set  
13. Always use `OMNI_KIT_ACCEPT_EULA=YES` for headless Kit launches

---

## How to run (cheat sheet)

```bash
# MuJoCo toy (no Isaac)
.venv/bin/python run_mujoco_demo.py

# Isaac impedance A/B
OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python eval_impedance_ab.py \
  --model models/best_model.zip --headless

# Motor + force analysis + plots
OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python analyze_impedance.py \
  --model models/best_model.zip --headless --plot

# FK snapshot
OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python demo_fk.py --headless

# ROS 2 joint_states
source /opt/ros/humble/setup.bash
OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python ros2_bridge/publish_joint_states.py \
  --headless --tf --duration 30
```

---

## Key paths

```
envs/anymal_terrain_env.py
envs/mujoco_quad_env.py
assets/quad_toy.xml
assets/README.md
analyze_impedance.py
visualize_motor_stress.py
eval_impedance_ab.py
premiere_demo.py
demo_fk.py
run_mujoco_demo.py
ros2_bridge/publish_joint_states.py
configs/ppo_terrain.yaml
logs/impedance_analysis/
STATUS.md
SIM_COVERAGE.md
```
