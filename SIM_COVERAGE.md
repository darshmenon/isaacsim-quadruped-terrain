# Sim coverage research (Isaac Sim + related stacks)

**Date:** 2026-08-31  
**Scope:** Robotics skills in sim — joints / actuation / control / ROS 2 / sensors / VLA  
**Repos checked:** `isaacsim-quadruped-terrain`, `isaacsim-ur-rl`  
**Sources:** NVIDIA Isaac ROS / MoveIt–Isaac tutorials, Gazebo sensor docs, MuJoCo–ROS2 control, Isaac Lab / GR00T VLA docs, local code audit

Related: [STATUS.md](STATUS.md) (implementation checklist for this repo).

---

## How to read this

| Tag | Meaning |
|---|---|
| **HAVE** | Already demonstrated in code (this repo and/or `isaacsim-ur-rl`) |
| **CAN (Isaac)** | Feasible in Isaac Sim / Isaac Lab / Isaac ROS with known APIs or official tutorials |
| **CAN (other)** | Feasible outside Isaac (MuJoCo, Gazebo, Pinocchio, etc.) |
| **NOT sim** | Needs CAD / lab / industrial process — not a simulator checkbox |

---

## Skill area → feasibility map

### 1. Design joints, links, actuation; strength, alignment, load handling

| | |
|---|---|
| **HAVE** | Load via PhysX contacts (ANYmal feet, UR wrist); multi-terrain contact; motor/τ + force analysis plots |
| **CAN (Isaac)** | Contact / joint force logging; articulation mass properties; stress-style metrics from τ and \|F\| |
| **NOT sim** | True mechanical design, FEA, bearing/gear selection drawings |

**Portfolio angle:** Show contact + motor-stress analysis (`analyze_impedance.py`, `visualize_motor_stress.py`) as *load-aware control validation*, not as CAD.

---

### 2. Select / size / integrate actuators, transmissions, gears

| | |
|---|---|
| **HAVE (ur)** | Torque logging, gain sweeps, motor-sizing style reports (`analyze_impedance_motors.py`, `docs/motor_sizing_report.md`) — numbers need sanity checks |
| **CAN (Isaac)** | Peak \|τ\| envelopes from impedance law; effort limits; duty-cycle histograms |
| **NOT sim** | Catalog motor pick, gearbox thermal derating, real datasheet matching |

**Next useful step:** After kp fallback fix, quote peak \|τ\| / \|F\| per terrain from real ANYmal runs; cross-check vs UR arm report.

---

### 3. FK / IK, dynamics, advanced control (position, velocity, torque, impedance)

| Mode | HAVE | CAN |
|---|---|---|
| Position | Quad + UR | — |
| Variable impedance (joint) | Quad (kp/kd in action); UR effort-mode impedance | Cartesian / OSC |
| Torque / effort | UR `switch_control_mode("effort")` | Port effort mode to ANYmal |
| Velocity | Implicit via PD tracking | Explicit vel controllers |
| FK | PhysX / MuJoCo forward | Explicit FK module for interview demos |
| IK | UR numerical IK attempt (accuracy poor today) | Analytic UR IK; Lula / cuMotion |
| Dynamics (M, g, Coriolis) | Implicit PhysX | Pinocchio or PhysX articulation mass matrix APIs |

**Research note:** Isaac ROS gear-assembly workflows use **impedance controllers** under RL policies for contact-rich tasks ([Isaac ROS gear assembly](https://nvidia-isaac-ros.github.io/v/release-4.6/reference_workflows/isaac_for_manipulation/tutorials/sim_to_real/tutorial_gear_assembly.html)).

---

### 4. Motion planning, trajectory generation, real-time control pipelines

| | |
|---|---|
| **HAVE** | RL policies as motion generators (PPO locomotion, SAC reach); scripted demos; open-loop MuJoCo trot |
| **CAN (Isaac)** | cuRobo / Lula / RMPFlow; Isaac ROS **cuMotion** + MoveIt execute |
| **CAN (ROS)** | MoveIt 2 planning → `topic_based_ros2_control` → Isaac joint command topics ([MoveIt Isaac Panda tutorial](https://github.com/moveit/moveit2_tutorials/blob/main/doc/how_to_guides/isaac_panda/isaac_panda_tutorial.rst)) |
| **Missing today** | Classical collision-aware planner in either repo |

**Biggest remaining gap:** ROS 2 + MoveIt bridge (~1 week if following NVIDIA / MoveIt guides).

---

### 5. Mechanical designs → URDF/SDF → sim / ROS 2 / control

| | |
|---|---|
| **HAVE** | Stock Isaac USD (ANYmal, UR10); MuJoCo MJCF toy (`assets/quad_toy.xml`) |
| **CAN (Isaac)** | URDF → USD import; Robot Description Editor; XRDF for cuMotion |
| **CAN (Gazebo)** | Native URDF/SDF + sensor plugins (camera, IMU, F/T, contact) |
| **CAN (MuJoCo)** | URDF→MJCF conversion; `mujoco_ros2_control` for FTS/IMU/cameras |
| **Missing today** | Custom URDF package + documented import in either repo |

---

### 6. Sensors: encoders, IMUs, F/T, current, cameras + feedback control

| Sensor | Quad | UR | CAN |
|---|---|---|---|
| Joint encoders (pos/vel) | HAVE | HAVE | — |
| IMU-like | Base lin/ang + projected g | Partial | Isaac IMU / MuJoCo accel+gyro sites |
| Force / contact | 4× foot `RigidContactView` | Wrist net force | Full 6-axis via contact force data APIs |
| Torque (F/T moment) | No | Zeroed in v1 | `get_contact_force_data` / moments |
| Current | No | No | Proxy via τ / R model; not true electrical |
| Cameras | No | Wrist RGB | Depth / multi-cam in Isaac |

**Feedback control HAVE:** Variable impedance; contact soften; virtual compliance (UR).

---

### 7. Vision–Language–Action (VLA) pipelines

| | |
|---|---|
| **HAVE (ur)** | Demo collection → LeRobot package → ACT train; SmolVLA config stub; camera in force env |
| **CAN** | OpenVLA / SmolVLA / **Isaac GR00T** fine-tune on sim demos; Isaac Lab RLinf VLA post-training |
| **Blocked / gap** | Closed-loop ACT in Isaac (py3.10 vs lerobot py3.12); full language-conditioned eval |
| **Quad** | Wrong embodiment for VLA manip — keep on UR |

**Research note:** NVIDIA documents GR00T fine-tune on sim teleop data and Isaac Lab VLA RL post-training; VLA demos are best shown via **ur** ACT/SmolVLA path, not the dog.

---

### 8. Validate via simulation, tuning, prototyping, iterative optimization

| | |
|---|---|
| **HAVE** | Train/eval loops; impedance A/B; motor/force CSV+PNG; premiere demos; MuJoCo smoke tests |
| **CAN** | Domain randomization; gain sweeps; fixed vs variable tables; sim-to-real with Isaac ROS impedance |
| **Gap** | Stronger policies (quad falls often); credible absolute τ / IK numbers on UR |

---

### 9. Cross-team delivery (mech / EE / AI / software)

| | |
|---|---|
| **HAVE** | End-to-end scripts spanning control, sensing, RL/IL, analysis docs |
| **CAN** | Shared URDF + ROS 2 interfaces as the “integration contract” |
| **NOT sim** | Actual org collaboration process |

---

## Skills checklist (tools / foundations)

| Requirement | Coverage |
|---|---|
| Kinematics, dynamics, control, actuation | **Strong** in-sim (control); dynamics/IK need explicit demos |
| ROS 2 (nodes, topics, services, actions, TF2, MoveIt 2, HW) | **Gap** — doable via Isaac ROS + `topic_based_ros2_control` |
| Mechanical systems / actuators / load analysis | **Partial** — force/τ analysis; not CAD |
| Gazebo / Isaac / MuJoCo | **Isaac + MuJoCo HAVE** (quad); Gazebo not started |
| VLA architectures | **Partial** — ACT pipeline on UR; closed-loop pending |
| URDF/SDF → sim/real workflows | **Gap** — USD-only + MJCF toy |
| Perception + real-time feedback | **Partial** — UR camera + force; quad proprio + feet |
| End-to-end concept → deployment | **Strong story** if ROS bridge + closed-loop ACT land |

---

## Recommended build order (impact × effort)

```text
1. Re-run quad analyze after kp fallback → credible τ/F plots     [days]
2. Quad effort-mode impedance (copy UR pattern)                  [days]
3. Explicit FK + analytic/Lula IK demo on UR                     [days]
4. ROS 2 bridge: joint_states + TF + cmd (MoveIt later)          [~1 week]
5. Custom URDF → Isaac import doc (even for UR10 stock)          [days]
6. Closed-loop ACT eval (IPC / torch-only) on UR                 [1–2 days]
7. Optional: Gazebo twin OR base camera on ANYmal                [later]
8. Skip as “done in CAD”: gear FEA, industrial years claim
```

---

## What Isaac Sim specifically unlocks (from vendor docs)

1. **High-fidelity contact + RTX sensors** for force-aware and vision policies  
2. **ROS 2 bridge** with MoveIt via topic-based `ros2_control` (joint state / command topics)  
3. **Impedance-friendly** sim-to-real stacks (NVIDIA manipulation / gear insertion examples)  
4. **cuMotion / Lula** for planning next to RL  
5. **GR00T / Isaac Lab VLA** path for language-conditioned manip (UR side)

MuJoCo/Gazebo still matter for multi-sim fluency: this repo’s MuJoCo toy covers the MuJoCo line; Gazebo remains the cleanest path for classic URDF+plugin sensor demos if needed.

---

## Cross-repo ownership

| Theme | Primary repo |
|---|---|
| Legged locomotion, terrain, variable impedance, foot forces, MuJoCo twin | **isaacsim-quadruped-terrain** |
| Arm reach, effort impedance, wrist force/camera, ACT/VLA, motor sizing notes | **isaacsim-ur-rl** |
| ROS 2 / MoveIt / TF2 | **New package or either repo** — not started |
| Gazebo | **Optional third stack** |

---

## Bottom line

Almost every **software / control / sensing / validation** skill area above is doable in Isaac Sim (plus MuJoCo for the multi-sim line).  

**Already strong:** impedance, contact force, RL control, analysis/viz, UR camera + ACT data path, MuJoCo toy.  

**Highest-leverage remaining:** (1) ROS 2 + TF2 + MoveIt bridge, (2) URDF workflow, (3) closed-loop VLA/ACT, (4) explicit IK/dynamics demos, (5) credible τ numbers after the kp fix.  

**Do not chase in sim:** mechanical CAD/FEA, gear catalog selection.
