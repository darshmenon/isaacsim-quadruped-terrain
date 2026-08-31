Publishes `/joint_states` from the live Isaac ANYmal env while **rotating multi-terrain lanes**. Optional `odom→base` TF.

## Run

```bash
source /opt/ros/humble/setup.bash
OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python ros2_bridge/publish_joint_states.py \
  --headless --tf --lanes all --seconds-per-lane 8 --duration 60

# other terminal
source /opt/ros/humble/setup.bash
ros2 topic echo /joint_states --once
```

## Not included yet

- `cmd_vel` / joint command subscriber
- MoveIt 2 planning scene
- Full `robot_state_publisher` with URDF (see `assets/README.md`)
