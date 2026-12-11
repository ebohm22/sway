#!/usr/bin/env bash
# Stop every simulation process started from robotics/ros_ws inside this container:
# the launch, gz sim (which ignores SIGTERM while gz_ros2_control is loaded),
# move_group, the bridge and the Sway nodes. Safe to run when nothing is running.
set -u
patterns=(
  '^/usr/bin/python3 /opt/ros/jazzy/bin/ros2 launch sway_sim'
  '^gz sim'
  'lib/moveit_ros_move_group/move_group'
  'lib/ros_gz_bridge/parameter_bridge'
  'lib/robot_state_publisher/robot_state_publisher'
  'lib/tf2_ros/static_transform_publisher'
  'lib/sway_sim/'
  'lib/controller_manager/spawner'
  'lib/ros_gz_sim/create'
)
for p in "${patterns[@]}"; do pkill -INT -f "$p" 2>/dev/null; done
for _ in $(seq 1 30); do
  alive=0
  for p in "${patterns[@]}"; do pgrep -f "$p" >/dev/null 2>&1 && alive=1; done
  [[ $alive == 0 ]] && break
  sleep 0.2
done
for p in "${patterns[@]}"; do pkill -KILL -f "$p" 2>/dev/null; done
sleep 0.5
left=$(ps -eo pid,args | grep -E 'gz sim|move_group|parameter_bridge|robot_state_publisher|sway_sim' | grep -v -E 'grep|sim_stop' || true)
if [[ -n "$left" ]]; then echo "still running:"; echo "$left"; exit 1; fi
echo "simulation stopped"
