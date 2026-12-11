#!/usr/bin/env bash
# Run a command with ROS 2 Jazzy and robotics/ros_ws sourced. `docker exec`
# bypasses the image's entrypoint, so use this for commands in a running dev
# container:
#   docker exec sway_sim robotics/scripts/in_ros.sh ros2 run sway_sim sim_tool poses
set -e
source /opt/ros/jazzy/setup.bash
if [[ -f /workspace/robotics/ros_ws/install/setup.bash ]]; then
  source /workspace/robotics/ros_ws/install/setup.bash
fi
exec "$@"
