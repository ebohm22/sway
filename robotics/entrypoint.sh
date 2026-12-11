#!/usr/bin/env bash
set -e
source /opt/ros/jazzy/setup.bash
if [[ -f /workspace/robotics/ros_ws/install/setup.bash ]]; then
  source /workspace/robotics/ros_ws/install/setup.bash
fi
exec "$@"
