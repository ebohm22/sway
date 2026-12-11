#!/usr/bin/env bash
# Build the workspace, start the headless simulation, run scored baseline
# episodes, and stop everything again. Arguments go to `run_episodes`.
#
# From the repository root on the host:
#   docker compose -f robotics/compose.yaml run --rm -T dev \
#     robotics/scripts/run_baseline.sh --episodes 50 --seed 1000 --name my_run
#
# Environment: CAMERA=true|false (default true), GRASP_ASSIST=true|false
# (default false), RTF (default 1.0; 0 = as fast as possible).
# Results: /workspace/artifacts/baseline/<name>/; simulator logs:
# /workspace/artifacts/sim_logs/<timestamp>/.
set -eo pipefail  # no -u: the ROS setup scripts read unset variables

CAMERA=${CAMERA:-true}
GRASP_ASSIST=${GRASP_ASSIST:-false}
RTF=${RTF:-1.0}

source /opt/ros/jazzy/setup.bash
cd /workspace/robotics/ros_ws
colcon build --symlink-install >/tmp/colcon_build.log 2>&1 || { cat /tmp/colcon_build.log; exit 1; }
source install/setup.bash

log_dir=/workspace/artifacts/sim_logs/$(date +%Y%m%d-%H%M%S)
mkdir -p "$log_dir"
ros2 launch sway_sim sim.launch.py camera:="$CAMERA" grasp_assist:="$GRASP_ASSIST" \
  rtf:="$RTF" run_dir:="$log_dir" >"$log_dir/launch.log" 2>&1 &
trap 'bash /workspace/robotics/scripts/sim_stop.sh' EXIT

for _ in $(seq 1 180); do
  grep -q 'motion server up' "$log_dir/launch.log" && break
  sleep 1
done
grep -q 'motion server up' "$log_dir/launch.log" || { echo "simulation did not start; see $log_dir/launch.log"; exit 1; }

extra=()
[[ "$GRASP_ASSIST" == true ]] && extra+=(--grasp-assist)
ros2 run sway_sim run_episodes --rtf "$RTF" "${extra[@]}" "$@"
