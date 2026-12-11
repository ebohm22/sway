# Sway robotics environment

This directory provides the Linux base for the pick-and-place milestones:

- Ubuntu 24.04 (`ros:jazzy-ros-base-noble`)
- ROS 2 Jazzy
- Gazebo Harmonic through the Jazzy `ros_gz` packages
- MoveIt 2 and the Panda MoveIt resources
- `gz_ros2_control` and its demo packages
- Rust 1.96 with Clippy and rustfmt

The container is pinned to image digests. The package lock records the package versions resolved while the image was built. The current lock is for native Linux ARM64, matching the development Mac; validate a separate AMD64 lock before deploying to an x86 host.

Build and open the environment from the repository root:

```bash
docker compose -f robotics/compose.yaml build
docker compose -f robotics/compose.yaml run --rm dev bash
```

Inside the container, the ROS environment is sourced by the entrypoint. Useful checks are:

```bash
ros2 pkg prefix moveit_ros_move_group
gz sim --versions
cargo test --locked
cargo clippy --all-targets --locked -- -D warnings
```

The robotics baseline uses the Panda model because Jazzy ships its URDF, SRDF, MoveIt configuration, controllers, and gripper resources together.

## Simulation baseline (parallel track to M1/M2)

`ros_ws/` holds the plan's parallel simulation track: the Panda in headless Gazebo, the motion server that Sway's `motion` module will talk to (M6), and a scripted pick-and-place baseline with an episode runner (M8). The baseline reads ground-truth poses and categories from Gazebo; there is no perception yet (M7). Its placement rate is the number `sorter.sway` must match or beat.

```text
ros_ws/src/
  sway_interfaces/        Grasp, Place, Nudge, LookCloser actions; Hold service
  sway_sim/
    config/layout.yaml    bins, object area, table, camera: the single source of truth
    config/*.yaml         ros2_control controllers, MoveIt controller mapping
    urdf/panda_gz.urdf.xacro   Panda + gz_ros2_control (reuses moveit_resources meshes)
    launch/sim.launch.py  Gazebo + robot + controllers + bridge + move_group + motion server
    sway_sim/             Python package (see below)
    test/                 pytest unit tests (no ROS or simulator needed)
scripts/
  run_baseline.sh         build, start the simulation, run scored episodes, stop
  in_ros.sh               run a command with ROS sourced (for `docker exec`)
  sim_stop.sh             stop every simulation process in the container
```

Python modules in `sway_sim/sway_sim/`: `motion_server` (the node), `baseline` (the scripted strategy), `episode_runner`, `sim_world` (Gazebo ground truth, spawning), `ros_clients`, `sim_tool`, `camera_check`, `watchdog_check`, and the ROS-free `layout`, `objects`, `world_sdf`, `worldgen`, `scoring`, `stats`, `geometry`.

### Build and test

From the repository root:

```bash
docker compose -f robotics/compose.yaml run --rm -T dev bash -lc \
  'cd robotics/ros_ws && colcon build --symlink-install'
docker compose -f robotics/compose.yaml run --rm -T dev \
  python3 -m pytest -q robotics/ros_ws/src/sway_sim/test
```

The unit tests cover deterministic world generation from a seed, scoring geometry, the object shapes against the Panda hand's clearances, the kinematics used to seed IK, the world SDF, the layout, the confidence intervals and the baseline's grasp planning.

### Run scored episodes in one command

```bash
docker compose -f robotics/compose.yaml run --rm -T dev \
  robotics/scripts/run_baseline.sh --episodes 50 --seed 1000 --name my_run
# grasp assist (see below), no camera, as fast as possible:
docker compose -f robotics/compose.yaml run --rm -T -e GRASP_ASSIST=true -e CAMERA=false -e RTF=0 dev \
  robotics/scripts/run_baseline.sh --episodes 10 --seed 1000 --name my_fast_assist_run
```

Each episode is written to `artifacts/baseline/<name>/episode_<seed>.json` (the objects the seed generated, every Grasp/Place/Nudge call with its result and duration, the final location of every object, sim and wall time) and the run's `summary.json` is rewritten after every episode. `--episode-seed N` re-runs exactly one episode; `--rtf 0` runs as fast as possible (sent to Gazebo as a target of 1000, because gz-sim ignores factors of 0 or below; development only); `--no-release-slots` releases every object at the bin pose itself; `--min-spacing 0.08` makes the table more cluttered (and changes what a seed generates). The runner prints the placement rate with a 95% Wilson interval over objects and a 95% bootstrap interval over episodes (objects in one episode are not independent); `run_episodes --summarize <dir>` recomputes a run's summary from its episode files.

### Interactive use

```bash
docker compose -f robotics/compose.yaml run -d --name sway_sim dev sleep infinity
docker exec sway_sim bash -c 'cd robotics/ros_ws && source /opt/ros/jazzy/setup.bash && colcon build --symlink-install'
docker exec -d sway_sim robotics/scripts/in_ros.sh bash -c \
  'ros2 launch sway_sim sim.launch.py camera:=true > /tmp/sim.log 2>&1'
docker exec sway_sim robotics/scripts/in_ros.sh ros2 run sway_sim camera_check --seconds 10 --save /workspace/artifacts/camera
docker exec sway_sim robotics/scripts/in_ros.sh ros2 run sway_sim sim_tool spawn --seed 7
docker exec sway_sim robotics/scripts/in_ros.sh ros2 run sway_sim sim_tool pick cup_2 --seed 7
docker exec sway_sim robotics/scripts/in_ros.sh ros2 run sway_sim sim_tool nudge box_0 --dy 1
docker exec sway_sim robotics/scripts/in_ros.sh ros2 run sway_sim sim_tool look cup_3
docker exec sway_sim robotics/scripts/in_ros.sh ros2 run sway_sim run_episodes --episodes 5 --seed 1
docker exec sway_sim robotics/scripts/in_ros.sh ros2 run sway_sim watchdog_check --trials 5
docker exec sway_sim robotics/scripts/sim_stop.sh
docker rm -f sway_sim
```

`sim.launch.py` arguments: `camera` (default `true`), `render_engine` (`ogre2`), `rtf` (`1.0`, `0` = as fast as possible), `grasp_assist` (`false`), `watchdog_timeout` (`0.3`), `motion_server`, `move_group`, `layout`, `gz_verbosity`, `run_dir`. Stopping a launch takes about 15 s because `gz sim` ignores SIGTERM while `gz_ros2_control` is loaded and is killed after the timeout; `sim_stop.sh` is faster. Do not run two simulations on one Docker host at the same time: gz-transport discovery is not limited to the container.

### What runs

- `gz sim -s -r --headless-rendering` (no GUI) with a world generated at launch from `config/layout.yaml`: table, five open bins, floor, sun and the overhead RGB-D camera. DART physics at 1 ms steps.
- The Panda from `moveit_resources_panda_description`, fixed to the world, with `gz_ros2_control/GazeboSimSystem`: `joint_state_broadcaster` (100 Hz requested; about 80 Hz measured, since it runs on every third cycle of the 250 Hz loop), `panda_arm_controller` (JointTrajectoryController, position interface) and `panda_hand_controller` (GripperActionController, position interface; the second finger is a mimic joint, driven by gz_ros2_control because DART in gz-physics has no mimic constraint). Controller manager at 250 Hz of simulated time.
- `move_group` with `use_sim_time` and OMPL, using `moveit_resources_panda_moveit_config`'s SRDF and kinematics.
- `ros_gz_bridge`: `/clock`, the camera topics, and the `/world/sway_pick_place/{create,remove,set_pose}` services.
- The motion server (`use_sim_time` off: its timeouts and the watchdog are wall-clock).

### World layout

All poses are in `panda_link0`, which coincides with the Gazebo world frame; z = 0 is the table top. The Sway program's proposed bins (cup 0.45,-0.40; box 0.45,-0.15; bottle 0.45,0.15; toy 0.45,0.40; review 0.20,0.55) put the middle bins where the objects lie in front of the robot, so the bins moved beside the object area. Final values, from `config/layout.yaml`:

| bin | x | y | z (release height of the grasp centre) |
| --- | --- | --- | --- |
| cup | 0.42 | -0.45 | 0.15 |
| box | 0.16 | -0.50 | 0.15 |
| bottle | 0.42 | 0.45 | 0.15 |
| toy | 0.16 | 0.50 | 0.15 |
| review | -0.10 | 0.52 | 0.15 |

Bins are 0.20 × 0.20 m inside with 0.10 m walls. Objects spawn upright with random yaw and a size factor of 0.9 to 1.1, centres in x 0.36 to 0.64, y -0.20 to 0.20, at least 0.12 m apart, 3 to 8 per episode; the seed alone determines them. The four categories are built from primitive shapes with distinct colours: cup (red cylinder with a handle), box (blue cuboid), bottle (green cylinder with a neck), toy (yellow block with a round knob). Their grasp heights respect the hand: the finger pads cover the grasp centre ±9 mm and the underside of the hand housing is 37.4 mm above it, so no object is taller than its grasp height plus that clearance.

### Camera

An RGB-D camera 1.10 m above (0.30, 0), looking straight down, 640 × 480, 1.2 rad horizontal field of view, 10 Hz, rendered with ogre2 through EGL on Mesa llvmpipe (software). ROS topics: `/camera/image_raw` (rgb8), `/camera/depth/image_raw` (32FC1, metres), `/camera/camera_info`, `/camera/points` (lazy); frame `camera_optical_frame`, with static transforms `world -> camera_link -> camera_optical_frame`. The image's up direction is +x and its left direction is +y. `camera_check` counts frames and saves PNGs.

### Motion server API

| name | type | meaning |
| --- | --- | --- |
| `/motion/grasp` | `sway_interfaces/action/Grasp` | open, move above, descend straight, close, lift; success if the fingers still hold something |
| `/motion/place` | `sway_interfaces/action/Place` | move above the target, descend, open, retreat up |
| `/motion/nudge` | `sway_interfaces/action/Nudge` | push an object along the table with the closed fingers |
| `/motion/look_closer` | `sway_interfaces/action/LookCloser` | hand pointing down, above a point of interest |
| `/motion/hold` | `sway_interfaces/srv/Hold` | cancel the running action and stop the arm where it is; always allowed |
| `/motion/gripper_holding` | `std_msgs/Bool`, 10 Hz | finger gap above 1 cm, for Sway's `gripper_holding()` guard |
| `/motion/events` | `std_msgs/String` | hold, watchdog armed/tripped/resumed |
| `/sway/heartbeat` | `std_msgs/Empty` (subscribed) | the watchdog's input |

The server uses MoveIt only through ROS: `/compute_ik` (seeded with an elbow-up configuration computed in `geometry.py`, which keeps the redundant joint natural), `/move_action` for free-space motion to that joint goal, `/compute_cartesian_path` plus `/execute_trajectory` for straight approach, lift and push motions, `/apply_planning_scene` for the table and bins. One action runs at a time. Watchdog: after the first heartbeat, no heartbeat for `watchdog_timeout` (0.3 s, wall clock) holds the arm and rejects goals until heartbeats resume; setting the parameter again disarms it.

### Grasp assist (optional, simulation only)

Physics grasps are the default. With `grasp_assist:=true` on the launch and `--grasp-assist` on the runner, every object carries a gz-sim DetachableJoint system; after closing the fingers the motion server welds the object to the hand, and it releases it when the gripper opens in Place. It welds only if Gazebo's ground truth puts the object's centre within 3 cm (horizontally) of the grasp centre, so it cannot carry an object the fingers missed. The DetachableJoint attaches as soon as it finds the robot, so the runner detaches every object right after spawning.

## Measured results

Measured in the `sway-robotics:jazzy` container on the development Mac (Linux ARM64 VM, 10 CPUs, 8 GB, no GPU; the camera renders in software). Every episode: 3 to 8 objects, 3-minute timeout in simulated time, physics-based grasps unless noted, target real-time factor (RTF) 1.0 unless noted. Records are in `artifacts/baseline/<run>/` (git-ignored).

| run (`artifacts/baseline/...`) | seeds | objects placed | placement rate (95% Wilson) | perfect episodes | grasps (failed) | mean episode, sim / wall | RTF |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `physics_camera_50`: one release point per bin | 1000-1049 | 262 / 265 | 98.9% (96.7-99.6%) | 47 / 50 | 274 (8) | 60.3 s / 63.8 s | 0.946 |
| `physics_slots_camera_50`: release slots (the default) | 1000-1049 | 265 / 265 | 100% (98.6-100%) | 50 / 50 | 267 (2) | 59.3 s / 62.2 s | 0.953 |
| `assist_slots_camera_50`: grasp assist on | 1000-1049 | 265 / 265 | 100% (98.6-100%) | 50 / 50 | 265 (0) | 59.1 s / 62.1 s | 0.953 |
| `physics_clutter008_camera_30`: 0.08 m spacing | 2000-2029 | 171 / 171 | 100% (97.8-100%) | 30 / 30 | 174 (3) | 64.2 s / 66.9 s | 0.959 |
| `physics_nocamera_10`: no camera | 1000-1009 | 53 / 53 | 100% (93.2-100%) | 10 / 10 | 53 (0) | 59.6 s / 59.6 s | 1.000 |
| `physics_fast_nocamera_10`: no camera, `--rtf 0` | 1000-1009 | 53 / 53 | 100% (93.2-100%) | 10 / 10 | 53 (0) | 66.5 s / 19.7 s | 3.37 |
| `physics_camera320x240_5`: 320 x 240 camera | 1000-1004 | 28 / 28 | 100% (87.9-100%) | 5 / 5 | 28 (0) | 62.7 s / 63.6 s | 0.985 |

The baseline number for Sway is the second row: **265 of 265 objects (100%, 95% Wilson interval 98.6-100%) over 50 episodes with physics grasps**. The episode bootstrap interval is 100-100% for every row that has no misses; with no failures it says nothing beyond the Wilson interval. No episode timed out. A pick-and-place cycle takes about 11 s of simulated time (Grasp 5.8 s, Place 4.4 s, the rest is replanning and settling).

Failure categories:

- One release point per bin (the target program's `place(bins[c])` as written): all 3 misses were cups. The third cup released at the centre of the cup bin landed on the other two and toppled out. Two ended lying against the outside of the bin wall, where MoveIt correctly refuses the straight descent (the hand would hit the wall), so neither Grasp nor Nudge could reach them (6 failed grasp descents, 4 failed nudges); the third was on the floor one second after its release. The runner's `release_point` slots (five points up to 4 cm from the bin centre) removed this failure mode on the same seeds. Earlier, with 17 cm bins and 7 cm walls, a third cup toppled out in 2 of 10 development episodes (`early_small_bins_10`; the baseline picked both up again from the table), so the bins are now 20 cm inside with 10 cm walls.
- Grasp failures that were recovered by a retry: a straight descent MoveIt found infeasible, the gripper closing on nothing, and (with 0.08 m spacing) objects slipping out of the fingers during the lift (3 of 174 grasps).
- The grasp assist removed the recovered grasp failures (0 of 265 failed) but did not change the placement rate. It welded 265 objects and released 265; the ground-truth check never had to refuse a weld.
- Faster than real time costs simulated time: at RTF 3.4 an episode takes 12% more simulated time (66.5 s instead of 59.6 s on the same seeds) because MoveIt planning and the ROS round trips take the same wall-clock time. This is the plan's point about judge latency, already visible without a judge.

Camera: ogre2 with `--headless-rendering` works on llvmpipe; no fallback to ogre was needed. Measured with `camera_check` over 20 s during episodes: at 640 x 480, colour 7.3 Hz (8.2 Hz of simulated time), depth 6.2 Hz (7.1 Hz), camera_info 8.9 Hz (10.0 Hz); idle, colour 8.7 Hz (9.2 Hz). Rendering slows the simulation: RTF is 1.00 without the camera, about 0.95 at 640 x 480, and 0.985 at 320 x 240, where colour and depth arrive at 9.4 Hz (9.8 Hz of simulated time).

Watchdog and Hold (`watchdog_check --trials 10`, all checks passed): a separate process publishes `/sway/heartbeat` at 10 Hz and is killed with SIGKILL while the arm moves at about 0.2 rad/s. The server trips 300-314 ms after the last heartbeat it received. Seen from a client, kill to hold event takes 237-362 ms (median 304 ms, 6 of 10 above 300 ms: the kill comes up to 100 ms after the last heartbeat, and a heartbeat can reach the Python server up to about 50 ms late). The arm stops (all joints below 0.01 rad/s) 129-173 ms after the hold. The interrupted action ends with `held (watchdog: ...)`, goals are rejected while held and accepted after heartbeats resume. A `/motion/hold` call stopped the arm 29 ms after the call.

Nudge and LookCloser were exercised with `sim_tool` (the baseline almost never needs them): Nudge moved a box 3.7 cm for a requested 6 cm (the fingers start 2 cm clear of the object) and a toy 3.0 cm for 5 cm; LookCloser reached its pose in 1.6 s of simulated time.

## Known limitations

- The baseline sees ground truth: categories, poses and sizes come from Gazebo. It says nothing about perception (M7); the camera is only verified to deliver frames.
- Objects always spawn upright with primitive shapes and fixed colours; there is no lighting or texture randomization yet. Toppled objects are handled by the grasp planner but only occur by accident.
- Grasp parameters (width, height, which side to grip) come from the known category and size. A Sway `Object` from M7 will have to carry a bounding box and orientation for the same `Grasp` call.
- Nudge pushes with the fingertips 2 cm above the table; the hand housing is 20 cm wide across the push and brushed a neighbouring cup by 1.8 cm in one manual test. It cannot pull an object away from a wall.
- The arm's 'ready' pose and its motions occlude much of the overhead camera's view; there is no camera-clear pose in the motion API.
- Objects the robot is not holding are not in MoveIt's planning scene (only the table and bins are). Collision checking against neighbours relies on spacing and the pick order.
- Per-episode rosbags (plan M8) are not recorded. At 640 x 480, RGB plus float depth at 8 Hz is about 17 MB/s.
- Stopping a launch takes about 15 s (gz sim needs SIGKILL); `sim_stop.sh` handles it.
- The grasp assist exists only in simulation and needs objects spawned with the DetachableJoint system.
- `package.xml` licenses are placeholders (`TODO: License declaration`); the repository declares no license.
