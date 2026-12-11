"""Sway motion server: the Grasp, Place, Nudge and LookCloser actions and the Hold service.

The node wraps MoveIt 2 through its ROS interfaces only (move_group's
/move_action, /compute_ik, /compute_cartesian_path, /execute_trajectory and
/apply_planning_scene) plus the ros2_control gripper action. It is the only
component Sway's motion module talks to.

Interfaces (types in sway_interfaces):
    /motion/grasp        action Grasp
    /motion/place        action Place
    /motion/nudge        action Nudge
    /motion/look_closer  action LookCloser
    /motion/hold         service Hold
    /motion/events       std_msgs/String, one line per hold and watchdog arm/trip/resume
    /motion/gripper_holding  std_msgs/Bool at 10 Hz: finger gap above min_holding_gap

Only one action runs at a time; goals that arrive while another runs, or while
the watchdog holds the arm, are rejected.

Watchdog: once a message has arrived on `heartbeat_topic` (std_msgs/Empty),
the server holds the arm whenever no heartbeat has arrived for
`watchdog_timeout` seconds of wall-clock time, and rejects goals until
heartbeats resume. Wall-clock time is used on purpose: the watchdog guards
against a crashed or hung client, whatever the simulation speed. Setting the
`watchdog_timeout` parameter at runtime (0 disables) disarms the watchdog and
clears a trip; it arms again with the next heartbeat.
"""

from __future__ import annotations

import math
import threading
import time

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory, GripperCommand
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (CollisionObject, Constraints, JointConstraint, MotionPlanRequest,
                             MoveItErrorCodes, PlanningOptions, PlanningScene, RobotState,
                             WorkspaceParameters)
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath, GetPositionIK
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.executors import MultiThreadedExecutor
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Bool, Empty, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from sway_interfaces.action import Grasp, LookCloser, Nudge, Place
from sway_interfaces.srv import Hold

from . import geometry
from .layout import load_layout
from .objects import category_of
from .scoring import object_center
from .world_sdf import WORLD_NAME

ARM_JOINTS = [f'panda_joint{i}' for i in range(1, 8)]
FINGER_JOINTS = ['panda_finger_joint1', 'panda_finger_joint2']
# The SRDF's "ready" state, used as a fallback IK seed.
READY = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
# Grasp assist welds an object only if its centre is this close to the grasp centre.
ASSIST_RADIUS = 0.03   # m, horizontally
ASSIST_HEIGHT = 0.06   # m, vertically


class MotionError(Exception):
    """A motion step failed; the action ends with success = false."""


class Aborted(Exception):
    """The action was cancelled or the arm was put on hold."""


def _duration(seconds: float) -> Duration:
    return Duration(sec=int(seconds), nanosec=int((seconds % 1.0) * 1e9))


def _pose(position, quat) -> Pose:
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in position)
    (pose.orientation.x, pose.orientation.y,
     pose.orientation.z, pose.orientation.w) = (float(v) for v in quat)
    return pose


class MotionServer(Node):
    def __init__(self):
        super().__init__('motion_server')
        declare = self.declare_parameter
        self.base_frame = declare('base_frame', 'panda_link0').value
        self.group = declare('planning_group', 'panda_arm').value
        self.ik_link = declare('ik_link', 'panda_link8').value
        self.velocity_scaling = declare('velocity_scaling', 0.5).value
        self.acceleration_scaling = declare('acceleration_scaling', 0.5).value
        self.cartesian_scaling = declare('cartesian_scaling', 0.25).value
        self.planning_time = declare('planning_time', 5.0).value
        self.approach_height = declare('approach_height', 0.10).value
        self.lift_height = declare('lift_height', 0.15).value
        self.grasp_clearance = declare('grasp_clearance', 0.016).value
        self.gripper_effort = declare('gripper_effort', 20.0).value
        self.min_holding_gap = declare('min_holding_gap', 0.01).value
        self.push_height = declare('push_height', 0.02).value
        self.table_z = declare('table_z', 0.0).value
        self.grasp_assist = declare('grasp_assist', False).value
        self.assist_prefix = declare('assist_topic_prefix', '/sway_sim/assist').value
        self.heartbeat_topic = declare('heartbeat_topic', '/sway/heartbeat').value
        self.watchdog_timeout = declare('watchdog_timeout', 0.3).value
        self.step_timeout = declare('step_timeout', 60.0).value
        layout_file = declare('layout_file', '').value
        self.layout = load_layout(layout_file or None)

        self.cb = ReentrantCallbackGroup()
        cb = self.cb
        self.move_group = ActionClient(self, MoveGroup, '/move_action', callback_group=cb)
        self.execute = ActionClient(self, ExecuteTrajectory, '/execute_trajectory',
                                    callback_group=cb)
        self.gripper = ActionClient(self, GripperCommand, '/panda_hand_controller/gripper_cmd',
                                    callback_group=cb)
        self.arm = ActionClient(self, FollowJointTrajectory,
                                '/panda_arm_controller/follow_joint_trajectory', callback_group=cb)
        self.ik = self.create_client(GetPositionIK, '/compute_ik', callback_group=cb)
        self.cartesian = self.create_client(GetCartesianPath, '/compute_cartesian_path',
                                            callback_group=cb)
        self.scene = self.create_client(ApplyPlanningScene, '/apply_planning_scene',
                                        callback_group=cb)

        self._state_lock = threading.Lock()
        self._joints: dict[str, float] = {}
        self._joint_msg: JointState | None = None
        self.create_subscription(JointState, '/joint_states', self._on_joint_state, 20,
                                 callback_group=cb)
        self.events = self.create_publisher(String, '/motion/events', 10)
        self.holding_pub = self.create_publisher(Bool, '/motion/gripper_holding', 10)

        self._busy = False
        self._busy_lock = threading.Lock()
        self._abort = threading.Event()
        self._abort_reason = ''
        self._inner = None            # goal handle of the MoveIt/controller goal in flight
        self._yaw = 0.0               # yaw of the last top-down pose we moved to
        self._held_object = ''        # object id of the last successful grasp
        self._scene_ready = False

        self._last_heartbeat: float | None = None
        self._watchdog_tripped = False
        self.create_subscription(Empty, self.heartbeat_topic, self._on_heartbeat, 10,
                                 callback_group=cb)
        steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(0.01, self._watchdog_tick, callback_group=cb, clock=steady)
        self.add_on_set_parameters_callback(self._on_parameters)
        self.create_timer(0.1, self._publish_holding, callback_group=cb, clock=steady)

        self._assist_node = None
        self._assist_pubs = {}
        self._gz_poses = {}
        if self.grasp_assist:
            # Sim only: publish attach/detach to the objects' DetachableJoint
            # systems, and read ground-truth poses to check that the object is
            # really between the fingers before welding it.
            from gz.msgs10.pose_v_pb2 import Pose_V
            from gz.transport13 import Node as GzNode

            self._assist_node = GzNode()
            self._assist_node.subscribe(Pose_V, f'/world/{WORLD_NAME}/pose/info',
                                        self._on_gz_poses)

        for name, action_type, body in (
                ('grasp', Grasp, self._grasp), ('place', Place, self._place),
                ('nudge', Nudge, self._nudge), ('look_closer', LookCloser, self._look_closer)):
            ActionServer(
                self, action_type, f'/motion/{name}',
                execute_callback=self._executor(action_type, body),
                goal_callback=self._on_goal, cancel_callback=lambda _: CancelResponse.ACCEPT,
                callback_group=cb)
        self.create_service(Hold, '/motion/hold', self._on_hold, callback_group=cb)
        self.get_logger().info(
            f'motion server up (grasp_assist={self.grasp_assist}, '
            f'watchdog {self.watchdog_timeout:.3f} s on {self.heartbeat_topic})')

    # ------------------------------------------------------------------ state
    def _on_joint_state(self, msg: JointState):
        with self._state_lock:
            for name, position in zip(msg.name, msg.position):
                self._joints[name] = position
            self._joint_msg = msg

    def arm_positions(self) -> list[float]:
        with self._state_lock:
            return [self._joints[name] for name in ARM_JOINTS]

    def finger_gap(self) -> float:
        with self._state_lock:
            return sum(self._joints.get(name, 0.0) for name in FINGER_JOINTS)

    def _publish_holding(self):
        if self._joints:
            self.holding_pub.publish(Bool(data=self.finger_gap() > self.min_holding_gap))

    def _event(self, text: str):
        self.get_logger().warn(text)
        self.events.publish(String(data=text))

    # --------------------------------------------------------------- watchdog
    def _on_heartbeat(self, _msg):
        first = self._last_heartbeat is None
        self._last_heartbeat = time.monotonic()
        if first and self.watchdog_timeout > 0:
            self._event(f'watchdog: armed by first heartbeat ({self.watchdog_timeout:.3f} s)')
        if self._watchdog_tripped:
            self._watchdog_tripped = False
            self._event('watchdog: heartbeat resumed, accepting goals')

    def _on_parameters(self, parameters):
        for parameter in parameters:
            if parameter.name == 'watchdog_timeout':
                self.watchdog_timeout = float(parameter.value)
                self._last_heartbeat = None  # arms again with the next heartbeat
                if self._watchdog_tripped:
                    self._watchdog_tripped = False
                    self._event('watchdog: disarmed by parameter change, accepting goals')
        return SetParametersResult(successful=True)

    def _watchdog_tick(self):
        if self._last_heartbeat is None or self.watchdog_timeout <= 0 or self._watchdog_tripped:
            return
        age = time.monotonic() - self._last_heartbeat
        if age > self.watchdog_timeout:
            self._watchdog_tripped = True
            self._hold(f'watchdog: no heartbeat for {age * 1000:.0f} ms')

    # ------------------------------------------------------------------- hold
    def _hold(self, reason: str):
        """Abort the running action and command the arm to stay where it is."""
        self._abort_reason = reason
        self._abort.set()
        inner = self._inner
        if inner is not None:
            inner.cancel_goal_async()
        if self._joints and self.arm.server_is_ready():
            point = JointTrajectoryPoint(positions=self.arm_positions(),
                                         velocities=[0.0] * len(ARM_JOINTS),
                                         time_from_start=_duration(0.05))
            goal = FollowJointTrajectory.Goal(
                trajectory=JointTrajectory(joint_names=ARM_JOINTS, points=[point]))
            self.arm.send_goal_async(goal)
        self._event(f'hold: {reason}')

    def _on_hold(self, request, response):
        self._hold(request.reason or 'hold requested')
        # Give the running action a moment to unwind before accepting new goals.
        deadline = time.monotonic() + 2.0
        while self._busy and time.monotonic() < deadline:
            time.sleep(0.01)
        if not self._watchdog_tripped:
            self._abort.clear()
        response.success = True
        response.message = self._abort_reason
        return response

    # ------------------------------------------------------------ goal plumbing
    def _on_goal(self, _goal):
        if self._watchdog_tripped:
            self.get_logger().warn('goal rejected: watchdog is holding the arm')
            return GoalResponse.REJECT
        with self._busy_lock:
            if self._busy:
                self.get_logger().warn('goal rejected: another motion is running')
                return GoalResponse.REJECT
            self._busy = True
        return GoalResponse.ACCEPT

    def _executor(self, action_type, body):
        def execute(goal_handle):
            result = action_type.Result()
            self._abort.clear()
            started = time.monotonic()
            try:
                self._ensure_ready()
                body(goal_handle, result)
                result.success = True
                goal_handle.succeed()
            except Aborted as exc:
                result.success = False
                result.message = str(exc)
                if goal_handle.is_cancel_requested:
                    goal_handle.canceled()
                else:
                    goal_handle.abort()
            except MotionError as exc:
                result.success = False
                result.message = str(exc)
                goal_handle.abort()
            except Exception as exc:  # noqa: BLE001 - report, never crash the server
                self.get_logger().error(f'{action_type.__name__} crashed: {exc!r}')
                result.success = False
                result.message = f'internal error: {exc!r}'
                goal_handle.abort()
            finally:
                self._inner = None
                with self._busy_lock:
                    self._busy = False
            self.get_logger().info(
                f'{action_type.__name__}: success={result.success} '
                f'{result.message!r} ({time.monotonic() - started:.1f} s wall)')
            return result
        return execute

    def _check(self, goal_handle):
        if goal_handle.is_cancel_requested:
            raise Aborted('cancelled')
        if self._abort.is_set():
            raise Aborted(f'held ({self._abort_reason})')

    def _feedback(self, goal_handle, action_type, stage: str):
        self._check(goal_handle)
        goal_handle.publish_feedback(action_type.Feedback(stage=stage))

    def _wait(self, future, timeout: float, goal_handle=None):
        event = threading.Event()
        future.add_done_callback(lambda _: event.set())
        deadline = time.monotonic() + timeout
        while not event.wait(0.01):
            if goal_handle is not None:
                self._check(goal_handle)
            if time.monotonic() > deadline:
                raise MotionError('timed out waiting for MoveIt or the controllers')
        return future.result()

    def _run_action(self, client, goal, goal_handle, what: str):
        """Send a goal to MoveIt or a controller and wait, cancelling it on abort."""
        handle = self._wait(client.send_goal_async(goal), 10.0, goal_handle)
        if not handle.accepted:
            raise MotionError(f'{what}: goal rejected')
        self._inner = handle
        try:
            result = self._wait(handle.get_result_async(), self.step_timeout, goal_handle).result
            # A hold preempts MoveIt; report the hold, not the preemption.
            self._check(goal_handle)
            return result
        except Aborted:
            handle.cancel_goal_async()
            raise
        finally:
            self._inner = None

    def _ensure_ready(self):
        for client, name in ((self.move_group, '/move_action'),
                             (self.execute, '/execute_trajectory'),
                             (self.gripper, 'gripper_cmd')):
            if not client.wait_for_server(timeout_sec=30.0):
                raise MotionError(f'{name} is not available')
        for client, name in ((self.ik, '/compute_ik'), (self.cartesian, '/compute_cartesian_path')):
            if not client.wait_for_service(timeout_sec=30.0):
                raise MotionError(f'{name} is not available')
        if not self._joints:
            raise MotionError('no joint states received')
        if not self._scene_ready:
            self._setup_scene()

    # ---------------------------------------------------------- planning scene
    def _setup_scene(self):
        """Add the table and bins from the layout as collision objects."""
        if not self.scene.wait_for_service(timeout_sec=30.0):
            raise MotionError('/apply_planning_scene is not available')
        layout = self.layout
        objects = []
        table = CollisionObject(id='table', operation=CollisionObject.ADD)
        table.header.frame_id = self.base_frame
        sx, sy = layout.table_size
        cx, cy = layout.table_center
        # 5 mm lower than the real table top so the robot base is not in contact.
        table.primitives.append(SolidPrimitive(
            type=SolidPrimitive.BOX, dimensions=[sx, sy, layout.table_thickness]))
        table.primitive_poses.append(_pose(
            (cx, cy, self.table_z - 0.005 - layout.table_thickness / 2), (0, 0, 0, 1)))
        objects.append(table)
        ix, iy = layout.bin_inner
        t, h = layout.bin_wall_thickness, layout.bin_wall_height
        for name, b in layout.bins.items():
            obj = CollisionObject(id=f'bin_{name}', operation=CollisionObject.ADD)
            obj.header.frame_id = self.base_frame
            walls = (((t, iy + 2 * t, h), (ix / 2 + t / 2, 0.0)),
                     ((t, iy + 2 * t, h), (-ix / 2 - t / 2, 0.0)),
                     ((ix, t, h), (0.0, iy / 2 + t / 2)),
                     ((ix, t, h), (0.0, -iy / 2 - t / 2)))
            for size, (dx, dy) in walls:
                obj.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX,
                                                     dimensions=list(size)))
                obj.primitive_poses.append(_pose((b.x + dx, b.y + dy, self.table_z + h / 2),
                                                 (0, 0, 0, 1)))
            objects.append(obj)
        scene = PlanningScene(is_diff=True)
        scene.world.collision_objects = objects
        response = self._wait(self.scene.call_async(ApplyPlanningScene.Request(scene=scene)), 10.0)
        if not response.success:
            raise MotionError('could not add the table and bins to the planning scene')
        self._scene_ready = True
        self.get_logger().info('planning scene: table and bins added')

    # ---------------------------------------------------------------- MoveIt
    def _robot_state(self, positions=None) -> RobotState:
        state = RobotState()
        if positions is None:
            state.is_diff = True
            return state
        state.joint_state.name = list(ARM_JOINTS)
        state.joint_state.position = [float(p) for p in positions]
        return state

    def _solve_ik(self, position, yaw: float, seed) -> list[float] | None:
        flange_position, quat = geometry.flange_pose_for_tcp(position, yaw)
        request = GetPositionIK.Request()
        ik = request.ik_request
        ik.group_name = self.group
        ik.ik_link_name = self.ik_link
        ik.avoid_collisions = True
        ik.timeout = _duration(0.1)
        ik.robot_state = self._robot_state(seed)
        ik.pose_stamped = PoseStamped()
        ik.pose_stamped.header.frame_id = self.base_frame
        ik.pose_stamped.pose = _pose(flange_position, quat)
        response = self._wait(self.ik.call_async(request), 10.0)
        if response.error_code.val != MoveItErrorCodes.SUCCESS:
            return None
        state = response.solution.joint_state
        joints = dict(zip(state.name, state.position))
        return [joints[name] for name in ARM_JOINTS]

    def _best_ik(self, position, yaws) -> tuple[list[float], float]:
        """Collision-free IK for each candidate yaw; the cheapest solution wins.

        KDL is seeded first with an elbow-up configuration that has joint3 =
        joint5 = 0 (geometry.top_down_seed), which keeps the redundant seventh
        degree of freedom in a natural posture; the current joints and the
        'ready' state are fallback seeds. Cost: squared joint distance from the
        current state, plus a penalty for a wrist joint near its limits.
        """
        current = self.arm_positions()
        best = None
        for yaw in yaws:
            seeds = [s for s in (geometry.top_down_seed(position, yaw),) if s is not None]
            for seed in seeds + [current, READY]:
                solution = self._solve_ik(position, yaw, seed)
                if solution is None:
                    continue
                cost = sum((a - b) ** 2 for a, b in zip(solution, current))
                cost += 4.0 * max(0.0, abs(solution[6]) - 2.5) ** 2
                if best is None or cost < best[0]:
                    best = (cost, solution, yaw)
                break
        if best is None:
            raise MotionError(
                'no collision-free IK solution for grasp centre at '
                f'({position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f})')
        return best[1], best[2]

    def _move_joints(self, joints, goal_handle):
        request = MotionPlanRequest()
        request.workspace_parameters = WorkspaceParameters()
        request.workspace_parameters.header.frame_id = self.base_frame
        (request.workspace_parameters.min_corner.x, request.workspace_parameters.min_corner.y,
         request.workspace_parameters.min_corner.z) = (-1.5, -1.5, -0.5)
        (request.workspace_parameters.max_corner.x, request.workspace_parameters.max_corner.y,
         request.workspace_parameters.max_corner.z) = (1.5, 1.5, 1.5)
        request.start_state = self._robot_state()
        request.group_name = self.group
        request.pipeline_id = 'ompl'
        request.planner_id = 'RRTConnectkConfigDefault'
        request.num_planning_attempts = 1
        request.allowed_planning_time = float(self.planning_time)
        request.max_velocity_scaling_factor = float(self.velocity_scaling)
        request.max_acceleration_scaling_factor = float(self.acceleration_scaling)
        constraints = Constraints()
        for name, value in zip(ARM_JOINTS, joints):
            constraints.joint_constraints.append(JointConstraint(
                joint_name=name, position=float(value), tolerance_above=0.002,
                tolerance_below=0.002, weight=1.0))
        request.goal_constraints = [constraints]
        goal = MoveGroup.Goal(request=request, planning_options=PlanningOptions(
            plan_only=False, replan=True, replan_attempts=2))
        result = self._run_action(self.move_group, goal, goal_handle, 'move_group')
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise MotionError(f'move_group failed with MoveIt error code {result.error_code.val}')

    def _move_tcp(self, position, yaws, goal_handle):
        """Plan a collision-free motion that brings the grasp centre to `position`."""
        joints, yaw = self._best_ik(position, yaws)
        self._move_joints(joints, goal_handle)
        self._yaw = yaw

    def _cartesian(self, position, goal_handle, what: str, avoid_collisions: bool = True,
                   min_fraction: float = 0.98):
        """Straight-line motion of the grasp centre, keeping the current top-down yaw.

        Executes the feasible part of the line if it covers at least
        `min_fraction` of it (partial lifts and retreats are still useful).
        """
        flange_position, quat = geometry.flange_pose_for_tcp(position, self._yaw)
        request = GetCartesianPath.Request()
        request.header.frame_id = self.base_frame
        request.start_state = self._robot_state()
        request.group_name = self.group
        request.link_name = self.ik_link
        request.waypoints = [_pose(flange_position, quat)]
        request.max_step = 0.005
        request.jump_threshold = 0.0
        request.avoid_collisions = avoid_collisions
        request.max_velocity_scaling_factor = float(self.cartesian_scaling)
        request.max_acceleration_scaling_factor = float(self.cartesian_scaling)
        response = self._wait(self.cartesian.call_async(request), 20.0, goal_handle)
        if response.error_code.val != MoveItErrorCodes.SUCCESS or response.fraction < min_fraction:
            raise MotionError(
                f'{what}: straight-line path only {response.fraction * 100:.0f}% feasible '
                f'(MoveIt error code {response.error_code.val})')
        goal = ExecuteTrajectory.Goal(trajectory=response.solution)
        result = self._run_action(self.execute, goal, goal_handle, what)
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise MotionError(f'{what}: execution failed with MoveIt error code '
                              f'{result.error_code.val}')

    def _gripper(self, gap: float, goal_handle):
        """Command the finger gap (m); returns the gap afterwards."""
        goal = GripperCommand.Goal()
        goal.command.position = max(0.0, min(geometry.MAX_OPENING, gap)) / 2.0
        goal.command.max_effort = float(self.gripper_effort)
        self._run_action(self.gripper, goal, goal_handle, 'gripper')
        time.sleep(0.05)  # let /joint_states catch up
        return self.finger_gap()

    def _on_gz_poses(self, msg):
        poses = {p.name: ((p.position.x, p.position.y, p.position.z),
                          (p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w))
                 for p in msg.pose}
        self._gz_poses = {**self._gz_poses, **poses}

    def _between_fingers(self, object_id: str) -> bool:
        category = category_of(object_id)
        pose = self._gz_poses.get(object_id)
        if category is None or pose is None:
            return False
        center = object_center(category, 1.0, pose[0], pose[1])
        tcp, _, _ = geometry.tcp_fk(self.arm_positions())
        return (math.hypot(center[0] - tcp[0], center[1] - tcp[1]) <= ASSIST_RADIUS
                and abs(center[2] - tcp[2]) <= ASSIST_HEIGHT)

    def _assist(self, verb: str, object_id: str):
        if not self.grasp_assist or not object_id:
            return
        if verb == 'attach' and not self._between_fingers(object_id):
            self.get_logger().warn(f'grasp assist: {object_id} is not between the fingers; '
                                   'not attaching')
            return
        from gz.msgs10.empty_pb2 import Empty as GzEmpty
        topic = f'{self.assist_prefix}/{object_id}/{verb}'
        publisher = self._assist_pubs.get(topic)
        if publisher is None:
            publisher = self._assist_node.advertise(topic, GzEmpty)
            self._assist_pubs[topic] = publisher
            time.sleep(0.2)  # let the subscription connect
        publisher.publish(GzEmpty())
        self.get_logger().info(f'grasp assist: {verb} {object_id}')

    # ---------------------------------------------------------------- actions
    @staticmethod
    def _target(goal_pose: PoseStamped):
        p = goal_pose.pose.position
        o = goal_pose.pose.orientation
        quat = (o.x, o.y, o.z, o.w)
        if all(v == 0.0 for v in quat):
            quat = (0.0, 0.0, 0.0, 1.0)
        return (p.x, p.y, p.z), geometry.yaw_from_quat(quat)

    def _check_frame(self, goal_pose: PoseStamped):
        frame = goal_pose.header.frame_id
        if frame not in ('', self.base_frame, 'world'):
            raise MotionError(f'unsupported frame {frame!r}; use {self.base_frame}')

    def _grasp(self, goal_handle, result):
        goal = goal_handle.request
        self._check_frame(goal.target)
        (x, y, z), yaw = self._target(goal.target)
        stage = lambda s: self._feedback(goal_handle, Grasp, s)  # noqa: E731
        stage('open')
        self._gripper(geometry.opening_for_width(goal.width, self.grasp_clearance), goal_handle)
        stage('approach')
        self._move_tcp((x, y, z + self.approach_height), geometry.gripper_yaw_candidates(yaw),
                       goal_handle)
        stage('descend')
        self._cartesian((x, y, z), goal_handle, 'descend')
        stage('close')
        gap = self._gripper(0.0, goal_handle)
        holding = gap > self.min_holding_gap
        if holding:
            self._assist('attach', goal.object_id)
        stage('lift')
        self._cartesian((x, y, z + self.lift_height), goal_handle, 'lift', avoid_collisions=False,
                        min_fraction=0.3)
        gap = self.finger_gap()
        result.finger_gap = gap
        if gap <= self.min_holding_gap:
            self._assist('detach', goal.object_id)
            raise MotionError('gripper is empty after the lift' if holding
                              else 'gripper closed on nothing')
        self._held_object = goal.object_id

    def _place(self, goal_handle, result):
        goal = goal_handle.request
        self._check_frame(goal.target)
        (x, y, z), yaw = self._target(goal.target)
        stage = lambda s: self._feedback(goal_handle, Place, s)  # noqa: E731
        stage('approach')
        self._move_tcp((x, y, z + self.approach_height), geometry.gripper_yaw_candidates(yaw),
                       goal_handle)
        stage('descend')
        self._cartesian((x, y, z), goal_handle, 'descend', avoid_collisions=False)
        stage('release')
        self._gripper(geometry.MAX_OPENING, goal_handle)
        self._assist('detach', self._held_object)
        self._held_object = ''
        stage('retreat')
        self._cartesian((x, y, z + self.approach_height), goal_handle, 'retreat',
                        avoid_collisions=False, min_fraction=0.3)

    def _nudge(self, goal_handle, result):
        goal = goal_handle.request
        self._check_frame(goal.target)
        (x, y, _), _ = self._target(goal.target)
        dx, dy = goal.direction.x, goal.direction.y
        norm = math.hypot(dx, dy)
        if norm < 1e-6:
            cx, cy = self.layout.area_center
            dx, dy = cx - x, cy - y
            norm = math.hypot(dx, dy)
            if norm < 1e-3:
                dx, dy, norm = 1.0, 0.0, 1.0
        dx, dy = dx / norm, dy / norm
        distance = goal.distance if goal.distance > 0 else 0.05
        radius = goal.radius if goal.radius > 0 else 0.04
        # Fingers side by side across the push direction make a wider pusher.
        yaw = math.atan2(dy, dx)
        back = radius + 0.02
        z = self.table_z + self.push_height
        start = (x - dx * back, y - dy * back, z)
        end = (start[0] + dx * distance, start[1] + dy * distance, z)
        stage = lambda s: self._feedback(goal_handle, Nudge, s)  # noqa: E731
        stage('approach')
        self._gripper(0.0, goal_handle)
        self._move_tcp((start[0], start[1], z + self.approach_height),
                       geometry.gripper_yaw_candidates(yaw), goal_handle)
        stage('descend')
        self._cartesian(start, goal_handle, 'descend')
        stage('push')
        self._cartesian(end, goal_handle, 'push', avoid_collisions=False)
        stage('retreat')
        self._cartesian((end[0], end[1], z + self.approach_height), goal_handle, 'retreat',
                        avoid_collisions=False, min_fraction=0.3)

    def _look_closer(self, goal_handle, result):
        goal = goal_handle.request
        self._check_frame(goal.target)
        (x, y, z), _ = self._target(goal.target)
        height = goal.height if goal.height > 0 else 0.20
        self._feedback(goal_handle, LookCloser, 'approach')
        self._move_tcp((x, y, z + height), geometry.gripper_yaw_candidates(self._yaw), goal_handle)


def main(args=None):
    rclpy.init(args=args)
    node = MotionServer()
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node._assist_node is not None:
            node._assist_node.unsubscribe(f'/world/{WORLD_NAME}/pose/info')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
