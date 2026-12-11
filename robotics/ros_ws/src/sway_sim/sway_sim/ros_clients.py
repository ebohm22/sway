"""Blocking ROS clients for scripts: the motion server's actions and a few arm utilities.

RosContext spins a node in a background thread so that the calling thread can
block on action results. All waits use wall-clock timeouts.
"""

from __future__ import annotations

import threading
import time

import rclpy
from control_msgs.action import GripperCommand
from geometry_msgs.msg import PoseStamped, Vector3
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (Constraints, JointConstraint, MotionPlanRequest, MoveItErrorCodes,
                             PlanningOptions)
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState

from sway_interfaces.action import Grasp, LookCloser, Nudge, Place
from sway_interfaces.srv import Hold

from . import geometry

ARM_JOINTS = [f'panda_joint{i}' for i in range(1, 8)]
READY = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]


class RosContext:
    def __init__(self, name: str, use_sim_time: bool = False):
        """use_sim_time is off by default: a Python node on simulated time
        processes Gazebo's 1 kHz /clock, which costs a CPU core. Scripts that need
        simulated time read it from Gazebo (SimWorld.sim_time)."""
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node(
            name, parameter_overrides=[Parameter('use_sim_time', value=use_sim_time)])
        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(self.node)
        self._thread = threading.Thread(target=self.executor.spin, daemon=True)
        self._thread.start()

    def wait(self, future, timeout: float):
        event = threading.Event()
        future.add_done_callback(lambda _: event.set())
        if not event.wait(timeout):
            raise TimeoutError('ROS call timed out')
        return future.result()

    def now(self) -> float:
        return self.node.get_clock().now().nanoseconds * 1e-9

    def shutdown(self):
        self.executor.shutdown(timeout_sec=1.0)
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def _pose_stamped(x: float, y: float, z: float, yaw: float = 0.0) -> PoseStamped:
    msg = PoseStamped()
    msg.header.frame_id = 'panda_link0'
    msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = float(x), float(y), float(z)
    qx, qy, qz, qw = geometry.quat_from_yaw(yaw)
    msg.pose.orientation.x, msg.pose.orientation.y = qx, qy
    msg.pose.orientation.z, msg.pose.orientation.w = qz, qw
    return msg


class MotionClient:
    """The motion server's API, as a Sway program would use it."""

    def __init__(self, ros: RosContext, timeout: float = 120.0, clock=None):
        """clock: callable returning simulated seconds (e.g. SimWorld.sim_time),
        used to report each action's duration in simulated time."""
        self.ros = ros
        self.timeout = timeout
        self.clock = clock or ros.now
        node = ros.node
        self._clients = {
            'grasp': ActionClient(node, Grasp, '/motion/grasp'),
            'place': ActionClient(node, Place, '/motion/place'),
            'nudge': ActionClient(node, Nudge, '/motion/nudge'),
            'look_closer': ActionClient(node, LookCloser, '/motion/look_closer'),
        }
        self._hold = node.create_client(Hold, '/motion/hold')
        self._active = None

    def wait_ready(self, timeout: float = 120.0) -> None:
        deadline = time.monotonic() + timeout
        for name, client in self._clients.items():
            if not client.wait_for_server(timeout_sec=max(0.1, deadline - time.monotonic())):
                raise TimeoutError(f'motion server action {name} not available')
        if not self._hold.wait_for_service(timeout_sec=max(0.1, deadline - time.monotonic())):
            raise TimeoutError('motion server hold service not available')

    def _call(self, name: str, goal) -> dict:
        wall0, sim0 = time.monotonic(), self.clock()
        client = self._clients[name]
        handle = self.ros.wait(client.send_goal_async(goal), 10.0)
        if not handle.accepted:
            return {'action': name, 'success': False, 'message': 'goal rejected', 'wall': 0.0,
                    'sim': 0.0}
        self._active = handle
        try:
            response = self.ros.wait(handle.get_result_async(), self.timeout)
        except TimeoutError:
            handle.cancel_goal_async()
            return {'action': name, 'success': False, 'message': 'client timeout',
                    'wall': round(time.monotonic() - wall0, 2),
                    'sim': round(self.clock() - sim0, 2)}
        finally:
            self._active = None
        result = response.result
        out = {'action': name, 'success': bool(result.success), 'message': result.message,
               'wall': round(time.monotonic() - wall0, 2), 'sim': round(self.clock() - sim0, 2)}
        if hasattr(result, 'finger_gap'):
            out['finger_gap'] = round(result.finger_gap, 4)
        return out

    def grasp(self, object_id: str, x: float, y: float, z: float, yaw: float, width: float) -> dict:
        goal = Grasp.Goal(object_id=object_id, target=_pose_stamped(x, y, z, yaw),
                          width=float(width))
        return self._call('grasp', goal)

    def place(self, x: float, y: float, z: float, yaw: float = 0.0) -> dict:
        return self._call('place', Place.Goal(target=_pose_stamped(x, y, z, yaw)))

    def nudge(self, x: float, y: float, z: float, dx: float, dy: float, distance: float,
              radius: float) -> dict:
        goal = Nudge.Goal(target=_pose_stamped(x, y, z), direction=Vector3(x=dx, y=dy, z=0.0),
                          distance=float(distance), radius=float(radius))
        return self._call('nudge', goal)

    def look_closer(self, x: float, y: float, z: float, height: float = 0.0) -> dict:
        goal = LookCloser.Goal(target=_pose_stamped(x, y, z), height=float(height))
        return self._call('look_closer', goal)

    def hold(self, reason: str) -> dict:
        response = self.ros.wait(self._hold.call_async(Hold.Request(reason=reason)), 10.0)
        return {'success': response.success, 'message': response.message}


class ArmTools:
    """Episode resets: move the arm to a joint configuration and open the gripper.

    These bypass the motion server on purpose: they belong to the test harness,
    not to the program under test.
    """

    def __init__(self, ros: RosContext):
        self.ros = ros
        self.move_group = ActionClient(ros.node, MoveGroup, '/move_action')
        self.gripper = ActionClient(ros.node, GripperCommand, '/panda_hand_controller/gripper_cmd')
        self._joints: dict[str, float] = {}
        ros.node.create_subscription(JointState, '/joint_states', self._on_joints, 10)

    def _on_joints(self, msg: JointState):
        self._joints.update(zip(msg.name, msg.position))

    def wait_ready(self, timeout: float = 120.0) -> None:
        if not self.move_group.wait_for_server(timeout_sec=timeout):
            raise TimeoutError('/move_action not available')
        if not self.gripper.wait_for_server(timeout_sec=timeout):
            raise TimeoutError('gripper action not available')

    def finger_gap(self) -> float:
        return self._joints.get('panda_finger_joint1', 0.0) + self._joints.get(
            'panda_finger_joint2', 0.0)

    def open_gripper(self, gap: float = geometry.MAX_OPENING) -> bool:
        goal = GripperCommand.Goal()
        goal.command.position = gap / 2
        goal.command.max_effort = 20.0
        handle = self.ros.wait(self.gripper.send_goal_async(goal), 10.0)
        if not handle.accepted:
            return False
        self.ros.wait(handle.get_result_async(), 30.0)
        return True

    def move_joints(self, joints=READY, scaling: float = 0.5) -> bool:
        request = MotionPlanRequest()
        request.group_name = 'panda_arm'
        request.pipeline_id = 'ompl'
        request.planner_id = 'RRTConnectkConfigDefault'
        request.num_planning_attempts = 1
        request.allowed_planning_time = 5.0
        request.max_velocity_scaling_factor = scaling
        request.max_acceleration_scaling_factor = scaling
        request.start_state.is_diff = True
        constraints = Constraints()
        for name, value in zip(ARM_JOINTS, joints):
            constraints.joint_constraints.append(JointConstraint(
                joint_name=name, position=float(value), tolerance_above=0.005,
                tolerance_below=0.005, weight=1.0))
        request.goal_constraints = [constraints]
        goal = MoveGroup.Goal(request=request, planning_options=PlanningOptions(
            plan_only=False, replan=True, replan_attempts=3))
        handle = self.ros.wait(self.move_group.send_goal_async(goal), 10.0)
        if not handle.accepted:
            return False
        result = self.ros.wait(handle.get_result_async(), 120.0).result
        return result.error_code.val == MoveItErrorCodes.SUCCESS
