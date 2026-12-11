"""Check the motion server's heartbeat watchdog against a killed client process.

    ros2 run sway_sim watchdog_check [--trials 5]

Per trial: start a separate process that publishes /sway/heartbeat at 10 Hz
(standing in for a Sway program), start a LookCloser motion, SIGKILL the
heartbeat process mid-motion, and measure
  - the time from the kill to the motion server's 'hold: watchdog' event,
  - the time from the last heartbeat to that event,
  - whether the running action ended as held, and how long the arm took to stop,
  - that goals are rejected while held and accepted after heartbeats resume.
Needs a running simulation with the motion server and nothing else moving the arm.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time

from rcl_interfaces.srv import GetParameters
from rclpy.action import ActionClient
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, String

from sway_interfaces.action import LookCloser

from .ros_clients import ArmTools, RosContext, _pose_stamped

HEARTBEAT_CHILD = r'''
import sys, time, rclpy
from std_msgs.msg import Empty
rclpy.init()
node = rclpy.create_node('fake_sway_heartbeat')
pub = node.create_publisher(Empty, '/sway/heartbeat', 10)
while True:
    pub.publish(Empty())
    print(repr(time.monotonic()), flush=True)
    time.sleep(0.1)
'''


class Probe:
    def __init__(self, ros: RosContext):
        self.ros = ros
        self.events: list[tuple[float, str]] = []
        self.velocity = 0.0
        self.lock = threading.Lock()
        ros.node.create_subscription(String, '/motion/events', self._on_event, 10)
        ros.node.create_subscription(JointState, '/joint_states', self._on_joints, 10)
        self.look = ActionClient(ros.node, LookCloser, '/motion/look_closer')
        self.heartbeat = ros.node.create_publisher(Empty, '/sway/heartbeat', 10)

    def _on_event(self, msg):
        with self.lock:
            self.events.append((time.monotonic(), msg.data))

    def _on_joints(self, msg):
        arm = [abs(v) for n, v in zip(msg.name, msg.velocity) if n.startswith('panda_joint')]
        self.velocity = max(arm) if arm else 0.0

    def wait_event(self, text, since: float, timeout: float = 5.0):
        """First event after `since` containing `text` (or any of a tuple of texts)."""
        texts = (text,) if isinstance(text, str) else tuple(text)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.lock:
                for stamp, data in self.events:
                    if stamp >= since and any(t in data for t in texts):
                        return stamp, data
            time.sleep(0.002)
        return None, None


def trial(probe: Probe, arm: ArmTools, index: int) -> dict:
    ros = probe.ros
    child = subprocess.Popen([sys.executable, '-c', HEARTBEAT_CHILD], stdout=subprocess.PIPE,
                             text=True, env=os.environ.copy())
    beats: list[float] = []
    reader = threading.Thread(target=lambda: [beats.append(float(line)) for line in child.stdout],
                              daemon=True)
    started = time.monotonic()
    reader.start()
    # Child startup and discovery: wait until the server reports that it gets
    # the child's heartbeats (armed, or resumed after the previous trial's trip).
    armed, _ = probe.wait_event(('watchdog: armed', 'heartbeat resumed'), started, timeout=30.0)
    if armed is None:
        child.kill()
        raise RuntimeError('the motion server never received the heartbeat process')
    time.sleep(0.5)

    far = (0.55, 0.25 if index % 2 == 0 else -0.25, 0.05)
    goal = LookCloser.Goal(target=_pose_stamped(*far), height=0.25)
    for _ in range(20):
        handle = ros.wait(probe.look.send_goal_async(goal), 10.0)
        if handle.accepted:
            break
        time.sleep(0.25)
    else:
        child.kill()
        raise RuntimeError('motion server keeps rejecting goals despite heartbeats')
    result_future = handle.get_result_async()
    # Kill mid-motion: wait until the arm is actually moving.
    deadline = time.monotonic() + 10.0
    while probe.velocity < 0.2 and time.monotonic() < deadline:
        time.sleep(0.005)
    moving_before = probe.velocity
    kill_time = time.monotonic()
    os.kill(child.pid, signal.SIGKILL)
    child.wait()
    last_beat = max(b for b in beats if b <= kill_time)
    event_time, event = probe.wait_event('hold: watchdog', kill_time)
    result = ros.wait(result_future, 30.0).result
    stop_time = None
    if event_time is not None:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if probe.velocity < 0.01:
                stop_time = time.monotonic()
                break
            time.sleep(0.002)
    # While held, new goals are rejected.
    rejected = not ros.wait(probe.look.send_goal_async(goal), 10.0).accepted
    # Heartbeats resume -> goals accepted again.
    resume_at = time.monotonic()
    for _ in range(5):
        probe.heartbeat.publish(Empty())
        time.sleep(0.1)
    resumed, _ = probe.wait_event('heartbeat resumed', resume_at)
    stop_beats = threading.Event()

    def keep_beating():
        while not stop_beats.is_set():
            probe.heartbeat.publish(Empty())
            time.sleep(0.1)

    beater = threading.Thread(target=keep_beating, daemon=True)
    beater.start()
    accepted_handle = ros.wait(probe.look.send_goal_async(
        LookCloser.Goal(target=_pose_stamped(0.45, 0.0, 0.05), height=0.3)), 10.0)
    accepted = accepted_handle.accepted
    if accepted:
        ros.wait(accepted_handle.get_result_async(), 60.0)
    # Stop beating last: the watchdog then trips once more with nothing running.
    stop_beats.set()
    beater.join()
    time.sleep(0.5)
    return {
        'trial': index,
        'arm_speed_at_kill_rad_s': round(moving_before, 3),
        'kill_to_hold_ms': round((event_time - kill_time) * 1000, 1) if event_time else None,
        'last_heartbeat_to_hold_ms': (round((event_time - last_beat) * 1000, 1)
                                      if event_time else None),
        'hold_to_arm_stopped_ms': round((stop_time - event_time) * 1000, 1) if stop_time else None,
        'event': event,
        'action_success': bool(result.success),
        'action_message': result.message,
        'goal_rejected_while_held': rejected,
        'resumed_event': resumed is not None,
        'goal_accepted_after_resume': accepted,
    }


def hold_service_trial(probe: Probe) -> dict:
    """Call /motion/hold during a motion (no heartbeat involved)."""
    from sway_interfaces.srv import Hold

    ros = probe.ros
    client = ros.node.create_client(Hold, '/motion/hold')
    client.wait_for_service(timeout_sec=10.0)
    goal = LookCloser.Goal(target=_pose_stamped(0.55, -0.25, 0.05), height=0.25)
    handle = ros.wait(probe.look.send_goal_async(goal), 10.0)
    result_future = handle.get_result_async()
    deadline = time.monotonic() + 10.0
    while probe.velocity < 0.2 and time.monotonic() < deadline:
        time.sleep(0.005)
    moving = probe.velocity
    call_time = time.monotonic()
    response = ros.wait(client.call_async(Hold.Request(reason='watchdog_check')), 10.0)
    result = ros.wait(result_future, 30.0).result
    stop_time = None
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if probe.velocity < 0.01:
            stop_time = time.monotonic()
            break
        time.sleep(0.002)
    accepted_handle = ros.wait(probe.look.send_goal_async(
        LookCloser.Goal(target=_pose_stamped(0.45, 0.0, 0.05), height=0.3)), 10.0)
    if accepted_handle.accepted:
        ros.wait(accepted_handle.get_result_async(), 60.0)
    return {
        'trial': 'hold_service',
        'arm_speed_at_call_rad_s': round(moving, 3),
        'service_success': bool(response.success),
        'action_success': bool(result.success),
        'action_message': result.message,
        'call_to_arm_stopped_ms': round((stop_time - call_time) * 1000, 1) if stop_time else None,
        'goal_accepted_after_hold': accepted_handle.accepted,
    }


def disarm(ros: RosContext) -> None:
    """Re-set watchdog_timeout so the server stops expecting heartbeats."""
    from rcl_interfaces.msg import Parameter as ParameterMsg, ParameterType, ParameterValue
    from rcl_interfaces.srv import SetParameters

    client = ros.node.create_client(SetParameters, '/motion_server/set_parameters')
    client.wait_for_service(timeout_sec=10.0)
    get = ros.node.create_client(GetParameters, '/motion_server/get_parameters')
    get.wait_for_service(timeout_sec=10.0)
    current = ros.wait(get.call_async(GetParameters.Request(names=['watchdog_timeout'])), 10.0)
    value = current.values[0].double_value
    parameter = ParameterMsg(name='watchdog_timeout', value=ParameterValue(
        type=ParameterType.PARAMETER_DOUBLE, double_value=value))
    ros.wait(client.call_async(SetParameters.Request(parameters=[parameter])), 10.0)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Heartbeat watchdog check')
    parser.add_argument('--trials', type=int, default=5)
    args = parser.parse_args(argv)
    ros = RosContext('watchdog_check')
    try:
        probe = Probe(ros)
        arm = ArmTools(ros)
        arm.wait_ready()
        if not probe.look.wait_for_server(timeout_sec=60.0):
            raise TimeoutError('motion server not available')
        arm.move_joints()
        service = hold_service_trial(probe)
        print(json.dumps(service))
        results = [trial(probe, arm, i) for i in range(args.trials)]
        for r in results:
            print(json.dumps(r))
        latencies = [r['kill_to_hold_ms'] for r in results if r['kill_to_hold_ms'] is not None]
        ok = (len(latencies) == len(results)
              and all(r['goal_rejected_while_held'] and r['goal_accepted_after_resume']
                      and not r['action_success'] for r in results)
              and service['service_success'] and not service['action_success']
              and service['goal_accepted_after_hold'])
        if latencies:
            print(f'kill -> hold: min {min(latencies):.0f} ms, max {max(latencies):.0f} ms; '
                  f'all checks {"passed" if ok else "FAILED"}')
        disarm(ros)
        arm.move_joints()
        return 0 if ok else 1
    finally:
        ros.shutdown()


if __name__ == '__main__':
    sys.exit(main())
