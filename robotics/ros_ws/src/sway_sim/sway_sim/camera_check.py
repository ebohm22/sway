"""Check that the overhead RGB-D camera delivers frames over ROS.

    ros2 run sway_sim camera_check [--seconds 10] [--save DIR]

Counts messages on /camera/image_raw, /camera/depth/image_raw and
/camera/camera_info, reports their rates in wall-clock and simulated time,
and optionally saves the last colour frame and a normalised depth image as PNG.
Exits with status 1 if no colour frame arrived.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

TOPICS = {
    'color': ('/camera/image_raw', Image),
    'depth': ('/camera/depth/image_raw', Image),
    'info': ('/camera/camera_info', CameraInfo),
}


class CameraCheck(Node):
    def __init__(self):
        # Wall time: rates come from the header stamps, and /clock would cost a core.
        super().__init__('camera_check',
                         parameter_overrides=[Parameter('use_sim_time', value=False)])
        self.counts = {key: 0 for key in TOPICS}
        self.first_stamp: dict[str, float] = {}
        self.last_stamp: dict[str, float] = {}
        self.last: dict[str, object] = {}
        for key, (topic, msg_type) in TOPICS.items():
            self.create_subscription(msg_type, topic, self._callback(key), qos_profile_sensor_data)

    def _callback(self, key):
        def callback(msg):
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self.counts[key] += 1
            self.first_stamp.setdefault(key, stamp)
            self.last_stamp[key] = stamp
            self.last[key] = msg
        return callback


def image_array(msg: Image) -> np.ndarray:
    if msg.encoding in ('rgb8', 'bgr8'):
        array = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        array = array[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        return array[:, :, ::-1] if msg.encoding == 'rgb8' else array  # to BGR for OpenCV
    if msg.encoding == '32FC1':
        array = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.step // 4)
        return array[:, :msg.width]
    raise ValueError(f'unsupported encoding {msg.encoding}')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--seconds', type=float, default=10.0, help='wall-clock listening time')
    parser.add_argument('--save', default='', help='directory for color.png and depth.png')
    args = parser.parse_args(argv)

    rclpy.init()
    node = CameraCheck()
    start = time.monotonic()
    while time.monotonic() - start < args.seconds:
        rclpy.spin_once(node, timeout_sec=0.1)
    wall = time.monotonic() - start

    report = {'wall_seconds': round(wall, 2)}
    for key in TOPICS:
        count = node.counts[key]
        entry = {'topic': TOPICS[key][0], 'messages': count, 'wall_hz': round(count / wall, 2)}
        if count > 1:
            sim_span = node.last_stamp[key] - node.first_stamp[key]
            entry['sim_hz'] = round((count - 1) / sim_span, 2) if sim_span > 0 else None
        msg = node.last.get(key)
        if isinstance(msg, Image):
            entry.update(width=msg.width, height=msg.height, encoding=msg.encoding,
                         frame_id=msg.header.frame_id)
            if key == 'depth':
                depth = image_array(msg)
                finite = depth[np.isfinite(depth)]
                if finite.size:
                    entry.update(depth_min=round(float(finite.min()), 3),
                                 depth_max=round(float(finite.max()), 3))
            else:
                color = image_array(msg)
                entry['mean_bgr'] = [round(float(v), 1) for v in color.reshape(-1, 3).mean(axis=0)]
        report[key] = entry

    if args.save and 'color' in node.last:
        import cv2

        os.makedirs(args.save, exist_ok=True)
        cv2.imwrite(os.path.join(args.save, 'color.png'), image_array(node.last['color']))
        if 'depth' in node.last:
            depth = image_array(node.last['depth']).copy()
            finite = np.isfinite(depth)
            if finite.any():
                lo, hi = depth[finite].min(), depth[finite].max()
                scaled = np.zeros(depth.shape, dtype=np.uint8)
                scaled[finite] = (255 * (depth[finite] - lo) / max(hi - lo, 1e-6)).astype(np.uint8)
                cv2.imwrite(os.path.join(args.save, 'depth.png'), scaled)
        report['saved_to'] = args.save

    print(json.dumps(report, indent=2))
    node.destroy_node()
    rclpy.shutdown()
    return 0 if node.counts['color'] > 0 else 1


if __name__ == '__main__':
    sys.exit(main())
