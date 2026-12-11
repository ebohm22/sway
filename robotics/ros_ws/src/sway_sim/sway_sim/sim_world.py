"""Ground truth from, and object management in, the running Gazebo world.

Reads object poses and simulation statistics directly over gz-transport and
spawns/removes objects through the ROS services that sim.launch.py bridges
(/world/<world>/create and /remove). Used by the episode runner and the
scripted baseline; a Sway program never sees this ground truth.

Why not gz-transport for the services too: the gz-transport 13 Python binding's
blocking Node.request() keeps holding the GIL, so any gz-transport subscription
callback in the same process deadlocks it until the request times out.
Subscriptions and publishers are fine; only request() is avoided here.
"""

from __future__ import annotations

import math
import subprocess
import threading
import time
from dataclasses import dataclass

from gz.msgs10.empty_pb2 import Empty
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.world_stats_pb2 import WorldStatistics
from gz.transport13 import Node as GzNode
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import DeleteEntity, SpawnEntity

from .objects import category_of, object_sdf
from .world_sdf import FAST_RTF, WORLD_NAME

SPAWN_HEIGHT = 0.0015  # m above the table top; objects settle within a few steps


@dataclass(frozen=True)
class ModelPose:
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]  # x, y, z, w
    sim_time: float


class SimWorld:
    def __init__(self, ros, world: str = WORLD_NAME, assist_topic_prefix: str = '/sway_sim/assist'):
        """ros: a ros_clients.RosContext (its node hosts the service clients)."""
        self.ros = ros
        self.world = world
        self.assist_prefix = assist_topic_prefix
        self.gz = GzNode()
        self._lock = threading.Lock()
        self._poses: dict[str, ModelPose] = {}
        self._stats: WorldStatistics | None = None
        self._assist_pubs = {}
        self.gz.subscribe(Pose_V, f'/world/{world}/pose/info', self._on_poses)
        self.gz.subscribe(WorldStatistics, '/stats', self._on_stats)
        self._create = ros.node.create_client(SpawnEntity, f'/world/{world}/create')
        self._remove = ros.node.create_client(DeleteEntity, f'/world/{world}/remove')

    # ---------------------------------------------------------------- topics
    def _on_poses(self, msg: Pose_V):
        # Keep only the objects: the message also carries every robot, table
        # and bin link at 60 Hz, which is costly to convert in Python.
        stamp = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        update = {
            pose.name: ModelPose(
                (pose.position.x, pose.position.y, pose.position.z),
                (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w),
                stamp)
            for pose in msg.pose if category_of(pose.name)}
        with self._lock:
            self._poses.update(update)

    def _on_stats(self, msg: WorldStatistics):
        with self._lock:
            self._stats = msg

    def wait_ready(self, timeout: float = 60.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                ready = self._stats is not None
            if ready and self._create.service_is_ready() and self._remove.service_is_ready():
                return
            time.sleep(0.1)
        raise TimeoutError(f'Gazebo world {self.world!r} or its bridged services are not available')

    def sim_time(self) -> float:
        with self._lock:
            stats = self._stats
        if stats is None:
            return 0.0
        return stats.sim_time.sec + stats.sim_time.nsec * 1e-9

    def stats(self) -> dict:
        with self._lock:
            stats = self._stats
        if stats is None:
            return {}
        return {
            'sim_time': stats.sim_time.sec + stats.sim_time.nsec * 1e-9,
            'real_time': stats.real_time.sec + stats.real_time.nsec * 1e-9,
            'real_time_factor': stats.real_time_factor,
            'iterations': stats.iterations,
        }

    def poses(self, names=None) -> dict[str, ModelPose]:
        with self._lock:
            if names is None:
                return dict(self._poses)
            return {name: self._poses[name] for name in names if name in self._poses}

    def wait_sim(self, seconds: float, timeout: float | None = None) -> None:
        """Block until `seconds` of simulated time have passed."""
        start = self.sim_time()
        deadline = time.monotonic() + (timeout if timeout is not None else 10 * seconds + 30)
        while self.sim_time() - start < seconds:
            if time.monotonic() > deadline:
                raise TimeoutError('simulation time is not advancing')
            time.sleep(0.02)

    # -------------------------------------------------------------- services
    def spawn_object(self, name: str, category: str, x: float, y: float, yaw: float,
                     scale: float = 1.0, assist: bool = False) -> bool:
        request = SpawnEntity.Request()
        factory = request.entity_factory
        factory.name = name
        factory.allow_renaming = False
        factory.sdf = object_sdf(
            name, category, x, y, yaw, scale,
            assist_topic_prefix=f'{self.assist_prefix}/{name}' if assist else None)
        # The bridged message always carries a pose, which overrides the SDF's.
        factory.pose.position.x, factory.pose.position.y = float(x), float(y)
        factory.pose.position.z = SPAWN_HEIGHT
        factory.pose.orientation.z = math.sin(yaw / 2)
        factory.pose.orientation.w = math.cos(yaw / 2)
        response = self.ros.wait(self._create.call_async(request), 10.0)
        return bool(response.success)

    def remove_model(self, name: str) -> bool:
        request = DeleteEntity.Request()
        request.entity.name = name
        request.entity.type = Entity.MODEL
        response = self.ros.wait(self._remove.call_async(request), 10.0)
        return bool(response.success)

    def wait_present(self, names, timeout: float = 10.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if set(names) <= set(self.poses()):
                return True
            time.sleep(0.05)
        return False

    def wait_removed(self, names, timeout: float = 10.0) -> bool:
        """Wait until none of `names` appears in fresh pose messages."""
        names = set(names)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                for name in names:
                    self._poses.pop(name, None)
            time.sleep(0.25)
            with self._lock:
                if not names & set(self._poses):
                    return True
        return False

    def set_real_time_factor(self, rtf: float, step_size: float = 0.001) -> bool:
        """Change the target real-time factor via `gz service` (<= 0: as fast as possible).

        gz-sim accepts the request but ignores a factor <= 0, so that is sent as FAST_RTF.
        """
        if rtf <= 0:
            rtf = FAST_RTF
        request = f'max_step_size: {step_size}, real_time_factor: {rtf}'
        completed = subprocess.run(
            ['gz', 'service', '-s', f'/world/{self.world}/set_physics',
             '--reqtype', 'gz.msgs.Physics', '--reptype', 'gz.msgs.Boolean',
             '--timeout', '5000', '--req', request],
            capture_output=True, text=True, timeout=30, check=False)
        return 'data: true' in completed.stdout

    def close(self) -> None:
        """Drop gz-transport subscriptions before interpreter shutdown.

        Destroying a gz-transport Python node that still has subscriptions
        during interpreter teardown aborts the process.
        """
        for topic in (f'/world/{self.world}/pose/info', '/stats'):
            self.gz.unsubscribe(topic)
        self._assist_pubs.clear()
        self.gz = None

    def assist(self, name: str, verb: str) -> None:
        """Publish attach/detach to an object's grasp-assist DetachableJoint."""
        topic = f'{self.assist_prefix}/{name}/{verb}'
        publisher = self._assist_pubs.get(topic)
        if publisher is None:
            publisher = self.gz.advertise(topic, Empty)
            self._assist_pubs[topic] = publisher
            time.sleep(0.3)  # let the subscriber connect
        publisher.publish(Empty())
