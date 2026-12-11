"""Scripted pick-and-place baseline with ground-truth perception.

The baseline plays the role that sorter.sway will play in M8, minus judgment:
it reads every object's true pose and category from Gazebo (no camera, no
detector) and calls the motion server's Grasp, Place and Nudge actions to put
each object into its category's bin. Its placement rate is the number Sway must
match or beat.

Strategy, one object at a time:
1. Candidates are objects whose centre is on the table (not in a bin, not fallen).
2. Pick the tallest first, then the nearest to the robot: tall neighbours are
   what the hand housing (0.20 m wide along the closing axis) can hit.
3. Upright objects are grasped at their category's grasp height, with the
   fingers across the object's narrow side; round objects turn the closing axis
   away from the nearest neighbour. Toppled objects are grasped across their body.
   Objects are released at the bin pose, offset by up to 4 cm per axis so that
   successive objects do not land on each other (RELEASE_SLOTS; optional).
4. On a failed grasp the object is re-read from the simulator and retried; if
   planning failed (no IK or no straight descent), it is nudged towards the
   middle of the object area first. After `max_attempts` the object is skipped.

The planning functions at the top are pure and unit-tested.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field

from . import geometry
from .layout import Layout
from .objects import category_of, scaled
from .scoring import locate, object_center, quat_rotate

UPRIGHT_COS = math.cos(math.radians(30))
TALLEST_FIRST = {'bottle': 0, 'cup': 1, 'toy': 2, 'box': 3}
# Release points within a bin, relative to its centre, for the 1st, 2nd, ...
# object placed there (then repeating). Releasing every object at the centre
# piles them up; in the first 50-episode run a third cup toppled out of the
# cup bin in 3 episodes.
RELEASE_SLOTS = ((0.0, 0.0), (0.04, 0.04), (-0.04, -0.04), (0.04, -0.04), (-0.04, 0.04))


@dataclass(frozen=True)
class ObjectState:
    name: str
    category: str
    scale: float
    position: tuple[float, float, float]            # model origin: centre of the footprint
    orientation: tuple[float, float, float, float]  # x, y, z, w

    @property
    def center(self) -> tuple[float, float, float]:
        return object_center(self.category, self.scale, self.position, self.orientation)

    @property
    def upright(self) -> bool:
        return quat_rotate(self.orientation, (0.0, 0.0, 1.0))[2] >= UPRIGHT_COS

    @property
    def yaw(self) -> float:
        return geometry.yaw_from_quat(self.orientation)


@dataclass(frozen=True)
class GraspPlan:
    x: float
    y: float
    z: float
    yaw: float      # fingers close along Rz(yaw)'s y axis
    width: float


def _closest_mod_pi(options, target: float) -> float:
    def distance(angle):
        d = (angle - target) % math.pi
        return min(d, math.pi - d)
    return min(options, key=distance)


def plan_grasp(obj: ObjectState, neighbours: list[tuple[float, float]],
               table_z: float = 0.0) -> GraspPlan:
    """Grasp centre, yaw and expected width for one object."""
    shape = scaled(obj.category, obj.scale)
    cx, cy, cz = obj.center
    nearest = min(neighbours, key=lambda n: (n[0] - cx) ** 2 + (n[1] - cy) ** 2, default=None)
    # Yaw that puts the housing's long axis across the direction to the nearest neighbour.
    away = math.atan2(nearest[1] - cy, nearest[0] - cx) if nearest else math.atan2(cy, cx)
    if not obj.upright:
        axis = quat_rotate(obj.orientation, (0.0, 0.0, 1.0))
        along = math.atan2(axis[1], axis[0])
        width = min(geometry.MAX_OPENING, shape.grasp_width if shape.round else 2 * shape.radius)
        z = max(table_z + 0.012, cz)
        return GraspPlan(cx, cy, z, geometry.wrap_angle(along), width)
    ox, oy, oz = obj.position
    z = oz + shape.grasp_height
    base = obj.yaw + shape.grasp_yaw
    if shape.round:
        yaw = away
    elif obj.category == 'toy':
        yaw = _closest_mod_pi([base, base + math.pi / 2], away)
    else:
        yaw = base
    return GraspPlan(ox, oy, z, geometry.wrap_angle(yaw), shape.grasp_width)


def release_point(layout: Layout, category: str, placed_before: int, slots: bool = True):
    """Where to release the next object of `category`: the bin pose, offset by a slot."""
    b = layout.bins[category]
    dx, dy = RELEASE_SLOTS[placed_before % len(RELEASE_SLOTS)] if slots else (0.0, 0.0)
    return (b.x + dx, b.y + dy, b.z)


def pick_order(objects: list[ObjectState]) -> list[ObjectState]:
    """Tallest category first, then nearest to the robot base."""
    return sorted(objects, key=lambda o: (TALLEST_FIRST[o.category],
                                          math.hypot(o.position[0], o.position[1])))


def on_table(objects: list[ObjectState], layout: Layout) -> list[ObjectState]:
    return [o for o in objects if locate(o.center, layout) == 'table']


# ------------------------------------------------------------------ the loop
@dataclass
class BaselineReport:
    attempts: list[dict] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    stopped: str = ''


class ScriptedBaseline:
    def __init__(self, motion, world, layout: Layout, scales: dict[str, float],
                 max_attempts: int = 3, release_slots: bool = True, log=print):
        self.motion = motion        # ros_clients.MotionClient
        self.world = world          # sim_world.SimWorld
        self.layout = layout
        self.scales = scales        # object name -> size factor (from the episode spec)
        self.max_attempts = max_attempts
        self.release_slots = release_slots
        self.log = log
        self.stop = threading.Event()
        self.placed: dict[str, int] = {}  # bin -> objects released there

    def objects(self) -> list[ObjectState]:
        states = []
        for name, pose in self.world.poses(list(self.scales)).items():
            category = category_of(name)
            if category is not None:
                states.append(ObjectState(name, category, self.scales[name], pose.position,
                                          pose.orientation))
        return states

    def run(self, deadline: float) -> BaselineReport:
        """Sort until the table is clear, every object was skipped, or sim time passes deadline."""
        report = BaselineReport()
        failures: dict[str, int] = {}
        needs_nudge: set[str] = set()
        while True:
            if self.stop.is_set():
                report.stopped = 'stopped'
                break
            if self.world.sim_time() >= deadline:
                report.stopped = 'timeout'
                break
            states = self.objects()
            candidates = [o for o in pick_order(on_table(states, self.layout))
                          if failures.get(o.name, 0) < self.max_attempts]
            if not candidates:
                report.stopped = 'table clear' if not on_table(states, self.layout) else 'gave up'
                report.skipped = sorted(o.name for o in on_table(states, self.layout))
                break
            obj = candidates[0]
            neighbours = [o.center[:2] for o in states if o.name != obj.name]
            if obj.name in needs_nudge:
                self._nudge(obj, report)
                needs_nudge.discard(obj.name)
                continue
            plan = plan_grasp(obj, neighbours)
            record = {'object': obj.name, 'category': obj.category,
                      'sim_start': round(self.world.sim_time(), 2),
                      'plan': [round(plan.x, 4), round(plan.y, 4), round(plan.z, 4),
                               round(plan.yaw, 3), round(plan.width, 4)],
                      'upright': obj.upright}
            grasp = self.motion.grasp(obj.name, plan.x, plan.y, plan.z, plan.yaw, plan.width)
            record['grasp'] = grasp
            if grasp['success'] and not self.stop.is_set():
                target = release_point(self.layout, obj.category,
                                       self.placed.get(obj.category, 0), self.release_slots)
                record['place'] = self.motion.place(*target)
                record['release'] = [round(v, 4) for v in target]
                if record['place']['success']:
                    self.placed[obj.category] = self.placed.get(obj.category, 0) + 1
                self.world.wait_sim(1.0)
                landed = {o.name: o for o in self.objects()}.get(obj.name)
                record['landed'] = locate(landed.center, self.layout) if landed else 'missing'
            else:
                failures[obj.name] = failures.get(obj.name, 0) + 1
                message = grasp.get('message', '')
                if 'IK' in message or 'straight-line' in message:
                    needs_nudge.add(obj.name)
            record['sim_end'] = round(self.world.sim_time(), 2)
            report.attempts.append(record)
            self.log(f"  {obj.name}: grasp {'ok' if grasp['success'] else 'FAILED'}"
                     f" ({grasp.get('message', '')})"
                     + (f", place {'ok' if record['place']['success'] else 'FAILED'}"
                        f" -> {record['landed']}" if 'place' in record else ''))
        return report

    def _nudge(self, obj: ObjectState, report: BaselineReport) -> None:
        cx, cy = self.layout.area_center
        x, y, z = obj.center
        dx, dy = cx - x, cy - y
        distance = min(0.08, max(0.03, math.hypot(dx, dy) - 0.02))
        shape = scaled(obj.category, obj.scale)
        result = self.motion.nudge(x, y, z, dx, dy, distance, shape.radius)
        report.attempts.append({'object': obj.name, 'category': obj.category, 'nudge': result})
        self.log(f"  {obj.name}: nudge {'ok' if result['success'] else 'FAILED'}"
                 f" ({result.get('message', '')})")
