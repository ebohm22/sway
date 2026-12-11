"""Score an episode from ground-truth object positions (pure geometry, no ROS).

Each object is reduced to the world position of the centre of its bounding box
(so a toppled bottle is judged by where its body is, not by its base).

An object counts as placed in a bin when that centre lies inside the bin's
inner footprint, no higher than STACK_MARGIN above the rim (objects may rest on
each other inside a bin), and the object is not still held by the gripper. The
episode runner stops the arm before scoring and tells score_episode which
object, if any, is between the fingers.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .layout import Layout
from .objects import scaled

STACK_MARGIN = 0.20   # m above the bin rim; higher centres count as 'lifted'
TABLE_MARGIN = 0.20   # m above the table top; higher centres count as 'lifted'
FLOOR_BELOW = -0.2    # m; centres lower than this fell off the table

LOCATIONS = ('table', 'lifted', 'held', 'floor', 'off_table', 'missing')


@dataclass(frozen=True)
class Placement:
    name: str
    category: str
    location: str           # a bin name or one of LOCATIONS
    correct: bool
    position: tuple[float, float, float] | None

    def to_dict(self) -> dict:
        return asdict(self)


def quat_rotate(q: tuple[float, float, float, float], v: tuple[float, float, float]):
    """Rotate vector v by unit quaternion q = (x, y, z, w)."""
    x, y, z, w = q
    vx, vy, vz = v
    # t = 2 * cross(q.xyz, v); v' = v + w * t + cross(q.xyz, t)
    tx = 2 * (y * vz - z * vy)
    ty = 2 * (z * vx - x * vz)
    tz = 2 * (x * vy - y * vx)
    return (vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx))


def object_center(category: str, scale: float, position, orientation) -> tuple[float, float, float]:
    """World position of the object's bounding-box centre from its model pose."""
    shape = scaled(category, scale)
    offset = quat_rotate(orientation, (0.0, 0.0, shape.height / 2))
    return (position[0] + offset[0], position[1] + offset[1], position[2] + offset[2])


def locate(center, layout: Layout) -> str:
    """Bin name, 'table', 'lifted', 'floor' or 'off_table' for an object centre."""
    x, y, z = center
    if z < FLOOR_BELOW:
        return 'floor'
    ix, iy = layout.bin_inner
    for name, b in layout.bins.items():
        if abs(x - b.x) <= ix / 2 and abs(y - b.y) <= iy / 2:
            return name if z <= layout.bin_wall_height + STACK_MARGIN else 'lifted'
    cx, cy = layout.table_center
    sx, sy = layout.table_size
    if abs(x - cx) <= sx / 2 and abs(y - cy) <= sy / 2:
        return 'table' if z <= TABLE_MARGIN else 'lifted'
    return 'off_table'


def score_episode(objects, centers: dict, layout: Layout, held=()) -> dict:
    """objects: iterable of (name, category); centers: name -> (x, y, z) (missing if absent);
    held: names of objects still in the gripper.

    placement_rate is the fraction of objects whose final location is their
    category's bin.
    """
    placements = []
    for name, category in objects:
        center = centers.get(name)
        if center is None or any(math.isnan(c) for c in center):
            placements.append(Placement(name, category, 'missing', False, None))
            continue
        location = 'held' if name in held else locate(center, layout)
        placements.append(Placement(
            name, category, location, location == category,
            tuple(round(c, 4) for c in center)))
    total = len(placements)
    correct = sum(p.correct for p in placements)
    counts: dict[str, int] = {}
    for p in placements:
        if p.correct:
            key = 'correct_bin'
        elif p.location == 'review':
            key = 'review_bin'
        elif p.location in layout.bins:
            key = 'wrong_bin'
        else:
            key = p.location
        counts[key] = counts.get(key, 0) + 1
    return {
        'objects': total,
        'correct': correct,
        'placement_rate': (correct / total) if total else math.nan,
        'outcomes': counts,
        'placements': [p.to_dict() for p in placements],
    }
