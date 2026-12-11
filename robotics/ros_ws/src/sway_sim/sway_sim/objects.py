"""The four object categories, built from primitive SDF shapes (no mesh or Fuel downloads).

Every object is one rigid link whose origin is the centre of its footprint on the
table, so a model pose of (x, y, 0, 0, 0, yaw) rests the object on the table top.

    cup     red cylinder with a handle along its local +x axis
    box     blue cuboid, narrow along its local y axis
    bottle  tall green cylinder with a short neck
    toy     yellow square block with a round knob

A size factor (`scale`) multiplies every dimension; the mass scales with volume.

Grasp heights respect the Panda hand: the finger pads cover the grasp centre
+-9 mm, and the flat underside of the hand housing is 37.4 mm above it, so an
upright object must be shorter than grasp_height + 37.4 mm (see
test_objects.py, which checks every category over the whole scale range).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

CATEGORIES = ('cup', 'box', 'bottle', 'toy')

# Surface friction of every object (the finger pads use the same value; DART
# combines two surfaces by taking the smaller coefficient).
FRICTION = 1.2


@dataclass(frozen=True)
class Part:
    """One primitive shape.

    kind is 'box' (dims = size x, y, z), 'cylinder' (radius, length) or 'sphere' (radius).
    """

    name: str
    kind: str
    dims: tuple[float, ...]
    pose: tuple[float, float, float]  # centre relative to the object origin


@dataclass(frozen=True)
class Shape:
    parts: tuple[Part, ...]
    color: tuple[float, float, float]
    mass: float           # nominal mass in kg at scale 1
    grasp_width: float    # object width between the fingers
    grasp_height: float   # grasp centre above the table
    grasp_yaw: float      # fingers close along the object's y axis rotated by this angle
    round: bool           # rotationally symmetric: any grasp yaw works
    radius: float         # horizontal bounding radius (used by nudge)
    height: float         # total height


def _shape(category: str) -> Shape:
    if category == 'cup':
        r, h = 0.030, 0.075
        return Shape(
            parts=(
                Part('body', 'cylinder', (r, h), (0.0, 0.0, h / 2)),
                Part('handle', 'box', (0.018, 0.010, 0.045), (r + 0.008, 0.0, h / 2)),
            ),
            color=(0.85, 0.12, 0.10), mass=0.10,
            grasp_width=2 * r, grasp_height=0.045, grasp_yaw=0.0, round=False,
            radius=r + 0.017, height=h)
    if category == 'box':
        sx, sy, sz = 0.055, 0.042, 0.050
        return Shape(
            parts=(Part('body', 'box', (sx, sy, sz), (0.0, 0.0, sz / 2)),),
            color=(0.12, 0.30, 0.85), mass=0.08,
            grasp_width=sy, grasp_height=0.028, grasp_yaw=0.0, round=False,
            radius=math.hypot(sx, sy) / 2, height=sz)
    if category == 'bottle':
        r, h, rn, hn = 0.022, 0.095, 0.010, 0.015
        return Shape(
            parts=(
                Part('body', 'cylinder', (r, h), (0.0, 0.0, h / 2)),
                Part('neck', 'cylinder', (rn, hn), (0.0, 0.0, h + hn / 2)),
            ),
            color=(0.10, 0.62, 0.22), mass=0.12,
            grasp_width=2 * r, grasp_height=0.080, grasp_yaw=0.0, round=True,
            radius=r, height=h + hn)
    if category == 'toy':
        s, hb, rh = 0.040, 0.035, 0.013
        return Shape(
            parts=(
                Part('body', 'box', (s, s, hb), (0.0, 0.0, hb / 2)),
                Part('head', 'sphere', (rh,), (0.0, 0.0, hb + 0.004)),
            ),
            color=(0.95, 0.78, 0.08), mass=0.06,
            grasp_width=s, grasp_height=0.022, grasp_yaw=0.0, round=False,
            radius=s / math.sqrt(2), height=hb + 0.004 + rh)
    raise ValueError(f'unknown category {category!r}')


SHAPES = {category: _shape(category) for category in CATEGORIES}


def scaled(category: str, scale: float = 1.0) -> Shape:
    """The category's shape with every length multiplied by `scale`."""
    base = SHAPES[category]
    parts = tuple(
        Part(p.name, p.kind, tuple(d * scale for d in p.dims), tuple(c * scale for c in p.pose))
        for p in base.parts)
    return Shape(
        parts=parts, color=base.color, mass=base.mass * scale ** 3,
        grasp_width=base.grasp_width * scale, grasp_height=base.grasp_height * scale,
        grasp_yaw=base.grasp_yaw, round=base.round, radius=base.radius * scale,
        height=base.height * scale)


def category_of(model_name: str) -> str | None:
    """Objects are named '<category>_<index>'; returns the category or None."""
    head, _, tail = model_name.rpartition('_')
    return head if head in CATEGORIES and tail.isdigit() else None


def _geometry(part: Part) -> str:
    if part.kind == 'box':
        return f'<box><size>{part.dims[0]:.5f} {part.dims[1]:.5f} {part.dims[2]:.5f}</size></box>'
    if part.kind == 'cylinder':
        return (f'<cylinder><radius>{part.dims[0]:.5f}</radius>'
                f'<length>{part.dims[1]:.5f}</length></cylinder>')
    if part.kind == 'sphere':
        return f'<sphere><radius>{part.dims[0]:.5f}</radius></sphere>'
    raise ValueError(part.kind)


def _bounding_box(shape: Shape) -> tuple[float, float, float, float]:
    """Extent (dx, dy, dz) and centre height of the shape's bounding box."""
    lo = [math.inf] * 3
    hi = [-math.inf] * 3
    for part in shape.parts:
        if part.kind == 'box':
            half = [d / 2 for d in part.dims]
        elif part.kind == 'cylinder':
            half = [part.dims[0], part.dims[0], part.dims[1] / 2]
        else:
            half = [part.dims[0]] * 3
        for axis in range(3):
            lo[axis] = min(lo[axis], part.pose[axis] - half[axis])
            hi[axis] = max(hi[axis], part.pose[axis] + half[axis])
    return (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], (hi[2] + lo[2]) / 2)


def object_sdf(name: str, category: str, x: float, y: float, yaw: float,
               scale: float = 1.0, z: float = 0.0015,
               assist_topic_prefix: str | None = None) -> str:
    """SDF model for one object at (x, y, yaw), resting on the table top.

    With `assist_topic_prefix`, the model also carries a gz-sim DetachableJoint
    system (the optional grasp assist): '<prefix>/attach' welds the object to the
    Panda hand and '<prefix>/detach' releases it. The system attaches as soon as
    it finds the robot, so the spawner must publish detach right after spawning.
    """
    shape = scaled(category, scale)
    dx, dy, dz, cz = _bounding_box(shape)
    m = shape.mass
    ixx = m / 12.0 * (dy * dy + dz * dz)
    iyy = m / 12.0 * (dx * dx + dz * dz)
    izz = m / 12.0 * (dx * dx + dy * dy)
    r, g, b = shape.color
    surface = (f'<surface><friction><ode><mu>{FRICTION}</mu><mu2>{FRICTION}</mu2></ode>'
               '</friction></surface>')
    material = (f'<material><ambient>{r:.3f} {g:.3f} {b:.3f} 1</ambient>'
                f'<diffuse>{r:.3f} {g:.3f} {b:.3f} 1</diffuse>'
                '<specular>0.2 0.2 0.2 1</specular></material>')
    elements = []
    for part in shape.parts:
        px, py, pz = part.pose
        pose = f'<pose>{px:.5f} {py:.5f} {pz:.5f} 0 0 0</pose>'
        geometry = _geometry(part)
        elements.append(
            f'<collision name="{part.name}_collision">{pose}<geometry>{geometry}</geometry>'
            f'{surface}</collision>')
        elements.append(
            f'<visual name="{part.name}_visual">{pose}<geometry>{geometry}</geometry>'
            f'{material}</visual>')
    plugin = ''
    if assist_topic_prefix:
        plugin = (
            '<plugin filename="gz-sim-detachable-joint-system" '
            'name="gz::sim::systems::DetachableJoint">'
            '<parent_link>link</parent_link>'
            '<child_model>panda</child_model>'
            '<child_link>panda_link7</child_link>'
            f'<attach_topic>{assist_topic_prefix}/attach</attach_topic>'
            f'<detach_topic>{assist_topic_prefix}/detach</detach_topic>'
            f'<output_topic>{assist_topic_prefix}/state</output_topic>'
            '</plugin>')
    return (
        '<?xml version="1.0"?>\n<sdf version="1.10">'
        f'<model name="{name}">'
        f'<pose>{x:.5f} {y:.5f} {z:.5f} 0 0 {yaw:.5f}</pose>'
        '<link name="link">'
        f'<inertial><pose>0 0 {cz:.5f} 0 0 0</pose><mass>{m:.5f}</mass>'
        f'<inertia><ixx>{ixx:.3e}</ixx><iyy>{iyy:.3e}</iyy><izz>{izz:.3e}</izz>'
        '<ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>'
        + ''.join(elements) +
        '</link>' + plugin + '</model></sdf>\n')
