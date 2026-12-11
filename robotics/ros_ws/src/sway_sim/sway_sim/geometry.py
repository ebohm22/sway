"""Top-down gripper geometry for the Panda (pure Python, no ROS).

Conventions:
- The grasp centre (TCP) is TCP_OFFSET below the hand origin along the hand's z
  axis, midway between the fingertip pads.
- A top-down gripper pose is given by the TCP position and a yaw: the hand
  points straight down and the fingers close along the world axis
  (cos(yaw + pi/2), sin(yaw + pi/2)), i.e. along the y axis of Rz(yaw).
- MoveIt's IK tip for the panda_arm group is panda_link8; panda_hand is
  panda_link8 rotated by -pi/4 about z.
Quaternions are (x, y, z, w).
"""

from __future__ import annotations

import math

TCP_OFFSET = 0.1034          # m, panda_hand origin to grasp centre
HAND_YAW_OFFSET = -math.pi / 4  # panda_hand relative to panda_link8 about z
MAX_OPENING = 0.08           # m between the fingers
# From the collision meshes of moveit_resources_panda_description:
HOUSING_CLEARANCE = 0.0374   # m, flat underside of the hand housing above the grasp centre
PAD_HALF_LENGTH = 0.009      # m, finger pads span the grasp centre +- this (tip at -0.0088)
FINGER_THICKNESS = 0.0264    # m, finger outside its inner face, along the closing axis
HOUSING_HALF_WIDTH = 0.104   # m, housing extent along the closing axis


def quat_multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def quat_from_yaw(yaw: float):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def yaw_from_quat(q) -> float:
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap_angle(angle: float) -> float:
    """Wrap to [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def top_down_hand_quat(yaw: float):
    """Orientation of panda_hand pointing down, fingers closing along Rz(yaw)'s y axis."""
    return quat_multiply(quat_from_yaw(yaw), (1.0, 0.0, 0.0, 0.0))  # Rz(yaw) * Rx(pi)


def flange_pose_for_tcp(position, yaw: float):
    """panda_link8 pose (position, quaternion) that puts the grasp centre at `position`."""
    hand = top_down_hand_quat(yaw)
    flange = quat_multiply(hand, quat_from_yaw(-HAND_YAW_OFFSET))
    x, y, z = position
    return (x, y, z + TCP_OFFSET), flange


def gripper_yaw_candidates(yaw: float) -> list[float]:
    """The gripper is symmetric: yaw and yaw + pi give the same grasp."""
    return [wrap_angle(yaw), wrap_angle(yaw + math.pi)]


def opening_for_width(width: float, clearance: float) -> float:
    """Finger gap to open to before grasping an object of `width` (0 = fully open)."""
    if width <= 0:
        return MAX_OPENING
    return min(MAX_OPENING, width + clearance)


# ---------------------------------------------------------------- kinematics
# Joint origins (xyz, rpy) of panda_joint1..7 and the fixed flange joint, from
# moveit_resources_panda_description/urdf/panda.urdf. Every revolute axis is z.
_PANDA_JOINTS = (
    ((0.0, 0.0, 0.333), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (-math.pi / 2, 0.0, 0.0)),
    ((0.0, -0.316, 0.0), (math.pi / 2, 0.0, 0.0)),
    ((0.0825, 0.0, 0.0), (math.pi / 2, 0.0, 0.0)),
    ((-0.0825, 0.384, 0.0), (-math.pi / 2, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (math.pi / 2, 0.0, 0.0)),
    ((0.088, 0.0, 0.0), (math.pi / 2, 0.0, 0.0)),
)
_FLANGE = (0.0, 0.0, 0.107)
# The URDF's soft limits (which MoveIt uses), except joint 4's upper limit:
# Franka's datasheet value -0.0698 instead of 0.0175, to keep seeds conservative.
JOINT_LIMITS = (
    (-2.8973, 2.8973), (-1.7628, 1.7628), (-2.8973, 2.8973), (-3.0718, -0.0698),
    (-2.8973, 2.8973), (-0.0175, 3.7525), (-2.8973, 2.8973),
)


def _rot_rpy(roll: float, pitch: float, yaw: float):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return ((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp, cp * sr, cp * cr))


def _matmul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
                 for i in range(3))


def _apply(r, v):
    return tuple(sum(r[i][k] * v[k] for k in range(3)) for i in range(3))


def flange_fk(q):
    """panda_link8 position and rotation matrix (rows) in panda_link0 for joints q[0..6]."""
    rotation = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    position = (0.0, 0.0, 0.0)
    for (xyz, rpy), angle in zip(_PANDA_JOINTS, q):
        position = tuple(p + d for p, d in zip(position, _apply(rotation, xyz)))
        rotation = _matmul(rotation, _rot_rpy(*rpy))
        rotation = _matmul(rotation, _rot_rpy(0.0, 0.0, angle))
    position = tuple(p + d for p, d in zip(position, _apply(rotation, _FLANGE)))
    return position, rotation


def tcp_fk(q):
    """Grasp-centre position and gripper yaw (as used by top-down poses) for joints q."""
    position, rotation = flange_fk(q)
    z_axis = (rotation[0][2], rotation[1][2], rotation[2][2])
    tcp = tuple(p + TCP_OFFSET * z for p, z in zip(position, z_axis))
    # The hand's y axis (the closing direction) is the flange's y axis turned by
    # HAND_YAW_OFFSET. For top_down_hand_quat(yaw) = Rz(yaw) * Rx(pi) it equals
    # (sin(yaw), -cos(yaw), 0), which gives the yaw back.
    c, s = math.cos(HAND_YAW_OFFSET), math.sin(HAND_YAW_OFFSET)
    hand_y = tuple(-s * rotation[i][0] + c * rotation[i][1] for i in range(3))
    yaw = math.atan2(hand_y[0], -hand_y[1])
    return tcp, yaw, z_axis


def top_down_seed(position, yaw: float, iterations: int = 60):
    """Joint seed with joint3 = joint5 = 0 that puts the hand straight down at `position`
    with the fingers closing along Rz(yaw)'s y axis; None if it does not converge
    within joint limits. Damped least squares on (q1, q2, q4, q6, q7)."""
    x, y, z = position
    azimuth = math.atan2(y, x)

    def full(v):
        return [v[0], v[1], 0.0, v[2], 0.0, v[3], v[4]]

    def residual(v):
        tcp, got_yaw, z_axis = tcp_fk(full(v))
        return [tcp[0] - x, tcp[1] - y, tcp[2] - z, z_axis[0], z_axis[1],
                math.sin(wrap_angle(got_yaw - yaw)) * 0.2]

    v = [azimuth, 0.3, -2.0, 2.3, wrap_angle(azimuth - yaw + math.pi / 4)]
    for _ in range(iterations):
        r = residual(v)
        if sum(e * e for e in r) < 1e-12:
            break
        jac = []
        for j in range(5):
            dv = list(v)
            dv[j] += 1e-6
            rj = residual(dv)
            jac.append([(a - b) / 1e-6 for a, b in zip(rj, r)])
        # Solve (J^T J + lambda I) dx = -J^T r  (J stored column-wise in jac)
        jtj = [[sum(jac[a][k] * jac[b][k] for k in range(6)) + (1e-4 if a == b else 0.0)
                for b in range(5)] for a in range(5)]
        jtr = [-sum(jac[a][k] * r[k] for k in range(6)) for a in range(5)]
        step = _solve5(jtj, jtr)
        v = [vi + si for vi, si in zip(v, step)]
    r = residual(v)
    if sum(e * e for e in r) > 1e-8:
        return None
    joints = full(v)
    joints[6] = wrap_angle(joints[6])
    joints[0] = wrap_angle(joints[0])
    for value, (lo, hi) in zip(joints, JOINT_LIMITS):
        if not lo <= value <= hi:
            return None
    return joints


def _solve5(a, b):
    """Gaussian elimination with partial pivoting for a small dense system."""
    n = len(b)
    m = [list(row) + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(col + 1, n):
            factor = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= factor * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x
