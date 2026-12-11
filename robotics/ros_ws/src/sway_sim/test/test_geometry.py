import math

import pytest

from sway_sim import geometry as g
from sway_sim.layout import load_layout

LAYOUT = load_layout()
READY = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]


def quat_matrix(q):
    x, y, z, w = q
    return ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)))


def test_ready_pose_forward_kinematics():
    # panda_link8 in the SRDF 'ready' state (value checked against MoveIt /compute_fk).
    position, rotation = g.flange_fk(READY)
    assert position == pytest.approx((0.3069, 0.0, 0.5903), abs=5e-4)
    assert rotation[2][2] == pytest.approx(-1.0, abs=1e-3)  # flange z points down


@pytest.mark.parametrize('yaw', [-2.5, -1.0, 0.0, 0.4, 1.9, 3.0])
def test_flange_pose_for_tcp_points_down(yaw):
    position, quat = g.flange_pose_for_tcp((0.5, 0.1, 0.03), yaw)
    assert position == pytest.approx((0.5, 0.1, 0.03 + g.TCP_OFFSET))
    rotation = quat_matrix(quat)
    assert rotation[2][2] == pytest.approx(-1.0)


@pytest.mark.parametrize('yaw', [-2.5, -1.0, 0.0, 0.4, 1.9, 3.0])
def test_seed_reaches_the_requested_pose(yaw):
    target = (0.5, -0.12, 0.04)
    solutions = [g.top_down_seed(target, y) for y in g.gripper_yaw_candidates(yaw)]
    solutions = [s for s in solutions if s is not None]
    assert solutions, 'one of the two symmetric yaws must be reachable'
    for joints in solutions:
        tcp, got_yaw, z_axis = g.tcp_fk(joints)
        assert tcp == pytest.approx(target, abs=1e-5)
        assert z_axis[2] == pytest.approx(-1.0, abs=1e-6)
        assert joints[2] == 0.0 and joints[4] == 0.0
        for value, (lo, hi) in zip(joints, g.JOINT_LIMITS):
            assert lo <= value <= hi


def test_seed_matches_flange_quaternion():
    for yaw in (0.3, -1.2):
        joints = g.top_down_seed((0.45, 0.05, 0.1), yaw)
        _, rotation = g.flange_fk(joints)
        _, quat = g.flange_pose_for_tcp((0.45, 0.05, 0.1), yaw)
        expected = quat_matrix(quat)
        for i in range(3):
            for j in range(3):
                assert rotation[i][j] == pytest.approx(expected[i][j], abs=1e-6)


def test_workspace_is_covered():
    # Every grasp in the object area and every bin release point has a seed.
    xs = [LAYOUT.area_x[0], sum(LAYOUT.area_x) / 2, LAYOUT.area_x[1]]
    ys = [LAYOUT.area_y[0], 0.0, LAYOUT.area_y[1]]
    for x in xs:
        for y in ys:
            for z in (0.015, 0.09, 0.2):
                for k in range(8):
                    yaw = -math.pi + k * math.pi / 4
                    assert any(g.top_down_seed((x, y, z), c) is not None
                               for c in g.gripper_yaw_candidates(yaw)), (x, y, z, yaw)
    for b in LAYOUT.bins.values():
        for z in (b.z, b.z + 0.1):
            assert any(g.top_down_seed((b.x, b.y, z), c) is not None
                       for c in g.gripper_yaw_candidates(0.0)), b


def test_angles_and_opening():
    assert g.wrap_angle(3 * math.pi) == pytest.approx(-math.pi)
    assert g.yaw_from_quat(g.quat_from_yaw(1.2)) == pytest.approx(1.2)
    a, b = g.gripper_yaw_candidates(2.0)
    assert g.wrap_angle(b - a) == pytest.approx(-math.pi)
    assert g.opening_for_width(0.0, 0.016) == g.MAX_OPENING
    assert g.opening_for_width(0.04, 0.016) == pytest.approx(0.056)
    assert g.opening_for_width(0.07, 0.016) == g.MAX_OPENING
