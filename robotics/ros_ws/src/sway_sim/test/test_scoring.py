import math

from sway_sim.layout import load_layout
from sway_sim.scoring import (STACK_MARGIN, locate, object_center, quat_rotate,
                              score_episode)

LAYOUT = load_layout()
IX, IY = LAYOUT.bin_inner
RIM = LAYOUT.bin_wall_height


def bin_point(name, dx=0.0, dy=0.0, z=0.03):
    b = LAYOUT.bins[name]
    return (b.x + dx, b.y + dy, z)


def test_inside_each_bin():
    for name in LAYOUT.bins:
        assert locate(bin_point(name), LAYOUT) == name
        assert locate(bin_point(name, IX / 2 - 1e-3, -IY / 2 + 1e-3), LAYOUT) == name


def test_just_outside_the_bin_footprint():
    for name in LAYOUT.bins:
        assert locate(bin_point(name, IX / 2 + 0.005), LAYOUT) != name
        assert locate(bin_point(name, 0.0, -IY / 2 - 0.005), LAYOUT) != name


def test_stacked_objects_count_but_lifted_ones_do_not():
    assert locate(bin_point('cup', z=RIM + STACK_MARGIN - 0.01), LAYOUT) == 'cup'
    assert locate(bin_point('cup', z=RIM + STACK_MARGIN + 0.01), LAYOUT) == 'lifted'


def test_table_floor_and_off_table():
    assert locate((0.5, 0.0, 0.03), LAYOUT) == 'table'
    assert locate((0.5, 0.0, 0.35), LAYOUT) == 'lifted'
    assert locate((0.5, 0.0, -0.7), LAYOUT) == 'floor'
    cx, cy = LAYOUT.table_center
    sx, _ = LAYOUT.table_size
    assert locate((cx + sx / 2 + 0.1, 0.0, 0.02), LAYOUT) == 'off_table'


def test_quat_rotate_and_centre():
    # 90 degrees about x maps z to -y.
    q = (math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4))
    x, y, z = quat_rotate(q, (0.0, 0.0, 1.0))
    assert abs(x) < 1e-12 and abs(y + 1.0) < 1e-12 and abs(z) < 1e-12
    upright = object_center('bottle', 1.0, (0.5, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    assert abs(upright[2] - 0.055) < 1e-9
    toppled = object_center('bottle', 1.0, (0.5, 0.0, 0.022), q)
    assert abs(toppled[1] + 0.055) < 1e-9 and abs(toppled[2] - 0.022) < 1e-9


def test_score_episode_counts():
    objects = [('cup_0', 'cup'), ('box_1', 'box'), ('toy_2', 'toy'), ('bottle_3', 'bottle'),
               ('cup_4', 'cup'), ('toy_5', 'toy')]
    centers = {
        'cup_0': bin_point('cup'),          # correct
        'box_1': bin_point('cup'),          # wrong bin
        'toy_2': (0.5, 0.1, 0.03),          # still on the table
        'bottle_3': bin_point('review'),    # review bin
        'cup_4': bin_point('cup', z=0.1),   # correct, but still held by the gripper
        # toy_5 missing
    }
    score = score_episode(objects, centers, LAYOUT, held=['cup_4'])
    assert score['objects'] == 6
    assert score['correct'] == 1
    assert abs(score['placement_rate'] - 1 / 6) < 1e-12
    assert score['outcomes'] == {'correct_bin': 1, 'wrong_bin': 1, 'table': 1, 'review_bin': 1,
                                 'held': 1, 'missing': 1}
    locations = {p['name']: p['location'] for p in score['placements']}
    assert locations['cup_4'] == 'held' and locations['toy_5'] == 'missing'


def test_empty_episode():
    score = score_episode([], {}, LAYOUT)
    assert score['objects'] == 0 and math.isnan(score['placement_rate'])
