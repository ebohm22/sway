import math
import xml.etree.ElementTree as ET

import pytest

from sway_sim.baseline import ObjectState, pick_order, plan_grasp
from sway_sim.layout import BIN_NAMES, layout_from_dict, load_layout
from sway_sim.stats import cluster_bootstrap_interval, wilson_interval
from sway_sim.world_sdf import FAST_RTF, WORLD_NAME, world_sdf

LAYOUT = load_layout()
UPRIGHT = (0.0, 0.0, 0.0, 1.0)


# ------------------------------------------------------------------ stats
def test_wilson_known_values():
    lo, hi = wilson_interval(8, 10)
    assert (round(lo, 4), round(hi, 4)) == (0.4902, 0.9433)
    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and hi == pytest.approx(0.1611, abs=1e-4)
    lo, hi = wilson_interval(50, 50)
    assert hi == 1.0 and lo == pytest.approx(0.9287, abs=1e-4)
    assert all(math.isnan(v) for v in wilson_interval(0, 0))
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


def test_bootstrap_is_deterministic_and_brackets_the_rate():
    episodes = [(3, 4), (5, 5), (2, 3), (6, 8), (4, 4), (7, 7)]
    first = cluster_bootstrap_interval(episodes, seed=1)
    assert first == cluster_bootstrap_interval(episodes, seed=1)
    rate = sum(c for c, _ in episodes) / sum(t for _, t in episodes)
    assert first[0] <= rate <= first[1]
    assert cluster_bootstrap_interval([(5, 5)] * 3) == (1.0, 1.0)


# ----------------------------------------------------------------- layout
def test_layout_has_all_bins_in_reach():
    assert set(LAYOUT.bins) == set(BIN_NAMES)
    for b in LAYOUT.bins.values():
        assert 0.3 <= math.hypot(b.x, b.y) <= 0.75


def test_bins_do_not_overlap_each_other_or_the_object_area():
    half = LAYOUT.bin_inner[0] / 2 + LAYOUT.bin_wall_thickness
    bins = list(LAYOUT.bins.values())
    for i, a in enumerate(bins):
        for b in bins[i + 1:]:
            assert abs(a.x - b.x) > 2 * half or abs(a.y - b.y) > 2 * half
        # Keep objects (radius <= 0.05) out of the bins' footprints.
        assert (a.x + half < LAYOUT.area_x[0] - 0.05 or a.x - half > LAYOUT.area_x[1] + 0.05
                or a.y + half < LAYOUT.area_y[0] - 0.05 or a.y - half > LAYOUT.area_y[1] + 0.05)


def test_layout_validation():
    raw = {
        'bins': {name: {'x': 0.1, 'y': 0.1, 'z': 0.1} for name in BIN_NAMES},
        'bin_geometry': {'inner_size': [0.1, 0.1], 'wall_height': 0.05,
                         'wall_thickness': 0.01, 'floor_thickness': 0.005},
        'object_area': {'x': [0.3, 0.6], 'y': [-0.2, 0.2], 'min_spacing': 0.1,
                        'count': [3, 8], 'scale': [0.9, 1.1]},
        'table': {'center': [0.3, 0.0], 'size': [1.0, 1.0], 'thickness': 0.04, 'height': 0.7},
        'camera': {'position': [0.3, 0.0, 1.0], 'horizontal_fov': 1.0, 'width': 64,
                   'height': 48, 'update_rate': 5, 'near': 0.1, 'far': 2.0},
    }
    assert layout_from_dict(raw).count == (3, 8)
    raw['object_area']['count'] = [5, 2]
    with pytest.raises(ValueError):
        layout_from_dict(raw)


# ------------------------------------------------------------------ world
@pytest.mark.parametrize('camera', [True, False])
def test_world_sdf(camera):
    root = ET.fromstring(world_sdf(LAYOUT, camera=camera, real_time_factor=0.0))
    world = root.find('world')
    assert world.get('name') == WORLD_NAME
    models = {m.get('name'): m for m in world.findall('model')}
    for name, b in LAYOUT.bins.items():
        pose = [float(v) for v in models[f'bin_{name}'].find('pose').text.split()]
        assert pose[:2] == pytest.approx([b.x, b.y], abs=1e-4)
    assert ('overhead_camera' in models) == camera
    plugins = [p.get('filename') for p in world.findall('plugin')]
    assert ('gz-sim-sensors-system' in plugins) == camera
    # gz-sim ignores a factor <= 0, so "as fast as possible" becomes a large target.
    assert float(world.find('physics/real_time_factor').text) == FAST_RTF


# --------------------------------------------------------------- baseline
def test_pick_order_tallest_first_then_nearest():
    objects = [ObjectState('box_0', 'box', 1.0, (0.4, 0.0, 0.0), UPRIGHT),
               ObjectState('bottle_1', 'bottle', 1.0, (0.6, 0.0, 0.0), UPRIGHT),
               ObjectState('cup_2', 'cup', 1.0, (0.62, 0.1, 0.0), UPRIGHT),
               ObjectState('cup_3', 'cup', 1.0, (0.40, 0.1, 0.0), UPRIGHT)]
    assert [o.name for o in pick_order(objects)] == ['bottle_1', 'cup_3', 'cup_2', 'box_0']


def test_plan_grasp_fixed_axis_objects_follow_the_object_yaw():
    for category in ('box', 'cup'):
        yaw = 0.7
        q = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
        plan = plan_grasp(ObjectState(f'{category}_0', category, 1.0, (0.5, 0.0, 0.0), q),
                          [(0.6, 0.1)])
        assert plan.yaw == pytest.approx(yaw)
        assert (plan.x, plan.y) == (0.5, 0.0)


def test_plan_grasp_round_object_turns_away_from_neighbour():
    # Neighbour straight along +y: the housing's long (closing) axis must be along x.
    plan = plan_grasp(ObjectState('bottle_0', 'bottle', 1.0, (0.5, 0.0, 0.0), UPRIGHT),
                      [(0.5, 0.12)])
    closing = (-math.sin(plan.yaw), math.cos(plan.yaw))  # y axis of Rz(yaw)
    assert abs(closing[1]) == pytest.approx(0.0, abs=1e-9)


def test_plan_grasp_toppled_object_closes_across_its_body():
    # Bottle lying along +x (its local z rotated onto world x).
    q = (0.0, math.sin(math.pi / 4), 0.0, math.cos(math.pi / 4))
    obj = ObjectState('bottle_0', 'bottle', 1.0, (0.45, 0.0, 0.022), q)
    assert not obj.upright
    plan = plan_grasp(obj, [])
    closing = (-math.sin(plan.yaw), math.cos(plan.yaw))
    assert abs(closing[0]) == pytest.approx(0.0, abs=1e-9)   # across the x-aligned body
    assert plan.x == pytest.approx(0.45 + 0.055)


def test_release_slots_keep_objects_inside_the_bin():
    from sway_sim.baseline import RELEASE_SLOTS, release_point
    from sway_sim.objects import CATEGORIES, scaled

    largest = max(scaled(c, LAYOUT.scale[1]).radius for c in CATEGORIES)
    for category in CATEGORIES:
        b = LAYOUT.bins[category]
        for placed_before in range(2 * len(RELEASE_SLOTS)):
            x, y, z = release_point(LAYOUT, category, placed_before)
            assert abs(x - b.x) + largest <= LAYOUT.bin_inner[0] / 2
            assert abs(y - b.y) + largest <= LAYOUT.bin_inner[1] / 2
            assert z == b.z
        assert release_point(LAYOUT, category, 3, slots=False) == (b.x, b.y, b.z)
