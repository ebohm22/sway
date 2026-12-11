import xml.etree.ElementTree as ET

import pytest

from sway_sim import geometry
from sway_sim.layout import load_layout
from sway_sim.objects import CATEGORIES, category_of, object_sdf, scaled

LAYOUT = load_layout()
SCALES = (LAYOUT.scale[0], 1.0, LAYOUT.scale[1])


@pytest.mark.parametrize('category', CATEGORIES)
@pytest.mark.parametrize('scale', SCALES)
def test_upright_grasp_clears_hand_and_table(category, scale):
    shape = scaled(category, scale)
    # The hand housing must stay above the object's top...
    assert shape.grasp_height + geometry.HOUSING_CLEARANCE >= shape.height + 0.003
    # ...and the fingertips above the table.
    assert shape.grasp_height - geometry.PAD_HALF_LENGTH >= 0.008
    # The object fits between the open fingers with some clearance.
    assert shape.grasp_width + 0.01 <= geometry.MAX_OPENING


@pytest.mark.parametrize('category', CATEGORIES)
def test_pads_grip_the_body(category):
    # The finger pads (grasp centre +- 9 mm) must lie on the first part (the body).
    shape = scaled(category, 1.0)
    body = shape.parts[0]
    top = body.pose[2] + (body.dims[2] / 2 if body.kind == 'box' else body.dims[1] / 2)
    assert shape.grasp_height + geometry.PAD_HALF_LENGTH <= top


def test_open_fingers_clear_neighbours():
    # Fingers opened for the widest object must not reach a neighbour at the
    # minimum spacing (neighbour radius = the largest bounding radius).
    widest = max(scaled(c, LAYOUT.scale[1]).grasp_width for c in CATEGORIES)
    reach = geometry.opening_for_width(widest, 0.016) / 2 + geometry.FINGER_THICKNESS
    largest_radius = max(scaled(c, LAYOUT.scale[1]).radius for c in CATEGORIES
                         if c != 'cup')  # a cup's handle points along the fingers only by chance
    assert reach + largest_radius <= LAYOUT.min_spacing + 0.02


@pytest.mark.parametrize('category', CATEGORIES)
def test_sdf_is_well_formed(category):
    sdf = object_sdf(f'{category}_3', category, 0.5, -0.1, 0.7, 1.05)
    root = ET.fromstring(sdf)
    model = root.find('model')
    assert model.get('name') == f'{category}_3'
    link = model.find('link')
    assert float(link.find('inertial/mass').text) > 0
    assert len(link.findall('collision')) == len(scaled(category).parts)
    assert len(link.findall('visual')) == len(scaled(category).parts)
    assert model.find('plugin') is None


def test_sdf_with_grasp_assist():
    sdf = object_sdf('cup_1', 'cup', 0.5, 0.0, 0.0, assist_topic_prefix='/sway_sim/assist/cup_1')
    plugin = ET.fromstring(sdf).find('model/plugin')
    assert plugin.get('name') == 'gz::sim::systems::DetachableJoint'
    assert plugin.find('attach_topic').text == '/sway_sim/assist/cup_1/attach'
    assert plugin.find('child_model').text == 'panda'


def test_scaling():
    small, big = scaled('box', 0.9), scaled('box', 1.1)
    assert big.grasp_width / small.grasp_width == pytest.approx(1.1 / 0.9)
    assert big.mass / small.mass == pytest.approx((1.1 / 0.9) ** 3)


def test_category_of():
    assert category_of('cup_0') == 'cup'
    assert category_of('bottle_12') == 'bottle'
    assert category_of('panda') is None
    assert category_of('bin_cup') is None
    assert category_of('cup_x') is None
