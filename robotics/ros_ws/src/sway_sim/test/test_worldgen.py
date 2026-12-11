import math

import pytest

from sway_sim.layout import load_layout
from sway_sim.objects import CATEGORIES
from sway_sim.worldgen import episode_seeds, generate_episode

LAYOUT = load_layout()


def test_same_seed_same_episode():
    assert generate_episode(42, LAYOUT) == generate_episode(42, LAYOUT)
    assert generate_episode(42, LAYOUT).to_dict() == generate_episode(42, LAYOUT).to_dict()


def test_known_episode_is_stable():
    # Pins the generator: if this changes, recorded seeds no longer regenerate
    # the episodes they were run with.
    spec = generate_episode(1, LAYOUT)
    assert [(o.name, o.category) for o in spec.objects] == [
        ('cup_0', 'cup'), ('bottle_1', 'bottle'), ('cup_2', 'cup'), ('toy_3', 'toy')]
    first = spec.objects[0]
    assert (first.x, first.y, first.yaw, first.scale) == (0.57307, -0.0111, -2.51327, 1.0259)


def test_different_seeds_differ():
    specs = {generate_episode(seed, LAYOUT).to_dict().__repr__() for seed in range(20)}
    assert len(specs) == 20


@pytest.mark.parametrize('seed', range(300))
def test_episode_respects_layout(seed):
    spec = generate_episode(seed, LAYOUT)
    lo, hi = LAYOUT.count
    assert lo <= len(spec.objects) <= hi
    names = [o.name for o in spec.objects]
    assert len(set(names)) == len(names)
    for index, obj in enumerate(spec.objects):
        assert obj.category in CATEGORIES
        assert obj.name == f'{obj.category}_{index}'
        assert LAYOUT.area_x[0] <= obj.x <= LAYOUT.area_x[1]
        assert LAYOUT.area_y[0] <= obj.y <= LAYOUT.area_y[1]
        assert -math.pi <= obj.yaw <= math.pi
        assert LAYOUT.scale[0] <= obj.scale <= LAYOUT.scale[1]
    for i, a in enumerate(spec.objects):
        for b in spec.objects[i + 1:]:
            # Positions are rounded to 1e-5 m after sampling.
            assert math.hypot(a.x - b.x, a.y - b.y) >= LAYOUT.min_spacing - 2e-5


def test_counts_and_categories_cover_the_range():
    specs = [generate_episode(seed, LAYOUT) for seed in range(400)]
    counts = {len(s.objects) for s in specs}
    assert counts == set(range(LAYOUT.count[0], LAYOUT.count[1] + 1))
    categories = {o.category for s in specs for o in s.objects}
    assert categories == set(CATEGORIES)


def test_episode_seeds():
    assert episode_seeds(10, 3) == [10, 11, 12]
    assert episode_seeds(0, 0) == []
