"""Randomized episodes, reproducible from a single integer seed.

An episode is fully determined by its seed: `generate_episode(seed, layout)`
returns the same objects, categories, poses and sizes every time, on every
machine (random.Random with an integer seed is platform independent).
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass

from .layout import Layout
from .objects import CATEGORIES

MAX_RESTARTS = 200
MAX_TRIES_PER_OBJECT = 500


@dataclass(frozen=True)
class ObjectSpec:
    name: str       # '<category>_<index>', unique within the episode
    category: str
    x: float
    y: float
    yaw: float      # radians, in [-pi, pi)
    scale: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class EpisodeSpec:
    seed: int
    objects: tuple[ObjectSpec, ...]

    def to_dict(self) -> dict:
        return {'seed': self.seed, 'objects': [o.to_dict() for o in self.objects]}


def episode_seeds(base_seed: int, episodes: int) -> list[int]:
    """Seeds of a run: base_seed, base_seed + 1, ..."""
    return [base_seed + i for i in range(episodes)]


def generate_episode(seed: int, layout: Layout) -> EpisodeSpec:
    rng = random.Random(seed)
    lo, hi = layout.count
    count = rng.randint(lo, hi)
    categories = [rng.choice(CATEGORIES) for _ in range(count)]
    positions = _sample_positions(rng, count, layout)
    objects = []
    for index, (category, (x, y)) in enumerate(zip(categories, positions)):
        yaw = rng.uniform(-math.pi, math.pi)
        scale = rng.uniform(*layout.scale)
        objects.append(ObjectSpec(
            name=f'{category}_{index}', category=category,
            x=round(x, 5), y=round(y, 5), yaw=round(yaw, 5), scale=round(scale, 4)))
    return EpisodeSpec(seed=seed, objects=tuple(objects))


def _sample_positions(rng: random.Random, count: int, layout: Layout) -> list[tuple[float, float]]:
    """Uniform positions in the object area with a minimum centre spacing.

    Sequential rejection sampling; restarts from scratch if an object cannot be
    placed, so the result depends only on the rng state.
    """
    (x0, x1), (y0, y1) = layout.area_x, layout.area_y
    spacing2 = layout.min_spacing ** 2
    for _ in range(MAX_RESTARTS):
        placed: list[tuple[float, float]] = []
        for _ in range(count):
            for _ in range(MAX_TRIES_PER_OBJECT):
                x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
                if all((x - px) ** 2 + (y - py) ** 2 >= spacing2 for px, py in placed):
                    placed.append((x, y))
                    break
            else:
                break
        if len(placed) == count:
            return placed
    raise RuntimeError(
        f'cannot place {count} objects {layout.min_spacing} m apart in the object area')
