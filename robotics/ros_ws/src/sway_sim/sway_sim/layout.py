"""World layout: bins, object area, table and camera, loaded from config/layout.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

BIN_NAMES = ('cup', 'box', 'bottle', 'toy', 'review')


@dataclass(frozen=True)
class Bin:
    name: str
    x: float
    y: float
    z: float  # release height of the grasp centre


@dataclass(frozen=True)
class Layout:
    frame: str
    bins: dict[str, Bin]
    bin_inner: tuple[float, float]
    bin_wall_height: float
    bin_wall_thickness: float
    bin_floor_thickness: float
    area_x: tuple[float, float]
    area_y: tuple[float, float]
    min_spacing: float
    count: tuple[int, int]
    scale: tuple[float, float]
    table_center: tuple[float, float]
    table_size: tuple[float, float]
    table_thickness: float
    table_height: float
    camera_position: tuple[float, float, float]
    camera_hfov: float
    camera_width: int
    camera_height: int
    camera_rate: float
    camera_near: float
    camera_far: float

    @property
    def area_center(self) -> tuple[float, float]:
        return (sum(self.area_x) / 2.0, sum(self.area_y) / 2.0)


def default_layout_path() -> Path:
    """config/layout.yaml from the installed package, else from the source tree."""
    try:
        from ament_index_python.packages import get_package_share_directory

        path = Path(get_package_share_directory('sway_sim')) / 'config' / 'layout.yaml'
        if path.is_file():
            return path
    except Exception:  # noqa: BLE001 - not installed / no ROS environment
        pass
    return Path(__file__).resolve().parent.parent / 'config' / 'layout.yaml'


def _pair(values, kind=float) -> tuple:
    if len(values) != 2:
        raise ValueError(f'expected two values, got {values!r}')
    return (kind(values[0]), kind(values[1]))


def load_layout(path: str | os.PathLike | None = None) -> Layout:
    path = Path(path) if path else default_layout_path()
    with open(path, encoding='utf-8') as handle:
        raw = yaml.safe_load(handle)
    return layout_from_dict(raw)


def layout_from_dict(raw: dict) -> Layout:
    bins = {}
    for name in BIN_NAMES:
        entry = raw['bins'][name]
        bins[name] = Bin(name, float(entry['x']), float(entry['y']), float(entry['z']))
    extra = set(raw['bins']) - set(BIN_NAMES)
    if extra:
        raise ValueError(f'unknown bins in layout: {sorted(extra)}')
    geometry = raw['bin_geometry']
    area = raw['object_area']
    table = raw['table']
    camera = raw['camera']
    layout = Layout(
        frame=str(raw.get('frame', 'panda_link0')),
        bins=bins,
        bin_inner=_pair(geometry['inner_size']),
        bin_wall_height=float(geometry['wall_height']),
        bin_wall_thickness=float(geometry['wall_thickness']),
        bin_floor_thickness=float(geometry['floor_thickness']),
        area_x=_pair(area['x']),
        area_y=_pair(area['y']),
        min_spacing=float(area['min_spacing']),
        count=_pair(area['count'], int),
        scale=_pair(area['scale']),
        table_center=_pair(table['center']),
        table_size=_pair(table['size']),
        table_thickness=float(table['thickness']),
        table_height=float(table['height']),
        camera_position=tuple(float(v) for v in camera['position']),
        camera_hfov=float(camera['horizontal_fov']),
        camera_width=int(camera['width']),
        camera_height=int(camera['height']),
        camera_rate=float(camera['update_rate']),
        camera_near=float(camera['near']),
        camera_far=float(camera['far']),
    )
    _validate(layout)
    return layout


def _validate(layout: Layout) -> None:
    lo, hi = layout.count
    if not 1 <= lo <= hi:
        raise ValueError(f'invalid object count range {layout.count}')
    for axis in (layout.area_x, layout.area_y, layout.scale):
        if axis[0] > axis[1]:
            raise ValueError(f'invalid range {axis}')
    if layout.min_spacing <= 0:
        raise ValueError('min_spacing must be positive')
