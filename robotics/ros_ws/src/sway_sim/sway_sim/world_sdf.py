"""Generate the Gazebo world (table, bins, overhead RGB-D camera) from the layout.

The robot and the objects are not part of the world file: the launch file spawns
the robot and the episode runner spawns and removes objects.
"""

from __future__ import annotations

import math

from .layout import Layout

WORLD_NAME = 'sway_pick_place'
# gz-sim ignores a real-time factor <= 0; "as fast as possible" is sent as this.
FAST_RTF = 1000.0

BIN_COLORS = {
    'cup': (0.90, 0.60, 0.58),
    'box': (0.58, 0.66, 0.90),
    'bottle': (0.58, 0.82, 0.60),
    'toy': (0.95, 0.88, 0.55),
    'review': (0.75, 0.75, 0.75),
}


def _box(name: str, size, pose, color, collide: bool = True) -> str:
    sx, sy, sz = size
    x, y, z = pose
    r, g, b = color
    geometry = f'<geometry><box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box></geometry>'
    collision = (f'<collision name="{name}_collision"><pose>{x:.4f} {y:.4f} {z:.4f} 0 0 0</pose>'
                 f'{geometry}</collision>') if collide else ''
    return (
        collision +
        f'<visual name="{name}_visual"><pose>{x:.4f} {y:.4f} {z:.4f} 0 0 0</pose>{geometry}'
        f'<material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse>'
        '<specular>0.1 0.1 0.1 1</specular></material></visual>')


def bin_model(layout: Layout, name: str) -> str:
    """Open-top bin: a thin floor and four walls, static."""
    b = layout.bins[name]
    ix, iy = layout.bin_inner
    t = layout.bin_wall_thickness
    h = layout.bin_wall_height
    f = layout.bin_floor_thickness
    color = BIN_COLORS[name]
    parts = [
        _box('floor', (ix + 2 * t, iy + 2 * t, f), (0, 0, f / 2), color),
        _box('wall_px', (t, iy + 2 * t, h), (ix / 2 + t / 2, 0, h / 2), color),
        _box('wall_nx', (t, iy + 2 * t, h), (-ix / 2 - t / 2, 0, h / 2), color),
        _box('wall_py', (ix, t, h), (0, iy / 2 + t / 2, h / 2), color),
        _box('wall_ny', (ix, t, h), (0, -iy / 2 - t / 2, h / 2), color),
    ]
    return (f'<model name="bin_{name}"><static>true</static>'
            f'<pose>{b.x:.4f} {b.y:.4f} 0 0 0 0</pose><link name="link">'
            + ''.join(parts) + '</link></model>')


def table_model(layout: Layout) -> str:
    cx, cy = layout.table_center
    sx, sy = layout.table_size
    t = layout.table_thickness
    h = layout.table_height
    wood = (0.62, 0.50, 0.38)
    leg = 0.05
    parts = [_box('top', (sx, sy, t), (0, 0, -t / 2), wood)]
    for i, (lx, ly) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        parts.append(_box(
            f'leg{i}', (leg, leg, h - t),
            (lx * (sx / 2 - leg), ly * (sy / 2 - leg), -t - (h - t) / 2), wood))
    return (f'<model name="table"><static>true</static><pose>{cx:.4f} {cy:.4f} 0 0 0 0</pose>'
            '<link name="link">' + ''.join(parts) + '</link></model>')


def camera_model(layout: Layout) -> str:
    """Static overhead RGB-D camera looking straight down (pitch +90 degrees).

    Gazebo publishes camera/image, camera/depth_image, camera/points and
    camera/camera_info; the launch file bridges them to ROS.
    """
    x, y, z = layout.camera_position
    return f"""
    <model name="overhead_camera">
      <static>true</static>
      <pose>{x:.4f} {y:.4f} {z:.4f} 0 {math.pi / 2:.6f} 0</pose>
      <link name="link">
        <sensor name="rgbd" type="rgbd_camera">
          <always_on>true</always_on>
          <update_rate>{layout.camera_rate}</update_rate>
          <topic>camera</topic>
          <gz_frame_id>camera_optical_frame</gz_frame_id>
          <camera>
            <horizontal_fov>{layout.camera_hfov}</horizontal_fov>
            <image>
              <width>{layout.camera_width}</width>
              <height>{layout.camera_height}</height>
              <format>R8G8B8</format>
            </image>
            <clip><near>{layout.camera_near}</near><far>{layout.camera_far}</far></clip>
            <depth_camera><clip><near>{layout.camera_near}</near><far>{layout.camera_far}</far></clip></depth_camera>
          </camera>
        </sensor>
      </link>
    </model>"""


def world_sdf(layout: Layout, *, camera: bool = True, render_engine: str = 'ogre2',
              real_time_factor: float = 1.0, step_size: float = 0.001) -> str:
    """Complete world SDF. real_time_factor <= 0 runs as fast as possible (FAST_RTF)."""
    if real_time_factor <= 0:
        real_time_factor = FAST_RTF
    floor_z = -layout.table_height
    sensors = (f'<plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">'
               f'<render_engine>{render_engine}</render_engine></plugin>') if camera else ''
    bins = ''.join(bin_model(layout, name) for name in layout.bins)
    return f"""<?xml version="1.0"?>
<sdf version="1.10">
  <world name="{WORLD_NAME}">
    <physics name="default" type="dart">
      <max_step_size>{step_size}</max_step_size>
      <real_time_factor>{real_time_factor}</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    {sensors}
    <gravity>0 0 -9.81</gravity>
    <scene>
      <ambient>0.6 0.6 0.6 1</ambient>
      <background>0.8 0.85 0.9 1</background>
      <shadows>false</shadows>
    </scene>
    <light type="directional" name="sun">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 3 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.3 0.2 -1.0</direction>
    </light>
    <model name="floor">
      <static>true</static>
      <pose>0 0 {floor_z:.4f} 0 0 0</pose>
      <link name="link">
        <collision name="collision"><geometry><plane><normal>0 0 1</normal><size>10 10</size></plane></geometry></collision>
        <visual name="visual"><geometry><plane><normal>0 0 1</normal><size>10 10</size></plane></geometry>
          <material><ambient>0.35 0.35 0.35 1</ambient><diffuse>0.35 0.35 0.35 1</diffuse></material></visual>
      </link>
    </model>
    {table_model(layout)}
    {bins}
    {camera_model(layout) if camera else ''}
  </world>
</sdf>
"""
