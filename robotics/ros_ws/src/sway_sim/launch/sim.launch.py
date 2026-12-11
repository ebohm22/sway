"""Headless Gazebo Harmonic + Panda (gz_ros2_control) + MoveIt 2 + Sway motion server.

    ros2 launch sway_sim sim.launch.py [camera:=true] [render_engine:=ogre2]
        [rtf:=1.0] [motion_server:=true] [grasp_assist:=false] [gz_verbosity:=1]

Starts, in order: gz sim (server only, no GUI) with a world generated from
config/layout.yaml; robot_state_publisher; the Panda spawned into Gazebo; the
joint_state_broadcaster, panda_arm_controller and panda_hand_controller; the
ROS <-> Gazebo bridge (/clock and the camera topics); move_group with
use_sim_time; and the motion server.
"""

import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, OpaqueFunction,
                            RegisterEventHandler, Shutdown)
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder

from sway_sim.layout import load_layout
from sway_sim.world_sdf import WORLD_NAME, world_sdf

ARGS = {
    'camera': ('true', 'Add the overhead RGB-D camera (needs rendering).'),
    'render_engine': ('ogre2', 'Gazebo render engine for the camera: ogre2 or ogre.'),
    'rtf': ('1.0', 'Target real-time factor; 0 runs as fast as possible (sent as 1000).'),
    'motion_server': ('true', 'Start the Sway motion server.'),
    'move_group': ('true', 'Start MoveIt move_group.'),
    'grasp_assist': ('false', 'Motion server welds grasped objects to the hand (sim only).'),
    'watchdog_timeout': ('0.3', 'Heartbeat watchdog timeout in seconds (armed by the first '
                         'heartbeat).'),
    'layout': ('', 'Layout YAML (default: config/layout.yaml of this package).'),
    'gz_verbosity': ('1', 'gz sim verbosity 0-4.'),
    'run_dir': ('', 'Where to write the generated world and bridge files (default: a temp dir).'),
}


def _arg(context, name: str) -> str:
    return LaunchConfiguration(name).perform(context)


def _launch_setup(context, *args, **kwargs):
    share = get_package_share_directory('sway_sim')
    layout_file = _arg(context, 'layout') or os.path.join(share, 'config', 'layout.yaml')
    layout = load_layout(layout_file)
    camera = _arg(context, 'camera').lower() == 'true'
    render_engine = _arg(context, 'render_engine')
    rtf = float(_arg(context, 'rtf'))
    run_dir = _arg(context, 'run_dir') or tempfile.mkdtemp(prefix='sway_sim_')
    os.makedirs(run_dir, exist_ok=True)

    world_path = os.path.join(run_dir, 'world.sdf')
    with open(world_path, 'w', encoding='utf-8') as handle:
        handle.write(world_sdf(layout, camera=camera, render_engine=render_engine,
                               real_time_factor=rtf))

    bridges = [{
        'ros_topic_name': '/clock', 'gz_topic_name': '/clock',
        'ros_type_name': 'rosgraph_msgs/msg/Clock', 'gz_type_name': 'gz.msgs.Clock',
        'direction': 'GZ_TO_ROS',
    }]
    # Entity services for the episode runner (spawn and remove objects).
    for service, ros_type, gz_req in (('create', 'SpawnEntity', 'EntityFactory'),
                                      ('remove', 'DeleteEntity', 'Entity'),
                                      ('set_pose', 'SetEntityPose', 'Pose')):
        bridges.append({
            'service_name': f'/world/{WORLD_NAME}/{service}',
            'ros_type_name': f'ros_gz_interfaces/srv/{ros_type}',
            'gz_req_type_name': f'gz.msgs.{gz_req}', 'gz_rep_type_name': 'gz.msgs.Boolean'})
    if camera:
        bridges += [
            {'ros_topic_name': '/camera/image_raw', 'gz_topic_name': '/camera/image',
             'ros_type_name': 'sensor_msgs/msg/Image', 'gz_type_name': 'gz.msgs.Image',
             'direction': 'GZ_TO_ROS'},
            {'ros_topic_name': '/camera/depth/image_raw', 'gz_topic_name': '/camera/depth_image',
             'ros_type_name': 'sensor_msgs/msg/Image', 'gz_type_name': 'gz.msgs.Image',
             'direction': 'GZ_TO_ROS'},
            {'ros_topic_name': '/camera/camera_info', 'gz_topic_name': '/camera/camera_info',
             'ros_type_name': 'sensor_msgs/msg/CameraInfo', 'gz_type_name': 'gz.msgs.CameraInfo',
             'direction': 'GZ_TO_ROS'},
            {'ros_topic_name': '/camera/points', 'gz_topic_name': '/camera/points',
             'ros_type_name': 'sensor_msgs/msg/PointCloud2',
             'gz_type_name': 'gz.msgs.PointCloudPacked', 'direction': 'GZ_TO_ROS',
             'lazy': True},
        ]
    bridge_path = os.path.join(run_dir, 'bridge.yaml')
    with open(bridge_path, 'w', encoding='utf-8') as handle:
        yaml.safe_dump(bridges, handle)

    controllers_file = os.path.join(share, 'config', 'ros2_controllers.yaml')
    urdf_file = os.path.join(share, 'urdf', 'panda_gz.urdf.xacro')
    moveit_config = (
        MoveItConfigsBuilder('moveit_resources_panda')
        .robot_description(file_path=urdf_file, mappings={'controllers_file': controllers_file})
        .robot_description_semantic(file_path='config/panda.srdf')
        .trajectory_execution(file_path=os.path.join(share, 'config', 'moveit_controllers.yaml'))
        .planning_scene_monitor(publish_robot_description=False,
                                publish_robot_description_semantic=True)
        .planning_pipelines(pipelines=['ompl'])
        .to_moveit_configs()
    )
    sim_time = {'use_sim_time': True}

    gz_cmd = ['gz', 'sim', '-s', '-r', '-v', _arg(context, 'gz_verbosity')]
    if camera and render_engine == 'ogre2':
        gz_cmd.append('--headless-rendering')
    gz_cmd.append(world_path)
    gazebo = ExecuteProcess(cmd=gz_cmd, name='gazebo', output='screen',
                            sigterm_timeout='5', sigkill_timeout='5', on_exit=Shutdown())

    robot_state_publisher = Node(
        package='robot_state_publisher', executable='robot_state_publisher',
        output='log', parameters=[moveit_config.robot_description, sim_time])

    spawn_robot = Node(
        package='ros_gz_sim', executable='create', output='screen',
        arguments=['-world', WORLD_NAME, '-topic', 'robot_description', '-name', 'panda'])

    controller_spawner = Node(
        package='controller_manager', executable='spawner', output='screen',
        arguments=['joint_state_broadcaster', 'panda_arm_controller', 'panda_hand_controller',
                   '--controller-manager-timeout', '120'])

    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge', output='log',
        parameters=[{'config_file': bridge_path}, sim_time])

    x, y, z = layout.camera_position
    camera_tf = Node(
        package='tf2_ros', executable='static_transform_publisher', output='log',
        arguments=['--x', str(x), '--y', str(y), '--z', str(z), '--roll', '0',
                   '--pitch', '1.5707963', '--yaw', '0',
                   '--frame-id', 'world', '--child-frame-id', 'camera_link'],
        parameters=[sim_time])
    optical_tf = Node(
        package='tf2_ros', executable='static_transform_publisher', output='log',
        arguments=['--roll', '-1.5707963', '--pitch', '0', '--yaw', '-1.5707963',
                   '--frame-id', 'camera_link', '--child-frame-id', 'camera_optical_frame'],
        parameters=[sim_time])

    actions = [
        gazebo, robot_state_publisher, spawn_robot, bridge,
        RegisterEventHandler(OnProcessExit(target_action=spawn_robot,
                                           on_exit=[controller_spawner])),
    ]
    if camera:
        actions += [camera_tf, optical_tf]
    if _arg(context, 'move_group').lower() == 'true':
        actions.append(Node(
            package='moveit_ros_move_group', executable='move_group', output='log',
            parameters=[moveit_config.to_dict(), sim_time],
            arguments=['--ros-args', '--log-level', 'warn']))
    if _arg(context, 'motion_server').lower() == 'true':
        # The motion server needs no simulated time (its timeouts and the
        # watchdog are wall-clock), and a Python node on use_sim_time spends a
        # core on Gazebo's 1 kHz /clock.
        actions.append(Node(
            package='sway_sim', executable='motion_server', output='screen',
            parameters=[{'use_sim_time': False}, {
                'layout_file': layout_file,
                'grasp_assist': _arg(context, 'grasp_assist').lower() == 'true',
                'watchdog_timeout': float(_arg(context, 'watchdog_timeout')),
            }]))
    return actions


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=default, description=doc)
         for name, (default, doc) in ARGS.items()]
        + [OpaqueFunction(function=_launch_setup)])
