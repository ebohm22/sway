"""Developer commands against a running simulation (sim.launch.py).

    ros2 run sway_sim sim_tool spawn --seed 7 [--assist]   spawn episode 7's objects
    ros2 run sway_sim sim_tool poses                       ground-truth objects and locations
    ros2 run sway_sim sim_tool pick cup_0 [--seed 7]       grasp one object, place it in its bin
    ros2 run sway_sim sim_tool clear                       remove all objects
    ros2 run sway_sim sim_tool home                        open the gripper, arm to 'ready'
    ros2 run sway_sim sim_tool nudge box_2 [--dx 1 --dy 0] [--distance 0.05]
    ros2 run sway_sim sim_tool look cup_0 [--height 0.2]   LookCloser above an object
    ros2 run sway_sim sim_tool heartbeat --seconds 5       publish /sway/heartbeat at 10 Hz
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

from .baseline import ObjectState, plan_grasp
from .layout import load_layout
from .objects import category_of
from .scoring import locate
from .sim_world import SimWorld
from .worldgen import generate_episode


def _objects(world: SimWorld):
    return {name: pose for name, pose in world.poses().items() if category_of(name)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Sway simulation developer tool')
    sub = parser.add_subparsers(dest='command', required=True)
    spawn = sub.add_parser('spawn')
    spawn.add_argument('--seed', type=int, required=True)
    spawn.add_argument('--assist', action='store_true')
    sub.add_parser('poses')
    sub.add_parser('clear')
    sub.add_parser('home')
    pick = sub.add_parser('pick')
    pick.add_argument('name')
    pick.add_argument('--seed', type=int, help='episode seed, for the object scale')
    nudge = sub.add_parser('nudge')
    nudge.add_argument('name')
    nudge.add_argument('--dx', type=float, default=0.0)
    nudge.add_argument('--dy', type=float, default=0.0)
    nudge.add_argument('--distance', type=float, default=0.05)
    look = sub.add_parser('look')
    look.add_argument('name')
    look.add_argument('--height', type=float, default=0.2)
    heartbeat = sub.add_parser('heartbeat')
    heartbeat.add_argument('--seconds', type=float, default=5.0)
    args = parser.parse_args(argv)

    from .ros_clients import ArmTools, MotionClient, RosContext

    layout = load_layout()
    ros = RosContext('sim_tool')
    world = SimWorld(ros)
    try:
        world.wait_ready()
        return _run(args, layout, ros, world, ArmTools, MotionClient)
    finally:
        world.close()
        ros.shutdown()


def _run(args, layout, ros, world, ArmTools, MotionClient) -> int:
    if args.command == 'spawn':
        spec = generate_episode(args.seed, layout)
        for obj in spec.objects:
            ok = world.spawn_object(obj.name, obj.category, obj.x, obj.y, obj.yaw, obj.scale,
                                    assist=args.assist)
            print(f'{obj.name}: {"spawned" if ok else "FAILED"}')
        world.wait_present([o.name for o in spec.objects])
        if args.assist:
            time.sleep(1.0)
            for obj in spec.objects:
                world.assist(obj.name, 'detach')
        print(json.dumps(spec.to_dict(), indent=1))
        return 0
    if args.command == 'poses':
        time.sleep(0.5)
        for name, pose in sorted(_objects(world).items()):
            state = ObjectState(name, category_of(name), 1.0, pose.position, pose.orientation)
            print(f'{name:10s} pos=({pose.position[0]:.3f}, {pose.position[1]:.3f}, '
                  f'{pose.position[2]:.3f}) yaw={state.yaw:+.2f} upright={state.upright} '
                  f'-> {locate(state.center, layout)}')
        return 0
    if args.command == 'clear':
        names = list(_objects(world))
        for name in names:
            world.remove_model(name)
        print(f'removed {len(names)} objects; gone: {world.wait_removed(names)}')
        return 0
    if args.command == 'home':
        arm = ArmTools(ros)
        arm.wait_ready()
        print('gripper open:', arm.open_gripper(), 'arm ready:', arm.move_joints())
    elif args.command == 'heartbeat':
        from std_msgs.msg import Empty

        publisher = ros.node.create_publisher(Empty, '/sway/heartbeat', 10)
        end = time.monotonic() + args.seconds
        while time.monotonic() < end:
            publisher.publish(Empty())
            time.sleep(0.1)
        print('heartbeat stopped')
    elif args.command in ('nudge', 'look'):
        motion = MotionClient(ros, clock=world.sim_time)
        motion.wait_ready()
        pose = _objects(world)[args.name]
        state = ObjectState(args.name, category_of(args.name), 1.0, pose.position,
                            pose.orientation)
        x, y, z = state.center
        if args.command == 'look':
            print('look_closer', motion.look_closer(x, y, z, args.height))
        else:
            from .objects import scaled

            radius = scaled(state.category).radius
            print('nudge', motion.nudge(x, y, z, args.dx, args.dy, args.distance, radius))
            time.sleep(1.0)
            after = world.poses([args.name])[args.name].position
            print(f'moved {math.dist(pose.position[:2], after[:2]):.3f} m in the plane: '
                  f'({pose.position[0]:.3f}, {pose.position[1]:.3f}) -> '
                  f'({after[0]:.3f}, {after[1]:.3f})')
    elif args.command == 'pick':
        motion = MotionClient(ros, clock=world.sim_time)
        motion.wait_ready()
        scale = 1.0
        if args.seed is not None:
            spec = generate_episode(args.seed, layout)
            scale = {o.name: o.scale for o in spec.objects}[args.name]
        poses = _objects(world)
        pose = poses[args.name]
        obj = ObjectState(args.name, category_of(args.name), scale, pose.position,
                          pose.orientation)
        others = [ObjectState(n, category_of(n), 1.0, p.position, p.orientation).center[:2]
                  for n, p in poses.items() if n != args.name]
        plan = plan_grasp(obj, others)
        print('plan', plan)
        grasp = motion.grasp(args.name, plan.x, plan.y, plan.z, plan.yaw, plan.width)
        print('grasp', grasp)
        if grasp['success']:
            b = layout.bins[obj.category]
            print('place', motion.place(b.x, b.y, b.z))
            time.sleep(1.0)
            pose = world.poses([args.name]).get(args.name)
            if pose:
                state = ObjectState(args.name, obj.category, scale, pose.position,
                                    pose.orientation)
                print('landed in', locate(state.center, layout))
    return 0


if __name__ == '__main__':
    sys.exit(main())
