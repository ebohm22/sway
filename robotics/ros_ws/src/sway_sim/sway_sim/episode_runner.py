"""Run randomized pick-and-place episodes with the scripted baseline and score them.

    ros2 run sway_sim run_episodes --episodes 20 --seed 1
        [--timeout 180] [--rtf 1.0] [--grasp-assist] [--out /workspace/artifacts/baseline]
    ros2 run sway_sim run_episodes --episode-seed 17      # regenerate one episode

Needs a running simulation: ros2 launch sway_sim sim.launch.py (with
grasp_assist:=true when --grasp-assist is used).

Episode i of a run uses seed (--seed + i); the seed alone regenerates the
episode's objects, categories, poses and sizes. For each episode the runner
removes the previous objects, opens the gripper and moves the arm to 'ready',
spawns the objects, lets them settle for 1 s, runs the baseline until the table
is clear, the baseline gives up, or `--timeout` seconds of simulated time have
passed (then the arm is held), lets everything settle for 1 s, and scores the
final ground-truth positions. Each episode is written to
<out>/<run>/episode_<seed>.json and the run summary to <out>/<run>/summary.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import statistics
import sys
import threading
import time
from pathlib import Path

from . import geometry
from .baseline import ScriptedBaseline
from .layout import load_layout
from .objects import category_of
from .ros_clients import READY, ArmTools, MotionClient, RosContext
from .scoring import object_center, score_episode
from .sim_world import SimWorld
from .stats import cluster_bootstrap_interval, wilson_interval
from .worldgen import episode_seeds, generate_episode

SETTLE = 1.0          # s of simulated time before starting and before scoring
HELD_RADIUS = 0.06    # m; an object this close to the grasp centre of a closed gripper is held


def log(text: str) -> None:
    print(text, flush=True)


class Runner:
    def __init__(self, args):
        self.args = args
        self.layout = load_layout(args.layout or None)
        if args.min_spacing is not None:
            self.layout = dataclasses.replace(self.layout, min_spacing=args.min_spacing)
        self.ros = RosContext('episode_runner')
        self.world = SimWorld(self.ros)
        self.motion = MotionClient(self.ros, timeout=args.action_timeout,
                                   clock=self.world.sim_time)
        self.arm = ArmTools(self.ros)

    def wait_ready(self) -> None:
        self.world.wait_ready()
        self.motion.wait_ready()
        self.arm.wait_ready()

    # --------------------------------------------------------------- helpers
    def clear_objects(self) -> None:
        names = [n for n in self.world.poses() if category_of(n)]
        for name in names:
            self.world.remove_model(name)
        if names and not self.world.wait_removed(names):
            raise RuntimeError(f'could not remove objects {names}')

    def reset_arm(self) -> None:
        self.arm.open_gripper()
        for _ in range(3):
            if self.arm.move_joints(READY):
                return
            time.sleep(1.0)
        raise RuntimeError('could not move the arm to the ready state')

    def spawn(self, spec) -> None:
        for obj in spec.objects:
            if not self.world.spawn_object(obj.name, obj.category, obj.x, obj.y, obj.yaw,
                                           obj.scale, assist=self.args.grasp_assist):
                raise RuntimeError(f'could not spawn {obj.name}')
        names = [o.name for o in spec.objects]
        if not self.world.wait_present(names):
            raise RuntimeError('spawned objects did not appear')
        if self.args.grasp_assist:
            # The DetachableJoint welds each object to the hand as soon as it
            # finds the robot; release them onto the table.
            self.world.wait_sim(0.2)
            for name in names:
                self.world.assist(name, 'detach')

    def centers(self, spec) -> dict:
        poses = self.world.poses([o.name for o in spec.objects])
        return {o.name: object_center(o.category, o.scale, poses[o.name].position,
                                      poses[o.name].orientation)
                for o in spec.objects if o.name in poses}

    def held_objects(self, centers: dict) -> list[str]:
        if self.arm.finger_gap() <= 0.01:
            return []
        joints = [self.arm._joints.get(f'panda_joint{i}', 0.0) for i in range(1, 8)]
        tcp, _, _ = geometry.tcp_fk(joints)
        near = [(math.dist(tcp, c), n) for n, c in centers.items()]
        near = [item for item in near if item[0] <= HELD_RADIUS]
        return [min(near)[1]] if near else []

    # --------------------------------------------------------------- episode
    def run_episode(self, seed: int) -> dict:
        spec = generate_episode(seed, self.layout)
        self.reset_arm()
        self.clear_objects()
        self.spawn(spec)
        self.world.wait_sim(SETTLE)
        initial = self.centers(spec)

        scales = {o.name: o.scale for o in spec.objects}
        baseline = ScriptedBaseline(self.motion, self.world, self.layout, scales,
                                    max_attempts=self.args.max_attempts,
                                    release_slots=not self.args.no_release_slots, log=log)
        sim0, wall0 = self.world.sim_time(), time.monotonic()
        deadline = sim0 + self.args.timeout
        report_box = {}
        worker = threading.Thread(target=lambda: report_box.update(report=baseline.run(deadline)),
                                  daemon=True)
        worker.start()
        timed_out = False
        while worker.is_alive():
            if self.world.sim_time() >= deadline:
                timed_out = True
                baseline.stop.set()
                self.motion.hold('episode timeout')
                break
            time.sleep(0.05)
        worker.join(timeout=60.0)
        sim1, wall1 = self.world.sim_time(), time.monotonic()
        self.world.wait_sim(SETTLE)

        final = self.centers(spec)
        held = self.held_objects(final)
        score = score_episode([(o.name, o.category) for o in spec.objects], final, self.layout,
                              held=held)
        report = report_box.get('report')
        attempts = report.attempts if report else []
        return {
            'seed': seed,
            'spec': spec.to_dict(),
            'config': {'timeout': self.args.timeout, 'grasp_assist': self.args.grasp_assist,
                       'target_rtf': self.args.rtf, 'max_attempts': self.args.max_attempts,
                       'min_spacing': self.layout.min_spacing,
                       'release_slots': not self.args.no_release_slots},
            'timing': {
                'sim_seconds': round(sim1 - sim0, 2),
                'wall_seconds': round(wall1 - wall0, 2),
                'rtf': round((sim1 - sim0) / max(wall1 - wall0, 1e-6), 3),
                'timed_out': timed_out,
            },
            'baseline': {
                'stopped': 'timeout' if timed_out else (report.stopped if report else 'crashed'),
                'skipped': report.skipped if report else [],
                'attempts': attempts,
            },
            'initial_centers': {n: [round(v, 4) for v in c] for n, c in initial.items()},
            'score': score,
        }


def failure_reason(message: str) -> str:
    """Group failure messages: drop coordinates, percentages and error codes."""
    reason = message.split(' at (')[0].split(' (')[0]
    return re.sub(r'only \d+% feasible', 'not feasible', reason) or 'unknown'


def summarize(records: list[dict]) -> dict:
    objects = sum(r['score']['objects'] for r in records)
    correct = sum(r['score']['correct'] for r in records)
    per_episode = [(r['score']['correct'], r['score']['objects']) for r in records]
    outcomes: dict[str, int] = {}
    per_category: dict[str, list[int]] = {}
    grasp_failures: dict[str, int] = {}
    counts = {'grasps': 0, 'grasp_failures': 0, 'places': 0, 'place_failures': 0, 'nudges': 0}
    for r in records:
        for key, value in r['score']['outcomes'].items():
            outcomes[key] = outcomes.get(key, 0) + value
        for p in r['score']['placements']:
            entry = per_category.setdefault(p['category'], [0, 0])
            entry[0] += int(p['correct'])
            entry[1] += 1
        for a in r['baseline']['attempts']:
            if 'grasp' in a:
                counts['grasps'] += 1
                if not a['grasp']['success']:
                    counts['grasp_failures'] += 1
                    reason = failure_reason(a['grasp']['message'])
                    grasp_failures[reason] = grasp_failures.get(reason, 0) + 1
            if 'place' in a:
                counts['places'] += 1
                counts['place_failures'] += int(not a['place']['success'])
            if 'nudge' in a:
                counts['nudges'] += 1
    sim_times = [r['timing']['sim_seconds'] for r in records]
    wall_times = [r['timing']['wall_seconds'] for r in records]
    lo, hi = wilson_interval(correct, objects)
    blo, bhi = cluster_bootstrap_interval(per_episode)
    return {
        'episodes': len(records),
        'seeds': [r['seed'] for r in records],
        'objects': objects,
        'correct': correct,
        'placement_rate': correct / objects if objects else math.nan,
        'wilson_95': [round(lo, 4), round(hi, 4)],
        'episode_bootstrap_95': [round(blo, 4), round(bhi, 4)],
        'perfect_episodes': sum(1 for c, t in per_episode if c == t),
        'per_category': {k: {'correct': v[0], 'objects': v[1]}
                         for k, v in sorted(per_category.items())},
        'outcomes': outcomes,
        'actions': counts,
        'grasp_failure_reasons': grasp_failures,
        'timeouts': sum(1 for r in records if r['timing']['timed_out']),
        'sim_seconds': {'mean': round(statistics.mean(sim_times), 1),
                        'median': round(statistics.median(sim_times), 1),
                        'max': round(max(sim_times), 1)} if records else {},
        'wall_seconds': {'mean': round(statistics.mean(wall_times), 1),
                         'median': round(statistics.median(wall_times), 1),
                         'max': round(max(wall_times), 1)} if records else {},
        'rtf': round(sum(sim_times) / max(sum(wall_times), 1e-6), 3),
    }


def print_summary(summary: dict) -> None:
    rate = summary['placement_rate']
    log('')
    log(f"episodes {summary['episodes']}, objects {summary['objects']}, "
        f"correctly placed {summary['correct']}")
    log(f"placement rate {rate * 100:.1f}%  (95% Wilson {summary['wilson_95'][0] * 100:.1f}-"
        f"{summary['wilson_95'][1] * 100:.1f}%, episode bootstrap "
        f"{summary['episode_bootstrap_95'][0] * 100:.1f}-"
        f"{summary['episode_bootstrap_95'][1] * 100:.1f}%)")
    log(f"perfect episodes {summary['perfect_episodes']}/{summary['episodes']}, "
        f"timeouts {summary['timeouts']}")
    log("per category: " + ', '.join(
        f"{k} {v['correct']}/{v['objects']}" for k, v in summary['per_category'].items()))
    log(f"outcomes: {summary['outcomes']}")
    log(f"actions: {summary['actions']}; grasp failures: {summary['grasp_failure_reasons']}")
    log(f"episode time sim {summary['sim_seconds']}, wall {summary['wall_seconds']}, "
        f"RTF {summary['rtf']}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Run scored pick-and-place episodes.')
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--seed', type=int, default=1, help='seed of the first episode')
    parser.add_argument('--episode-seed', type=int, help='run exactly this episode')
    parser.add_argument('--timeout', type=float, default=180.0,
                        help='simulated seconds per episode (default 180)')
    parser.add_argument('--rtf', type=float, default=None,
                        help='set the target real-time factor first (0 = as fast as '
                             'possible, sent to Gazebo as 1000)')
    parser.add_argument('--grasp-assist', action='store_true',
                        help='spawn objects with the DetachableJoint assist (launch with '
                             'grasp_assist:=true)')
    parser.add_argument('--max-attempts', type=int, default=3)
    parser.add_argument('--no-release-slots', action='store_true',
                        help='release every object at its bin pose instead of spreading '
                             'releases over five points in the bin')
    parser.add_argument('--action-timeout', type=float, default=120.0,
                        help='wall seconds to wait for one motion server action')
    parser.add_argument('--out', default='/workspace/artifacts/baseline')
    parser.add_argument('--name', default='', help='run directory name (default: timestamp)')
    parser.add_argument('--layout', default='')
    parser.add_argument('--min-spacing', type=float, default=None,
                        help='override the layout\'s minimum object spacing (m), e.g. 0.08 for '
                             'cluttered episodes; the seed then generates a different episode')
    parser.add_argument('--summarize', metavar='DIR',
                        help='only recompute DIR/summary.json from its episode files')
    args = parser.parse_args(argv)

    if args.summarize:
        records = [json.loads(p.read_text())
                   for p in sorted(Path(args.summarize).glob('episode_*.json'))]
        summary = summarize(records)
        summary['run'] = Path(args.summarize).name
        previous = Path(args.summarize) / 'summary.json'
        if previous.exists():  # keep the run's recorded command-line configuration
            summary['config'] = json.loads(previous.read_text()).get('config')
        previous.write_text(json.dumps(summary, indent=1))
        print_summary(summary)
        return 0

    runner = Runner(args)
    try:
        runner.wait_ready()
        if args.rtf is not None and not runner.world.set_real_time_factor(args.rtf):
            log(f'warning: could not set real-time factor {args.rtf}')
        seeds = ([args.episode_seed] if args.episode_seed is not None
                 else episode_seeds(args.seed, args.episodes))
        run_name = args.name or time.strftime('%Y%m%d-%H%M%S')
        out = Path(args.out) / run_name
        out.mkdir(parents=True, exist_ok=True)
        log(f'writing to {out}')
        records = []
        for index, seed in enumerate(seeds):
            log(f'episode {index + 1}/{len(seeds)} seed {seed}')
            record = runner.run_episode(seed)
            records.append(record)
            (out / f'episode_{seed:05d}.json').write_text(json.dumps(record, indent=1))
            s, t = record['score'], record['timing']
            log(f"  -> {s['correct']}/{s['objects']} placed, {s['outcomes']}, "
                f"sim {t['sim_seconds']} s, wall {t['wall_seconds']} s, RTF {t['rtf']}"
                + (' TIMEOUT' if t['timed_out'] else ''))
            summary = summarize(records)
            summary['run'] = run_name
            summary['config'] = vars(args)
            (out / 'summary.json').write_text(json.dumps(summary, indent=1))
        print_summary(summarize(records))
    finally:
        runner.world.close()
        runner.ros.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
