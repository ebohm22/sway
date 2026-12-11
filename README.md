# Sway

Sway is a small programming language in which an uncertain answer is a type of its own.

A program declares **judges**: questions answered by a model, an LLM or a scripted table. A judge returns a probability distribution, typed `~T`, not a plain `T`. The type checker keeps judged values apart from exact ones. The only way to turn one into an action is a `decide` with explicit confidence thresholds, and every `decide` must say what happens when the judge is `unsure`.

The interpreter is written in Rust. Its main target is robot control, so the language also has robots, timed behaviours, deadlines, and record and replay. A parallel track runs pick-and-place with a simulated Panda arm in Gazebo, the task Sway is being built to control.

```sway
// excerpt from examples/sorting
enum Category { cup, box, bottle, toy }

judge graspable(obj: Object) -> ~(yes | no)
judge category(obj: Object) -> ~Category

policy strict = 0.8   // sway.toml can raise it per project

fn placement(obj: Object) -> Str {
  return decide category(obj) {
    any c (>= strict) -> from(c) + " bin " + at(bins[c])
    unsure -> "review bin " + at(bins.review)
  }
}

for item in judged {
  decide item.grasp {
    yes (>= strict) -> print(item.obj.label + " -> " + placement(item.obj))
    no (>= strict) -> print(item.obj.label + ": not graspable, nudge it")
    unsure -> print(item.obj.label + ": unsure, p(yes) = " + from(item.grasp.p(yes)) + ", look closer")
  }
}
```

```console
$ sway run examples/sorting/main.sway --judge-script examples/sorting/sorting.judge.json
strict policy: 0.9
blue mug -> Category.cup bin (0.45, -0.4)
cardboard box -> review bin (0.2, 0.55)
glass bottle: unsure, p(yes) = 0.85, look closer
rubber duck -> Category.toy bin (0.45, 0.4)
crumpled shape: not graspable, nudge it
most graspable: blue mug
~{cup: 0.97, box: 0.01, bottle: 0.01, toy: 0.01}
```

The project's `sway.toml` raises `strict` from 0.8 to 0.9. At that threshold the box's category is no longer certain enough, so the box goes to the review bin instead of a guessed bin. The program itself is unchanged.

## What the checker enforces

- **Two tiers.** A `~T` value can be stored, passed and returned like any other value, but only with a `~` type. It becomes exact only through `decide`, `.p(label)` (an exact `Float`), or `.top()` (allowed, with a warning). A function whose signature promises an exact result cannot return a judgment (E011).
- **No silent fallthrough.** A `decide` without an `unsure` arm is an error. Thresholds are literals or named `policy` values in (0, 1].
- **Judges see only their declared parameters.** Arguments must be plain data, never functions or other judgments, so the question a backend receives is exactly the declared one.
- **Exact questions stay exact.** Asking a judge something the program could compute gets a warning:

```console
$ sway check examples/errors/missing_unsure.sway
[E001] Error: decide requires an unsure arm
   ╭─[ examples/errors/missing_unsure.sway:2:1 ]
   │
 2 │ decide n is even {
   │ ────────┬───────
   │         ╰───────── decide requires an unsure arm
   │
   │ Help: add an 'unsure -> ...' arm
───╯
[W001] Warning: predicate 'even' can be computed exactly
   ╭─[ examples/errors/missing_unsure.sway:2:13 ]
   │
 2 │ decide n is even {
   │             ──┬─
   │               ╰─── predicate 'even' can be computed exactly
   │
   │ Help: 'even' is computable; consider an exact 'if' instead
───╯
```

Under the judged values is an ordinary typed language: records, enums with payloads, `Option`/`Result` with `?`, closures, lists and maps, modules, and a small standard library (`str`, `math`, `list`, `map`, `json`, `io`, `time`, `stream`). The parser recovers from errors, so a broken file reports all of its problems at once. Twenty fixture programs in `tests/fixtures/tiers` each break exactly one tier rule and pin its error code, span and help text.

## Judge backends

Each project's `sway.toml` sets a **chain** of backends. The router tries them in order and stops at the first answer that clears a threshold in the asking `decide`. Cheap, local, offline answers come first, and only undecided questions go on to a cloud model:

| kind | what answers |
| --- | --- |
| `scripted` | a JSON table of distributions, with optional simulated latency |
| `uniform` | equal probability on every answer, for tests |
| `local` | an ONNX model per judge, run by a built-in ONNX runtime (`src/onnx.rs`: protobuf decoding and 36 operators). It matches ONNX Runtime 1.19.2 on all 111 intermediate values of the reference fixtures. |
| `jev` | the Jev judgment API (docs.typesafe.ai) |
| `openai` | a chat model answering with one lettered token, read from `logprobs` and renormalised over the answer letters |

Backends can be pinned to a model version, and a run fails if the service answers from a different one. `offline = true` refuses any network backend. The two live cloud tests are ignored by default because they need API keys. In the test suite, the cloud backends run against an in-process HTTP server that implements their documented request and response formats.

```console
$ sway run examples/grasping/main.sway      # local ONNX models, offline
blue mug: pick, sort into Category.cup
storage box: leave it
water bottle: pick, sort into Category.bottle
rubber duck: pick, sort into Category.toy
tall vase: look closer, p(yes) = 52%
brick: look closer, p(yes) = 86%
```

## Robots, deadlines and time

```sway
robot Watcher {
  let sensor = replay<Reading>("examples/watch/readings.jsonl")
  on sensor as reading queue(4) {
    decide obstacle(reading) within 30ms {
      yes (>= strict) stable 3 ticks -> { ... }
      no (>= strict) -> print(from(reading.id) + ": clear")
      unsure -> print(from(reading.id) + ": waiting")
      late -> print(from(reading.id) + ": late")
    }
  }
}
```

- `every 100ms { ... }` and `on <stream> [latest | queue(n) | drop] { ... }` run on one scheduler thread, so handlers never overlap and need no locks. An overrunning tick skips the grid points it missed rather than queuing them.
- `within` puts a deadline on a decision. An answer that arrives too late takes the required `late` arm and is never used. The router skips a backend whose recent latencies would not fit the time left.
- `stable N ticks [by key]` and `hold >= h` add debouncing and hysteresis per decision site, arm and key.
- Nothing reads the system clock directly. `--clock virtual` skips the waits, so the watch example takes under 5 ms and gives the same output it gives in 1.8 s on the wall clock.

## Trace, replay, calibrate

`--trace run.jsonl` records every question, every backend attempt with its latency, every distribution and every decision. `sway replay` runs the program again offline, answering from the trace. It stops with R007 at the first point where the program asks something different, for example after a changed policy, argument, question order or deadline. You can therefore test edits against a recorded run without calling a model.

`sway calibrate` scores a backend against labelled examples and suggests thresholds:

```console
$ sway calibrate examples/grasping/main.sway --judge local --data examples/grasping/labelled.jsonl
Calibration of judge backend 'local' on 120 examples

question         examples  accuracy     ECE     NLL   Brier
category               60     0.983   0.027   0.081   0.043
graspable              60     0.967   0.025   0.066   0.046
all                   120     0.975   0.015   0.073   0.045
...
category         threshold 0.626 reaches precision 0.95 and acts on 60 of 60 examples (100%)
graspable        threshold 0.522 reaches precision 0.95 and acts on 60 of 60 examples (100%)

Temperature scaling: T = 0.725 changes ECE from 0.015 to 0.017 and log loss from 0.073 to 0.071.
```

## Robotics track

![The Gazebo camera during a run: a Panda arm over five coloured bins, with sorted objects in two of them](docs/images/gazebo-camera.png)

`robotics/` contains a pinned Docker environment: Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic, MoveIt 2 and `gz_ros2_control`. Each image is pinned by digest and the apt packages are locked. On top of it, `robotics/ros_ws` has:

- a Panda arm in headless Gazebo;
- a motion server exposing Grasp, Place, Nudge and LookCloser actions;
- a scripted pick-and-place baseline;
- an episode runner that scores placement rate with Wilson and bootstrap confidence intervals.

| run (physics and camera on; seeded tables of 3–8 objects) | episodes | objects | placed correctly |
| --- | ---: | ---: | ---: |
| one release point per bin | 50 | 265 | 98.9% (Wilson 95%: 96.7–99.6%) |
| release slots (the default) | 50 | 265 | 100% (Wilson 95%: 98.6–100%) |
| release slots, cluttered table (8 cm spacing) | 30 | 171 | 100% |

The baseline reads object poses and categories from the simulator, not from perception. It sets the placement rate that `examples/sorter.sway`, the Sway program the plan is building towards, has to match. 364 pytest tests cover world generation, scoring geometry, gripper clearances, IK seeding and the statistics, and need neither ROS nor the simulator.

## Status

Sway is a work in progress. [`docs/pick-and-place-plan.md`](docs/pick-and-place-plan.md) sets out ten milestones, and [`NOTES.md`](NOTES.md) records the decision made at each one.

| milestone | state |
| --- | --- |
| v0 interpreter: `decide`, scripted judges, traces | done |
| M1 core language: types, modules, closures, parser recovery | done |
| M2 judged values and the tier checker | done |
| M3 judge backends, trace and replay, calibration | done |
| M4 time, streams, robots, deadlines | done |
| M5 actions and exact safety guards | next |
| M6 ROS 2 bridge · M7 perception · M8 Sway drives the demo · M9 tooling | planned |
| Simulation baseline (parallel track) | done |

The Rust suite has 117 tests (`cargo test`), plus 2 live-API tests that are ignored without keys. `cargo clippy --all-targets -- -D warnings` is clean.

## Quick start

Requires Rust 1.96 or newer.

```bash
cargo build --release
./target/release/sway run examples/primes.sway --judge-script examples/primes.judge.json
./target/release/sway run examples/sorting/main.sway --judge-script examples/sorting/sorting.judge.json
./target/release/sway run examples/grasping/main.sway
./target/release/sway run examples/watch/main.sway --clock virtual --trace watch.jsonl
./target/release/sway replay examples/watch/main.sway watch.jsonl
cargo test
```

For the simulation, see [`robotics/README.md`](robotics/README.md). It needs Docker; the lock file is for Linux ARM64.

## Layout

```text
src/            lexer, parser, resolver, checker, interpreter, runtime, clock,
                backends (scripted, local ONNX, Jev, OpenAI), replay, calibrate
examples/       primes, sorting, grasping (ONNX), watch (robot), inventory (M1), errors
tests/          integration suites per milestone, AST snapshots, tier and ONNX fixtures
scripts/        onnx_fixtures.py: regenerates the small test and example models
robotics/       Docker environment, ROS 2 workspace, episode scripts
docs/           the pick-and-place plan
```

## License

MIT. See [LICENSE](LICENSE).
