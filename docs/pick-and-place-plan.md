# Sway to Pick-and-Place: Implementation Plan

Sep 23, 2026 · Eric Böhmert

This plan takes Sway from the v0 interpreter in Doc to a language that runs a pick-and-place task in a Gazebo simulation, in ten milestones.

## Goal

The end state is a Sway program, running as a ROS 2 node, that sorts objects from a cluttered table into bins with a simulated robot arm in Gazebo. Sway makes the task-level decisions; established robotics software handles everything below that.

The demo in concrete terms:

- A simulated 7-axis arm with a parallel gripper faces a table holding 3 to 8 objects from 4 categories, placed randomly each episode.
- A local object detector, running on the robot's machine, is the default judge. Low-confidence cases can escalate to a cloud judge (Jev or an LLM), but the demo must also succeed fully offline.
- MoveIt 2 plans the arm's motions. Sway decides what to pick, whether it is graspable, where it goes, and what to do when unsure.
- Every command that moves the arm passes an exact safety guard written in exact Sway code.

Success criteria. These are proposed targets; tune them once M8 produces real numbers.

| Criterion | Target |
| --- | --- |
| Objects correctly placed, over 200 randomized episodes | at least 90% |
| Arm commands that bypass an exact safety guard | 0 |
| Decision loop rate | 10 Hz sustained |
| Missed decision deadlines | at most 1%, every one handled by a `late` arm |
| Episodes replayable from trace plus recorded sensor data | 100%, with identical decisions |
| Offline run (local judge only) | meets the placement target |

## Target program

This is the program M8 must run unchanged. Every milestone exists to make some line of it work, so treat it as the plan's acceptance test. The syntax is a proposal and will be refined as milestones land.

```
// sorter.sway: sort objects on the table into bins by category.
import ros.{Topic, Image}
import vision.{detect, Object}
import motion.{grasp, place, nudge, look_closer, hold, gripper_pose, Pose}
import safety.{safe_motion, gripper_holding}

enum Category { cup, box, bottle, toy }

judge graspable(obj: Object) -> ~(yes | no)
judge category(obj: Object) -> ~Category

policy strict = 0.9

robot Sorter {
  let camera = Topic<Image>("/camera/image_raw")
  let bins = {
    cup:    Pose(0.45, -0.40, 0.15),
    box:    Pose(0.45, -0.15, 0.15),
    bottle: Pose(0.45,  0.15, 0.15),
    toy:    Pose(0.45,  0.40, 0.15),
    review: Pose(0.20,  0.55, 0.15),
  }

  every 100ms {
    let scene = detect(camera.latest())
    if scene.objects.is_empty() { stop("table clear") }
    let obj = nearest(scene.objects, gripper_pose())

    decide graspable(obj) within 30ms {
      yes (>= strict) stable 3 ticks -> sort(obj, bins)
      no  (>= strict) -> act nudge(obj) requires exact safe_motion(obj.pose)
      unsure          -> act look_closer(obj) requires exact safe_motion(obj.pose)
      late            -> act hold()
    }
  }
}

fn sort(obj: Object, bins: Bins) {
  let bin = decide category(obj) within 30ms {
    any c (>= strict) -> bins[c]
    unsure            -> bins.review
    late              -> bins.review
  }
  act grasp(obj) requires exact safe_motion(obj.pose)
  act place(bin) requires exact safe_motion(bin) and gripper_holding()
}
```

Notes on the design choices it encodes:

- `detect` returns an exact list of detections; what each object *is* stays a judged question. So `if scene.objects.is_empty()` is legal exact code, while category and graspability go through `decide`.
- `decide` works as an expression (`let bin = decide ...`), and `any c` binds whichever enum variant cleared the threshold.
- `act hold()` needs no `requires` because `hold` is declared `safe` in the motion module. Stopping is always permitted.
- Unsure or late category decisions go to a `review` bin rather than a guess, the physical version of escalating to a human.

| Feature in the program | Milestone |
| --- | --- |
| `fn`, `enum`, records, `import` of modules | M1 |
| `judge` declarations, `~T`, `decide` as expression, `any c`, `policy` | M2 |
| Local and cloud judge backends, traces | M3 |
| `every`, `within`, `late`, `stable N ticks`, `stop` | M4 |
| `act`, `requires exact`, `safe` actions | M5 |
| `Topic<Image>`, `ros` module | M6 |
| `vision.detect`, `Object` | M7 |
| `motion` module over MoveIt 2, episodes in Gazebo | M8 |

## Architecture

Sway runs the behavior layer only; it never drives motors directly. It sends motion goals to MoveIt 2, and every goal passes the runtime's safety gate first.

```mermaid
flowchart TD
  P[sorter.sway<br/>behavior layer, 10 Hz] --> R[Sway runtime<br/>scheduler, judge router, safety gate]
  R --> J1[Local detector<br/>ONNX, on robot]
  R --> J2[Cloud judge<br/>Jev or LLM]
  R --> T[Trace recorder]
  R <--> B[ROS 2 bridge]
  B --> M[MoveIt 2<br/>motion planning]
  M --> C[ros2_control<br/>joint controllers]
  C --> G[Gazebo<br/>simulated arm + camera]
  G -->|camera images| B
```

Camera images flow up from Gazebo through ROS 2 into Sway; motion goals flow down from Sway through MoveIt 2 and the controllers into the simulated arm.

| Layer | Owns | Rate |
| --- | --- | --- |
| Sway program | what to do next: pick, place, look again, hold | 10 Hz |
| Sway runtime | deadlines, judge routing and escalation, safety gate, traces | per decision |
| Judge backends | answering typed questions with calibrated probabilities | per question |
| ROS 2 bridge | converting ROS messages to Sway values and back | per message |
| MoveIt 2 | collision-free arm trajectories | per motion goal |
| ros2\_control | tracking trajectories at the joints | hundreds of Hz or more |
| Gazebo | physics, the arm, the table, the camera | real time |

This split lets each piece be tested alone. The Sway runtime can run against recorded data with no simulator, and the simulator can run with a trivial scripted controller with no Sway.

## Roadmap

Ten milestones, each ending in something that runs and a test that proves it. Durations are rough estimates for one experienced developer working full time: about 7 to 10 months in total.

| Milestone | Delivers | Exit criterion | Rough duration |
| --- | --- | --- | --- |
| M0 | v0 interpreter with scripted judge | v0 spec checklist passes | 1 to 2 weeks |
| M1 | core language: functions, types, modules, errors | a 300-line exact program (a JSON-driven inventory tool) runs and tests pass | 4 to 6 weeks |
| M2 | judged values, judge functions, tier checker | tier errors caught at compile time in 20 negative test programs | 3 to 4 weeks |
| M3 | async runtime, real judge backends, replay | same program runs on scripted, local and cloud judges; replay reproduces a cloud run offline | 3 to 4 weeks |
| M4 | time and streams | a simulated sensor stream at 10 Hz with injected latency; every deadline miss hits a `late` arm | 3 to 4 weeks |
| M5 | actions and safety | compiler rejects any unguarded actuator `act`; runtime blocks guard failures in tests | 2 to 3 weeks |
| M6 | ROS 2 bridge | a Sway node subscribes to a camera topic and sends a goal to a test action server | 3 to 5 weeks |
| M7 | perception backend | detector judge labels recorded camera frames within the latency budget | 2 to 3 weeks |
| M8 | Gazebo harness and pick-and-place | `sorter.sway` meets the Goal's success criteria over 200 episodes | 4 to 6 weeks |
| M9 | compiler optimizations and tooling | ongoing after M8 | ongoing |

Two tracks can run in parallel to save time. First, start the simulation environment early: get Gazebo, the arm and MoveIt 2 running with a plain Python script during M1 or M2, because environment setup is where robotics projects most often stall. Second, M6 and M7 depend only on M3, so they can proceed alongside M4 and M5.

## M1: core language

M1 makes Sway a real exact language: static types, functions, data structures and modules. No new agentic features land here.

Scope:

- **Static types with local inference.** `Int`, `Float`, `Bool`, `Str`, `List<T>`, `Map<K, V>`, optional `T?`, records (`struct Pose { x: Float, y: Float, z: Float }`) and enums with optional payloads. Record literals like the `bins` block in the target program.
- **Functions.** `fn name(a: T) -> R`, recursion, `return`, and closures written `|x| expr` for list helpers like `max_by`.
- **Control flow.** `while`, `break`, `continue`, and exact `match` on enums with an exhaustiveness check.
- **Errors.** `Result<T, E>` plus a `?` operator, as in Rust. Uncaught errors end the program with a diagnostic.
- **Modules.** One file is one module. `import motion.{grasp, place}` resolves against the project directory, then the standard library.
- **Standard library.** `str`, `math`, `list`, `map`, `json`, and `io` (file reading and writing).

Design decisions:

- Use **bidirectional type checking**: types flow down from annotations and up from expressions. It gives good error messages and is far simpler than full Hindley-Milner inference. Function signatures are always annotated; locals are inferred.
- Add a **name-resolution pass** before type checking that assigns every variable a slot. The interpreter then reads slots instead of looking names up in hash maps, which is much faster and matters for 10 Hz loops later.
- Add **parser error recovery** so one run reports several errors, synchronizing at statement boundaries.

Exit test: a roughly 300-line program in `examples/inventory/` across 3 modules. It reads a JSON inventory, validates it with `Result` errors, and prints a report. All type errors in a companion set of 20 broken programs are reported with correct spans.

## M2: judged values and the tier checker

M2 turns uncertainty into part of the type system: a judged value has type `~T`, and the compiler tracks it until the program resolves it.

Scope:

- **`judge` declarations.** `judge category(obj: Object) -> ~Category` declares a question: its parameters are the state, its answer type is the answer space. The answer type must be an enum or an inline union like `~(yes | no)`.
- **`~T` types and taint.** Any expression containing a `~T` is judged. A `~T` cannot be used where a `T` is expected. The only ways out are `decide`, `.top()` (returns `T`, the most likely answer, and triggers warning `W010` so it is never accidental) and `.p(answer)` (returns the probability as `Float`).
- **`decide` as an expression.** All arms must produce the same type, as in `let bin = decide ...`.
- **`any c` arms.** For enum answers, `any c (>= t) -> ...` binds the first variant that clears the threshold.
- **Named policies.** `policy strict = 0.9` in source, overridable per project in `sway.toml`, so a team tunes thresholds in one place.
- **Tier signatures.** A `fn` whose result depends on a judged value must declare `~` in its return type. The compiler infers and checks this; it never hides a judgment behind an exact-looking signature.

One decision to settle here: **a judge sees only its declared parameters.** It never sees ambient program state. This makes every judgment reproducible from its trace record, keeps prompts small, and limits what an attacker's text can influence. The target program already follows this rule.

Each `judge` declaration compiles to a **question schema**: the parameter values serialized to JSON, the question name, and the list of allowed answers. Backends in M3 receive only this schema.

Exit test: 20 negative programs, each violating one tier rule, all rejected with the right error code and span. Positive programs using `judge`, `any c`, `decide` expressions and policies run correctly on the scripted judge from v0.

## M3: async runtime, judge backends, trace and replay

M3 connects Sway to real models and makes every run reproducible. From here on, programs can run against a scripted judge, a local model or a cloud model without source changes.

Scope:

- **Async interpreter on `tokio`.** Judge calls become awaited futures. Recursive evaluation needs boxed futures (`Box::pin`); accept that cost now, since a bytecode VM is an M9 option.
- **Async `Judge` trait.** Each request carries the question schema from M2 plus the thresholds of the `decide` asking, so a backend can tell whether its answer is decisive.
- **Judge router with an escalation chain**, configured in `sway.toml`: try each backend in order; move on when the answer clears no arm's threshold; if none is decisive, the `decide` takes its `unsure` arm.
- **Backends:** `scripted` and `uniform` (from v0); `jev` over HTTP; `llm` for any model with structured JSON output; `local` for an ONNX classifier (extended for images in M7).
- **`offline = true`** in `sway.toml` forbids every network backend at startup, not at call time.

Trace and replay:

- Each judgment writes one JSON line: sequence number, question schema hash, backend, model version, latency, distribution and chosen arm.
- `sway replay <trace>` runs the program with a replay judge that answers from the trace. If the program asks a question whose schema hash differs from the recorded one, replay stops with a divergence error pointing at the line. That makes silent behavior changes visible.
- `sway.toml` pins the model version for every backend. A mismatch between the pinned and reported version is a startup error unless explicitly overridden.

Calibration tooling. Thresholds only mean something if a backend's probabilities are calibrated, and LLM-reported probabilities often are not. Add `sway calibrate --judge <backend> --data <labeled.jsonl>`, which runs a judge over labeled examples, reports how well stated confidence matches actual accuracy, and suggests the threshold that hits a target precision. Run it for every backend before trusting its numbers.

The Jev backend should follow TypeSafe's current API documentation. The model is in early access, so expect the API to change and keep the adapter thin.

Exit test: one program runs unchanged on scripted, local and one cloud backend. A recorded cloud run replays offline with identical output, and an edited program triggers a divergence error on replay.

## M4: time and streams

M4 makes time part of the language, because on a robot a late answer is usually a wrong answer.

Scope:

- **Duration type and literals:** `100ms`, `2s`, `1m`.
- **`every <duration> { ... }`** runs its body at a fixed rate. If a tick overruns, the next tick is skipped rather than queued, and the overrun is recorded in the trace and counted.
- **`within <duration>`** on a `decide` or any awaited call. When the deadline passes, the in-flight request is cancelled and the `late` arm runs. A `decide` with `within` but no `late` arm is a compile error. A late answer that arrives anyway is logged, never used.
- **Deadline-aware escalation.** The router measures each backend's latency and skips any backend whose typical latency exceeds the remaining time. A cloud judge is never called when it cannot answer in time.
- **`stable N ticks`** on an arm: the arm fires only when the same answer has cleared its threshold for N consecutive evaluations. State is kept per call site, optionally keyed with `by <expr>` (for example `by obj.id`, once M7 provides object tracking).
- **Hysteresis:** `yes (>= 0.9, hold >= 0.7)` switches on at 0.9 and only switches off below 0.7, which stops decisions from flickering near a threshold.
- **Streams:** `on topic as msg { ... }` handlers with a declared policy for fast input: `latest` (default: keep only the newest), `queue(n)`, or `drop`.
- **`stop(reason)`** ends a `robot` block cleanly.

The design decision that matters most in M4 is a **`Clock` abstraction**. The runtime never reads the system clock directly; it asks a `Clock`, of which there are three: wall time, simulation time (driven by Gazebo in M8), and replay time (driven by the trace). Without this, neither simulation nor deterministic replay works.

Exit test: a synthetic sensor stream at 10 Hz with injected judge latency. Every deadline miss takes the `late` arm; a scripted judge that alternates answers never fires a `stable 3 ticks` arm; and the whole run replays identically under the replay clock.

## M5: actions and physical safety

M5 enforces the plan's central safety rule: **judgment may propose, but only exact code may approve anything that moves hardware.**

Scope:

- **Action declarations** in modules, each tagged by kind: `action grasp(obj: Object) actuates`, `safe action hold()`, or a plain `action` for effects that move nothing (logging, notifications).
- **`act` statements** invoke actions and return `Result`, so a refused or failed action is a value the program must handle.
- **Compile-time rule:** every `act` on an `actuates` action needs `requires exact <expr>`, and that expression must be exact tier. A judged value in a guard is a compile error.
- **`safe` actions are exempt**, but only the standard motion library may declare them. User code cannot mark its own actions `safe`.
- **Permission manifest:** `sway.toml` lists the action modules a program may use. The runtime refuses to load anything else.

Runtime safety gate, as defence in depth behind the compiler:

- Guards are evaluated immediately before dispatch against fresh state, not state read at the start of the tick. This closes the gap between checking and acting.
- Independent hard limits from `sway.toml` (workspace bounds, maximum speed, keep-out zones) apply to every actuating command even when the program's own guard passes.
- A failed guard means the action does not run and returns `Err(GuardFailed)`. Unhandled, it triggers `hold()`.
- A **watchdog** in the ROS 2 bridge (M6) holds the arm if the Sway runtime stops responding for more than a configured time, such as 300 ms.

A note on adversarial input: for a robot, the attack surface includes anything the camera can see, such as printed text placed in the scene. Keeping guards exact means no image, however crafted, can make an unsafe motion pass its guard; at worst it causes a wrong decision that the guard then limits.

Exit test: a suite of programs that try to move hardware without an exact guard, all rejected at compile time. Runtime tests where guards fail, hard limits trigger, and the watchdog fires, each ending in `hold()` with a trace record.

## M6: ROS 2 bridge

M6 lets a Sway program run as a ROS 2 node: reading camera topics, calling services and sending long-running goals.

**Library and distribution.** Use [rclrs](https://github.com/ros2-rust/ros2_rust), presented at FOSDEM 2026 as the official ROS 2 client library for Rust and published on crates.io (0.7 at the time of writing). Build the whole project on **ROS 2 Jazzy with Ubuntu 24.04**. The newer ROS 2 Lyrical was released in May 2026, but rclrs support for it was still an [open pull request](https://github.com/ros2-rust/ros2_rust/pull/640) at release time. Check its status before considering a switch; Jazzy is the lower-risk base for this project.

Scope:

- **A `ros` standard-library module** with `Topic<T>` (subscribe and publish), `Service<Req, Res>` and `Action<Goal, Result>`. Subscriptions plug into M4's stream policies, with `latest` as the default for camera topics.
- **Actions map onto `act`.** A ROS action goal becomes an `act` that returns `Result`. `stop` and `hold` cancel in-flight goals.
- **Generated message types.** `sway ros gen` turns ROS message definitions into Sway record types at build time. Support only what the demo needs first: `sensor_msgs/Image`, `geometry_msgs/Pose` and the motion server's actions.
- **Simulation time.** When `use_sim_time` is set, the bridge feeds ROS's `/clock` into M4's simulation `Clock`.

**A motion server, not a MoveIt binding.** MoveIt 2's richest APIs are in C++ and Python. Rather than binding them from Rust, write a small C++ or Python ROS 2 node, the *motion server*, that wraps MoveIt and exposes exactly the actions Sway needs: `Grasp`, `Place`, `Nudge`, `LookCloser`, plus a `Hold` service. Sway's `motion` module talks only to this node. This keeps the bridge small and puts motion-planning code in the ecosystem built for it.

**Watchdog.** Sway publishes a heartbeat at 10 Hz. The motion server holds the arm if no heartbeat arrives for 300 ms. This is the M5 watchdog, implemented where it survives a crashed Sway process.

Exit test: a Sway node subscribes to a recorded camera topic played from a rosbag, sends goals to a stub motion server, and cancels them on `stop`. Killing the Sway process makes the stub server report a watchdog hold within 300 ms.

## M7: perception backend

M7 gives Sway eyes: a local object detector that serves as a judge backend, plus the geometry that turns detections into positions the arm can reach.

**Runtime.** Use the [ort](https://github.com/pykeio/ort) crate, a Rust wrapper for Microsoft's ONNX Runtime that supports CPU and a wide range of GPU accelerators. Its 2.0 line is still published as release candidates, so pin an exact version and record it.

Scope:

- **`vision.detect(image) -> Scene`** returns an exact list of `Object`s: bounding box, a track id, and a 3D position computed from the depth image. The *existence* of a detection is exact; what it *is* stays judged.
- **The detector as a judge backend.** Each object's class scores back the `category` judge, so `decide category(obj)` gets calibrated probabilities from the same model that found the object.
- **A graspability model.** A small classifier on image crops answers `graspable`. Train it on simulated grasp attempts: Gazebo records whether each grasp succeeded, which gives labels for free.
- **Tracking.** A simple overlap-based tracker assigns stable `obj.id`s across frames, which M4's `stable N ticks by obj.id` needs.
- **Optional cloud escalation.** Cloud judges receive only a compressed crop of the object in question, never full frames, and only when `offline` is false.

Model choice and training:

- Fine-tune a detector on synthetic images rendered in Gazebo with randomized lighting, textures, camera pose and clutter, so it does not overfit one scene.
- **Check model licenses before choosing.** Some popular detector families use copyleft licenses that would bind anything shipped with them.
- After training, run `sway calibrate` (M3) on held-out images. Apply temperature scaling if confidence and accuracy disagree, then set the `strict` policy from the calibration report, not by guessing.

Exit test: on 500 held-out simulated frames, detection plus classification completes within 40 ms per frame on the target machine, at least 95% of `category` answers above the `strict` threshold are correct, and track ids stay stable for objects that do not move.

## M8: simulation harness and the pick-and-place demo

M8 assembles everything and proves the Goal's success criteria over 200 randomized episodes.

**Stack.** Ubuntu 24.04, ROS 2 Jazzy and **Gazebo Harmonic**, which is Jazzy's officially paired Gazebo release with binaries on packages.ros.org, per the [ros\_gz compatibility table](https://github.com/gazebosim/ros_gz). Add MoveIt 2, ros2\_control with its Gazebo integration, a well-supported arm model with an existing MoveIt configuration and gripper, and an RGB-D camera looking down at the table. Choose the arm by which one has the most complete Jazzy simulation packages when you start.

**Start this early, in parallel.** During M1 or M2, build a scripted pick-and-place in plain Python against the same world and motion server. It de-risks the environment, and its success rate becomes the baseline Sway must beat or match.

Scope:

- **Randomized worlds from a seed.** Each episode places 3 to 8 objects from the 4 categories with random poses, lighting and textures. The seed is recorded, so any episode can be regenerated exactly.
- **Episode runner:** `sway sim run sorter.sway --episodes 200 --seed 1` resets the world, runs the program until `stop` or a 3-minute timeout, then scores the episode from Gazebo's ground truth: which objects ended up in the correct bin.
- **Per-episode artefacts:** the Sway trace, a rosbag of camera and joint data, and a score record with placements, safety events, deadline misses and collisions.
- **Report:** placement rate with a confidence interval, safety summary, deadline-miss rate, judge escalation counts and cost.
- **Headless CI:** a nightly 50-episode run with the scripted judge, failing on any safety event.

One subtlety to get right: **simulated time versus model latency.** Gazebo can run faster than real time, but judge calls take real wall-clock time. At 5x speed, a 30 ms model call consumes 150 ms of simulated time, so deadline results would be meaningless. Rule: acceptance runs use a real-time factor of 1.0. Faster-than-real-time runs are for development with scripted or replay judges only.

Exit test: `sorter.sway`, unchanged from the Target program section, meets every row of the Goal's success-criteria table over 200 episodes at real-time factor 1.0, and one randomly chosen episode replays from its trace and rosbag with identical decisions and no simulator running.

## M9: compiler optimizations and tooling

M9 starts after the demo works. Doing it earlier means rewriting optimization passes every time the language changes. Items are in suggested priority order.

1. **Trace debugger.** Step through an episode decision by decision, with the camera frame, the judge's distribution and the chosen arm side by side, synchronized to rosbag playback. For robotics this is the most valuable tool: it answers "why did the robot do that?"
2. **Decision-graph IR and batching.** Lower programs to the dataflow graph from the compiler design. When one tick asks `category` about five objects, batch the five questions into one backend call.
3. **Judgment caching.** Keyed by question and a hash of its inputs. In a static scene, the same crop gets the same answer, so later ticks skip the model entirely.
4. **Static cost and latency report.** An upper bound per tick on judge calls, cloud spend and worst-case latency, printed at compile time.
5. **Language server and formatter.** Editor support showing tiers, thresholds and deadlines inline; `sway fmt`.
6. **Distribution-aware test runner.** Assertions like `placement_rate >= 0.9 over 200 episodes` as first-class tests.
7. **Bytecode VM.** Only if profiling shows the tree-walking interpreter matters, which is unlikely at 10 Hz.
8. **Embedding API.** Call Sway from Python or C++ ROS nodes, so teams can adopt it one behavior at a time.

## Risks and open questions

The biggest risk is not the language but the simulation environment: robotics projects most often stall on integration, which is why M8's setup starts early.

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Gazebo, MoveIt 2 and ros2\_control integration takes far longer than planned | M8 slips by months | Python baseline in parallel from M1; pick the arm with the most complete Jazzy packages |
| rclrs API changes or gaps (for example in actions) | M6 blocked | Pin the version; keep the bridge thin; fall back to a small C++ bridge node if needed |
| Detector confidence is badly calibrated | thresholds mean nothing; wrong picks | `sway calibrate` in M3 and M7; set policies from calibration reports only |
| Judge latency varies, especially cloud | deadline misses | local-first routing, deadline-aware escalation, mandatory `late` arms |
| Jev's early-access API changes or pricing shifts | cloud backend breaks | thin adapter behind the `Judge` trait; the demo must pass offline, so Jev is never on the critical path |
| Language design keeps expanding | milestones never close | the Target program is the acceptance test; anything it does not need waits for M9 or later |

Open questions to settle as milestones reach them:

- Which arm model: decide at the start of the M8 parallel track, based on package maturity.
- Should `detect` itself take a deadline and `late` arm, or is the `every` overrun check enough?
- Should policies allow per-category thresholds, since some categories may be harder to recognize?
- How much per-object stability state is kept, and when is it discarded as tracks disappear?
- The v0 spec keeps the interpreter synchronous; this plan makes it async in M3. Confirm that switch point is acceptable.

## Sources

Version facts were checked on the date above; re-check them at the start of M6 and M8.

- [FOSDEM 2026: Introducing rclrs, the official ROS 2 client library for Rust](https://fosdem.org/2026/schedule/event/J8ZLKG-introducing_rclrs_the_official_ros_2_client_library_for_rust/)
- [ros2-rust/ros2\_rust repository](https://github.com/ros2-rust/ros2_rust) (rclrs on crates.io)
- [ros2\_rust pull request 640: Lyrical support](https://github.com/ros2-rust/ros2_rust/pull/640)
- [ROS 2 Lyrical Luth release announcement](https://discourse.openrobotics.org/t/ros-2-lyrical-luth-released/55021) (May 2026)
- [gazebosim/ros\_gz compatibility table](https://github.com/gazebosim/ros_gz) (ROS 2 and Gazebo pairings)
- [pykeio/ort repository](https://github.com/pykeio/ort) (ONNX Runtime for Rust)
- [ort on crates.io](https://crates.io/crates/ort)
