//! M4: time and streams — robots, `every`, `on`, deadlines, stability, hysteresis, clocks
//! and replay.
use serde_json::Value;
use std::{
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};
use sway::{check::check, diag::Severity, parser::parse};

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Workspace(PathBuf);
impl Workspace {
    fn new(files: &[(&str, &str)]) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "sway-time-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let ws = Self(dir);
        for (name, text) in files {
            ws.write(name, text);
        }
        ws
    }
    fn write(&self, name: &str, text: &str) {
        std::fs::write(self.0.join(name), text).unwrap();
    }
    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_owned()
    }
    fn sway(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_sway"))
            .args(args)
            .current_dir(&self.0)
            .output()
            .unwrap()
    }
    /// Run main.sway on the virtual clock, tracing to trace.jsonl.
    fn run(&self, extra: &[&str]) -> Output {
        let main = self.path("main.sway");
        let trace = self.path("trace.jsonl");
        let mut args = vec![
            "run",
            main.as_str(),
            "--clock",
            "virtual",
            "--trace",
            trace.as_str(),
        ];
        args.extend_from_slice(extra);
        self.sway(&args)
    }
    fn records(&self) -> Vec<Value> {
        std::fs::read_to_string(self.0.join("trace.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }
}
impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn stdout(output: &Output) -> String {
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout.clone()).unwrap()
}
fn scripted(latency: &str) -> String {
    format!("[judge]\nchain = [\"script\"]\n\n[backends.script]\nkind = \"scripted\"\npath = \"script.json\"\nlatency_ms = [{latency}]\n")
}
fn kinds<'a>(records: &'a [Value], kind: &str) -> Vec<&'a Value> {
    records.iter().filter(|r| r["kind"] == kind).collect()
}

const WATCH: &str = "1: clear\n2: clear\n3: clear\n4: late\n5: clear\n6: waiting\n7: clear\n8: late\n9: clear\n10: waiting\n11: clear\n12: late\n13: waiting\n14: waiting\n15: obstacle confirmed\n16: late\n17: waiting\n18: waiting\n19: obstacle confirmed\n";

#[test]
fn m4_exit_a_10_hz_stream_with_injected_latency_on_the_wall_clock() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let trace = std::env::temp_dir().join(format!("sway-m4-exit-{}.jsonl", std::process::id()));
    let run = Command::new(env!("CARGO_BIN_EXE_sway"))
        .args([
            "run",
            "examples/watch/main.sway",
            "--trace",
            trace.to_str().unwrap(),
        ])
        .current_dir(root)
        .output()
        .unwrap();
    assert_eq!(stdout(&run), WATCH);
    let records: Vec<Value> = std::fs::read_to_string(&trace)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    // The stream ran at 10 Hz in real time: message i at about i / 10 s.
    let messages = kinds(&records, "message");
    assert_eq!(messages.len(), 19);
    for (i, m) in messages.iter().enumerate() {
        let t = m["t"].as_f64().unwrap();
        assert!(
            t >= i as f64 * 0.1 && t < i as f64 * 0.1 + 0.05,
            "message {i} at {t}"
        );
    }
    // Every deadline miss took the late arm, and its answer arrived later and went unused.
    let judgments = kinds(&records, "judgment");
    let late: Vec<&&Value> = judgments.iter().filter(|j| j["late"] == true).collect();
    assert_eq!(late.len(), 4);
    assert!(late
        .iter()
        .all(|j| j["chosen"] == "late" && j["within_ms"] == 30.0));
    assert!(judgments
        .iter()
        .filter(|j| j["late"] == false)
        .all(|j| j["chosen"] != "late"));
    // The decide went on at its deadline; the answer took the scripted 60 ms.
    assert!(late.iter().all(|j| {
        let ms = j["latency_ms"].as_f64().unwrap();
        (30.0..50.0).contains(&ms)
    }));
    let answers = kinds(&records, "late");
    assert_eq!(answers.len(), 4);
    assert!(answers
        .iter()
        .all(|a| a["latency_ms"].as_f64().unwrap() >= 60.0));
    // The alternating readings 6 to 11 never confirm an obstacle.
    assert!(WATCH
        .lines()
        .skip(5)
        .take(6)
        .all(|l| !l.contains("confirmed")));
    let stop = kinds(&records, "stop");
    assert_eq!(stop[0]["reason"], "obstacle ahead");
    // The whole run replays identically, on the replay clock, with no judge.
    let replay = Command::new(env!("CARGO_BIN_EXE_sway"))
        .args([
            "replay",
            "examples/watch/main.sway",
            trace.to_str().unwrap(),
        ])
        .current_dir(root)
        .output()
        .unwrap();
    assert_eq!(stdout(&replay), WATCH);
    let _ = std::fs::remove_file(&trace);
}

#[test]
fn the_virtual_clock_gives_the_same_decisions_without_waiting() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let started = std::time::Instant::now();
    let run = Command::new(env!("CARGO_BIN_EXE_sway"))
        .args(["run", "examples/watch/main.sway", "--clock", "virtual"])
        .current_dir(root)
        .output()
        .unwrap();
    assert_eq!(stdout(&run), WATCH);
    assert!(
        started.elapsed().as_millis() < 1500,
        "{:?}",
        started.elapsed()
    );
}

#[test]
fn every_keeps_its_schedule_and_skips_overrun_ticks() {
    let ws = Workspace::new(&[
        ("main.sway", "import time.{now}\nimport str.{from}\njudge slow(n: Int) -> ~(yes | no)\nrobot Ticker {\n  let n = 0\n  every 100ms {\n    n = n + 1\n    let t = now()\n    if n == 3 { print(from(n) + \" at \" + from(t) + \": \" + from(slow(n).p(yes))) } else { print(from(n) + \" at \" + from(t)) }\n    if n == 6 { stop(\"done\") }\n  }\n}\n"),
        ("sway.toml", &scripted("250")),
        ("script.json", "{}"),
    ]);
    // Tick 3 (at 200 ms) waits 250 ms for its judge: the ticks at 300 and 400 ms are
    // skipped, not queued, and the schedule resumes at 500 ms.
    assert_eq!(
        stdout(&ws.run(&[])),
        "1 at 0ns\n2 at 100ms\n3 at 200ms: 0.5\n4 at 500ms\n5 at 600ms\n6 at 700ms\n"
    );
    let records = ws.records();
    let overrun = kinds(&records, "overrun");
    assert_eq!(
        (overrun.len(), &overrun[0]["skipped"]),
        (1, &Value::from(2))
    );
    let summary = kinds(&records, "robot")[0];
    assert_eq!(
        (&summary["ticks"], &summary["overruns"], &summary["skipped"]),
        (&Value::from(6), &Value::from(1), &Value::from(2))
    );
    let replayed = ws.sway(&["replay", &ws.path("main.sway"), &ws.path("trace.jsonl")]);
    assert_eq!(stdout(&replayed), stdout(&ws.run(&[])));
}

#[test]
fn a_decide_goes_on_at_its_deadline() {
    let ws = Workspace::new(&[
        ("main.sway", "import time.{now}\nimport str.{from}\njudge slow(n: Int) -> ~(yes | no)\nrobot R {\n  let n = 0\n  every 50ms {\n    n = n + 1\n    decide slow(n) within 30ms {\n      yes (>= 0.9) -> print(from(n) + \" yes at \" + from(now()))\n      unsure -> print(from(n) + \" unsure at \" + from(now()))\n      late -> print(from(n) + \" late at \" + from(now()))\n    }\n    if n == 4 { stop(\"done\") }\n  }\n}\n"),
        ("sway.toml", &scripted("10, 60")),
        ("script.json", r#"{"slow": {"1": {"yes": 0.95}, "2": {"yes": 0.95}, "3": {"yes": 0.95}, "4": {"yes": 0.95}}}"#),
    ]);
    // Answers taking 60 ms miss the 30 ms deadline: the late arm runs at the deadline, so
    // no tick overruns its 50 ms period.
    assert_eq!(
        stdout(&ws.run(&[])),
        "1 yes at 10ms\n2 late at 80ms\n3 yes at 110ms\n4 late at 180ms\n"
    );
    let records = ws.records();
    assert!(kinds(&records, "overrun").is_empty());
    let late = kinds(&records, "late");
    assert_eq!(late.len(), 2);
    assert!(late.iter().all(|l| l["latency_ms"] == 60.0));
    let judgments = kinds(&records, "judgment");
    let latencies: Vec<f64> = judgments
        .iter()
        .map(|j| j["latency_ms"].as_f64().unwrap())
        .collect();
    assert_eq!(latencies, [10.0, 30.0, 10.0, 30.0]);
    let replayed = ws.sway(&["replay", &ws.path("main.sway"), &ws.path("trace.jsonl")]);
    assert_eq!(
        stdout(&replayed),
        "1 yes at 10ms\n2 late at 80ms\n3 yes at 110ms\n4 late at 180ms\n"
    );
}

#[test]
fn stable_arms_need_consecutive_agreement() {
    let ws = Workspace::new(&[
        ("main.sway", "import str.{from}\njudge flip(n: Int) -> ~(yes | no)\njudge steady(n: Int) -> ~(yes | no)\nrobot R {\n  let tick = 0\n  every 10ms {\n    tick = tick + 1\n    decide flip(0) { yes (>= 0.9) stable 3 ticks -> print(\"flip fired\") unsure -> skip }\n    decide steady(0) { yes (>= 0.9) stable 3 ticks -> print(\"steady at \" + from(tick)) unsure -> skip }\n    if tick == 8 { stop(\"done\") }\n  }\n}\n"),
        ("sway.toml", &scripted("")),
        // Sequences answer repeated asks in turn: flip alternates, steady wavers once.
        ("script.json", r#"{"flip": {"0": [{"yes": 0.95}, {"yes": 0.1}]}, "steady": {"0": [{"yes": 0.95}, {"yes": 0.95}, {"yes": 0.95}, {"yes": 0.2}, {"yes": 0.95}]}}"#),
    ]);
    assert_eq!(
        stdout(&ws.run(&[])),
        "steady at 3\nsteady at 7\nsteady at 8\n"
    );
}

#[test]
fn hysteresis_holds_an_arm_until_the_lower_threshold() {
    let ws = Workspace::new(&[
        ("main.sway", "import str.{from}\njudge near(n: Int) -> ~(yes | no)\nrobot R {\n  let tick = 0\n  every 10ms {\n    tick = tick + 1\n    decide near(0) {\n      yes (>= 0.9, hold >= 0.7) -> print(from(tick) + \" on\")\n      unsure -> print(from(tick) + \" off\")\n    }\n    if tick == 6 { stop(\"done\") }\n  }\n}\n"),
        ("sway.toml", &scripted("")),
        ("script.json", r#"{"near": {"0": [{"yes": 0.8}, {"yes": 0.95}, {"yes": 0.8}, {"yes": 0.75}, {"yes": 0.6}, {"yes": 0.8}]}}"#),
    ]);
    assert_eq!(
        stdout(&ws.run(&[])),
        "1 off\n2 on\n3 on\n4 on\n5 off\n6 off\n"
    );
}

#[test]
fn stability_is_counted_per_key() {
    let ws = Workspace::new(&[
        ("main.sway", "import str.{from}\nstruct Obj { id: Int }\njudge graspable(o: Obj) -> ~(yes | no)\nrobot R {\n  let tick = 0\n  every 10ms {\n    tick = tick + 1\n    let obj = Obj(tick % 2)\n    decide graspable(obj) {\n      yes (>= 0.9) stable 2 ticks by obj.id -> print(from(tick) + \" grasp \" + from(obj.id))\n      unsure -> skip\n    }\n    if tick == 6 { stop(\"done\") }\n  }\n}\n"),
        ("sway.toml", &scripted("")),
        ("script.json", r#"{"graspable": {"{id: 0}": {"yes": 0.95}, "{id: 1}": {"yes": 0.95}}}"#),
    ]);
    // Objects alternate, so each id's streak grows every other tick.
    assert_eq!(
        stdout(&ws.run(&[])),
        "3 grasp 1\n4 grasp 0\n5 grasp 1\n6 grasp 0\n"
    );
}

#[test]
fn messages_follow_their_delivery_policy() {
    let readings: String = (0..10)
        .map(|i| {
            format!(
                "{{\"t\": {:.2}, \"data\": {{\"id\": {i}}}}}\n",
                i as f64 * 0.01
            )
        })
        .collect();
    // Messages every 10 ms; the handler takes 25 ms (its judge's latency).
    for (policy, delivered) in [
        ("latest", "0 2 5 7 9"),
        ("queue(2)", "0 1 4 6 8 9"),
        ("drop", "0 3 6 9"),
    ] {
        let program = format!("import stream.{{replay}}\nimport str.{{from}}\nstruct Msg {{ id: Int }}\njudge slow(n: Int) -> ~(yes | no)\nrobot R {{\n  let s = replay<Msg>(\"readings.jsonl\")\n  on s as m {policy} {{\n    print(from(m.id))\n    print(from(slow(m.id).p(yes)))\n  }}\n}}\n");
        let ws = Workspace::new(&[
            ("main.sway", &program),
            ("readings.jsonl", &readings),
            ("sway.toml", &scripted("25")),
            ("script.json", "{}"),
        ]);
        let out = stdout(&ws.run(&[]));
        let ids: Vec<&str> = out.lines().step_by(2).collect();
        assert_eq!(ids.join(" "), delivered, "{policy}");
        let summary = kinds(&ws.records(), "robot")[0].clone();
        assert_eq!(
            summary["messages"].as_u64().unwrap() + summary["dropped"].as_u64().unwrap(),
            10,
            "{policy}"
        );
    }
}

#[test]
fn a_time_limit_stops_robots_and_replays() {
    let ws = Workspace::new(&[(
        "main.sway",
        "import str.{from}\nrobot Forever {\n  let n = 0\n  every 100ms {\n    n = n + 1\n  }\n}\nprint(\"stopped\")\n",
    )]);
    let output = ws.run(&["--for", "1s"]);
    assert_eq!(stdout(&output), "stopped\n");
    let records = ws.records();
    assert_eq!(kinds(&records, "tick").len(), 11);
    assert_eq!(kinds(&records, "stop")[0]["reason"], "time limit");
    let replayed = ws.sway(&["replay", &ws.path("main.sway"), &ws.path("trace.jsonl")]);
    assert_eq!(stdout(&replayed), "stopped\n");
    let bad = ws.sway(&["run", &ws.path("main.sway"), "--for", "soon"]);
    assert_eq!(bad.status.code(), Some(2));
}

#[test]
fn replay_checks_the_run_not_the_source() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/watch");
    let files: Vec<(String, String)> = [
        "main.sway",
        "sway.toml",
        "watch.judge.json",
        "readings.jsonl",
    ]
    .iter()
    .map(|f| {
        (
            f.to_string(),
            std::fs::read_to_string(root.join(f)).unwrap(),
        )
    })
    .collect();
    let borrowed: Vec<(&str, &str)> = files
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();
    let ws = Workspace::new(&borrowed);
    let main = files[0].1.replace("examples/watch/", "");
    let readings = files[3].1.clone();
    ws.write("main.sway", &main);
    stdout(&ws.run(&[]));
    let replay = || ws.sway(&["replay", &ws.path("main.sway"), &ws.path("trace.jsonl")]);
    // A change that does not alter what happened replays: no message was ever dropped.
    ws.write("main.sway", &main.replacen("queue(4)", "drop", 1));
    assert_eq!(stdout(&replay()), WATCH);
    for (file, from, to, message) in [
        (
            "main.sway",
            "within 30ms",
            "within 100ms",
            "'obstacle' is asked with 100 ms but the trace recorded 30 ms",
        ),
        (
            "main.sway",
            "stable 3 ticks",
            "stable 2 ticks",
            "'obstacle' led to 'yes' but the trace recorded 'unsure'",
        ),
        (
            "main.sway",
            "if confirmed == 2",
            "if confirmed == 1",
            "robot Watcher stopped (obstacle ahead) where the trace recorded message",
        ),
        (
            "main.sway",
            "  on sensor",
            "  every 1s { skip }\n  on sensor",
            "robot Watcher was scheduled differently: the trace recorded message 0 for behavior 0",
        ),
        (
            "readings.jsonl",
            "\"id\": 3, \"distance\": 2.0",
            "\"id\": 3, \"distance\": 1.5",
            "'obstacle' is asked about",
        ),
        (
            "readings.jsonl",
            "",
            "",
            "the trace recorded message 10 for 'reading' but its stream has 10 messages",
        ),
    ] {
        let (original, edited) = match file {
            "main.sway" => (&main, main.replacen(from, to, 1)),
            _ if from.is_empty() => (
                &readings,
                readings
                    .lines()
                    .take(10)
                    .map(|l| format!("{l}\n"))
                    .collect(),
            ),
            _ => (&readings, readings.replacen(from, to, 1)),
        };
        assert_ne!(original, &edited, "{from}");
        ws.write(file, &edited);
        let output = replay();
        ws.write(file, original);
        let err = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(3), "{from}: {err}");
        assert!(
            err.contains("R007") && err.contains(message),
            "{from}: {err}"
        );
    }
}

#[test]
fn stop_outside_robots_ends_the_program_cleanly() {
    let ws = Workspace::new(&[("main.sway", "print(1)\nstop(\"enough\")\nprint(2)\n")]);
    assert_eq!(stdout(&ws.sway(&["run", &ws.path("main.sway")])), "1\n");
}

#[test]
fn durations_are_values() {
    let ws = Workspace::new(&[(
        "main.sway",
        "import time.{seconds, millis}\nimport str.{from}\nlet d = 1.5s + 250ms\nprint(d)\nprint(d * 2)\nprint(d / 2)\nprint(d / 500ms)\nprint(-d)\nprint(1m > 59s)\nprint(seconds(d))\nprint(millis(3us))\nprint([100ms, 2s, 1m, 1h, 7ns])\n",
    )]);
    assert_eq!(
        stdout(&ws.sway(&["run", &ws.path("main.sway")])),
        "1750ms\n3500ms\n875ms\n3.5\n-1750ms\ntrue\n1.75\n0.003\n[100ms, 2s, 1m, 1h, 7ns]\n"
    );
}

fn errors(src: &str) -> Vec<(&'static str, String)> {
    check(&parse(src).unwrap())
        .into_iter()
        .filter(|d| d.severity == Severity::Error)
        .map(|d| (d.code, src[d.span.clone().unwrap()].to_owned()))
        .collect()
}
#[test]
fn time_rules_are_checked() {
    let yes_no = "judge q(n: Int) -> ~(yes | no) ";
    for (src, code, text) in [
        ("every 1s { skip }".to_owned(), "E020", "every 1s { skip }"),
        ("import stream.{replay} struct M { a: Int } let s = replay<M>(\"x\") on s as m { skip }".to_owned(), "E020", "on s as m { skip }"),
        (format!("{yes_no}decide q(1) within 10ms {{ yes (>= 0.9) -> skip unsure -> skip }}"), "E021", "10ms"),
        (format!("{yes_no}decide q(1) {{ unsure -> skip late -> skip }}"), "E021", "decide q(1)"),
        (format!("{yes_no}decide q(1) {{ yes (>= 0.9) stable 0 ticks -> skip unsure -> skip }}"), "E022", "0"),
        (format!("{yes_no}decide q(1) {{ yes (>= 0.8, hold >= 0.9) -> skip unsure -> skip }}"), "E023", "0.9"),
        (format!("{yes_no}decide q(1) within 5 {{ unsure -> skip late -> skip }}"), "T001", "5"),
        (format!("{yes_no}decide q(1) {{ yes (>= 0.9) stable 2 ticks by q(2) -> skip unsure -> skip }}"), "E010", "q(2)"),
        ("robot R { every 100 { skip } }".to_owned(), "T001", "100"),
        ("robot R { on 3 as m { skip } }".to_owned(), "T001", "3"),
        ("robot R { every 1s { break } }".to_owned(), "T005", "break"),
        ("let d = 1s + 1".to_owned(), "T001", "1s + 1"),
        ("stop(1)".to_owned(), "T001", "1"),
        ("import stream.{replay} let s = replay(\"x\")".to_owned(), "T010", "replay(\"x\")"),
    ] {
        let found = errors(&src);
        assert_eq!(found, vec![(code, text.to_owned())], "{src}");
    }
    // Clean programs: every contextual word stays usable as a name.
    for src in [
        "let every = 1 let on = 2 let robot = 3 let within = 4 let late = 5 print(every + on + robot + within + late)",
        "import stream.{replay} struct M { a: Int } robot R { let s: Stream<M> = replay(\"x\") on s as m drop { print(m.a) } every 1s { return } }",
        "judge q(n: Int) -> ~(late | early) decide q(1) within 1s { late (>= 0.9) -> skip unsure -> skip late -> skip }",
        "let a: Duration = 2s * 3 let b = 1s / 250ms print(a < 10s and b > 1.0)",
    ] {
        assert_eq!(errors(src), vec![], "{src}");
    }
}
