//! M3: judge backends, escalation, traces, replay and calibration.
//!
//! Cloud backends are exercised against a local HTTP server that speaks the documented
//! wire formats (Jev: POST /v1/systemone; OpenAI: POST /v1/chat/completions), so the real
//! adapters, connection handling and version checks run without network access or keys.
use serde_json::{json, Map, Value};
use std::{
    collections::HashMap,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
};

// --- A minimal HTTP/1.1 server with keep-alive -------------------------------------------

#[derive(Clone, Debug)]
struct Request {
    path: String,
    authorization: Option<String>,
    body: Value,
}
type Respond = dyn Fn(&Request) -> (u16, Value) + Send + Sync;
struct Mock {
    url: String,
    requests: Arc<Mutex<Vec<Request>>>,
}
impl Mock {
    fn serve(respond: impl Fn(&Request) -> (u16, Value) + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(vec![]));
        let (log, respond): (_, Arc<Respond>) = (requests.clone(), Arc::new(respond));
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let (log, respond) = (log.clone(), respond.clone());
                std::thread::spawn(move || connection(stream, &log, &*respond));
            }
        });
        Self { url, requests }
    }
    fn requests(&self) -> Vec<Request> {
        self.requests.lock().unwrap().clone()
    }
}
fn connection(stream: TcpStream, log: &Mutex<Vec<Request>>, respond: &Respond) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut writer = stream;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            return;
        }
        let path = line
            .split_whitespace()
            .nth(1)
            .unwrap_or_default()
            .to_owned();
        let mut headers = HashMap::new();
        loop {
            let mut header = String::new();
            reader.read_line(&mut header).unwrap();
            let header = header.trim_end();
            if header.is_empty() {
                break;
            }
            if let Some((k, v)) = header.split_once(':') {
                headers.insert(k.trim().to_lowercase(), v.trim().to_owned());
            }
        }
        let length = headers
            .get("content-length")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let mut body = vec![0; length];
        reader.read_exact(&mut body).unwrap();
        let request = Request {
            path,
            authorization: headers.get("authorization").cloned(),
            body: serde_json::from_slice(&body).unwrap_or(Value::Null),
        };
        let (status, reply) = respond(&request);
        log.lock().unwrap().push(request);
        let text = reply.to_string();
        let head = format!(
            "HTTP/1.1 {status} Mock\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            text.len()
        );
        if writer.write_all(head.as_bytes()).is_err() || writer.write_all(text.as_bytes()).is_err()
        {
            return;
        }
    }
}
/// Jev as documented: a Noul for yes/no questions, a Choice otherwise. Graspable when the
/// narrow side fits 80 mm and the object is light; the category comes from its name.
fn jev(version: &'static str) -> impl Fn(&Request) -> (u16, Value) {
    move |request| {
        let obj = &request.body["state"]["obj"];
        let number = |field: &str| obj[field].as_f64().unwrap_or(0.0);
        let narrow = number("width").min(number("depth"));
        let name = obj["name"].as_str().unwrap_or("");
        let mut answers = Map::new();
        for (key, question) in request.body["questions"].as_object().unwrap() {
            let answer = if question["type"] == "noul" {
                json!({"type": "noul", "noul": if narrow <= 80.0 && number("mass") <= 740.0 { 0.96 } else { 0.03 }})
            } else {
                let options: Vec<&String> =
                    question["criteria"].as_object().unwrap().keys().collect();
                let best = [
                    ("mug", "cup"),
                    ("box", "box"),
                    ("brick", "box"),
                    ("bottle", "bottle"),
                    ("vase", "bottle"),
                    ("duck", "toy"),
                ]
                .iter()
                .find(|(word, _)| name.contains(word))
                .map_or("toy", |(_, kind)| kind);
                let probabilities: Map<String, Value> = options
                    .iter()
                    .map(|o| {
                        (
                            (*o).clone(),
                            json!(if o.as_str() == best { 0.94 } else { 0.02 }),
                        )
                    })
                    .collect();
                json!({"type": "choice", "choice": best, "probabilities": probabilities, "confidence": 0.9})
            };
            answers.insert(key.clone(), answer);
        }
        (
            200,
            json!({"model": version, "answers": answers, "usage": {"input_tokens": 300, "output_tokens": 20}}),
        )
    }
}
/// OpenAI Chat Completions with logprobs: the first option letter is likely.
fn openai(tier: &'static str) -> impl Fn(&Request) -> (u16, Value) {
    move |_| {
        let top = json!([
            {"token": "A", "logprob": 0.93f64.ln()},
            {"token": " B", "logprob": 0.05f64.ln()},
            {"token": "The", "logprob": 0.02f64.ln()},
        ]);
        (
            200,
            json!({
                "id": "chatcmpl-test", "object": "chat.completion", "model": "gpt-6-luna", "service_tier": tier,
                "choices": [{"index": 0, "finish_reason": "length",
                    "message": {"role": "assistant", "content": "A"},
                    "logprobs": {"content": [{"token": "A", "logprob": 0.93f64.ln(), "top_logprobs": top}]}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 1},
            }),
        )
    }
}

// --- The grasping example in a scratch copy ------------------------------------------------

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Workspace(PathBuf);
impl Workspace {
    fn grasping() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "sway-backends-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/grasping");
        std::fs::create_dir_all(dir.join("models")).unwrap();
        for file in [
            "main.sway",
            "objects.sway",
            "sway.toml",
            "grasping.judge.json",
            "labelled.jsonl",
            "models/graspable.onnx",
            "models/category.onnx",
        ] {
            std::fs::copy(example.join(file), dir.join(file)).unwrap();
        }
        Self(dir)
    }
    fn path(&self, file: &str) -> String {
        self.0.join(file).to_str().unwrap().to_owned()
    }
    fn edit(&self, file: &str, from: &str, to: &str) {
        let text = std::fs::read_to_string(self.0.join(file)).unwrap();
        assert!(text.contains(from), "{file} does not contain {from}");
        std::fs::write(self.0.join(file), text.replacen(from, to, 1)).unwrap();
    }
    fn append(&self, file: &str, text: &str) {
        let old = std::fs::read_to_string(self.0.join(file)).unwrap();
        std::fs::write(self.0.join(file), old + text).unwrap();
    }
    fn sway(&self, args: &[&str], env: &[(&str, &str)]) -> Output {
        let mut command = Command::new(env!("CARGO_BIN_EXE_sway"));
        command.args(args).current_dir(&self.0);
        for key in [
            "TYPESAFE_API_KEY",
            "TYPESAFE_BASE_URL",
            "OPENAI_API_KEY",
            "OPENAI_BASE_URL",
        ] {
            command.env_remove(key);
        }
        command.envs(env.iter().copied()).output().unwrap()
    }
    fn run(&self, judge: &str, env: &[(&str, &str)]) -> Output {
        self.sway(&["run", &self.path("main.sway"), "--judge", judge], env)
    }
    fn records(&self, trace: &str) -> Vec<Value> {
        std::fs::read_to_string(self.0.join(trace))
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
fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}
fn jev_env(mock: &Mock) -> [(&'static str, String); 2] {
    [
        ("TYPESAFE_BASE_URL", mock.url.clone()),
        ("TYPESAFE_API_KEY", "test-key".into()),
    ]
}
fn env<'a>(pairs: &'a [(&'static str, String)]) -> Vec<(&'static str, &'a str)> {
    pairs.iter().map(|(k, v)| (*k, v.as_str())).collect()
}

const COMMON: &str = "blue mug: pick, sort into Category.cup\nstorage box: leave it\nwater bottle: pick, sort into Category.bottle\nrubber duck: pick, sort into Category.toy\n";

#[test]
fn m3_exit_one_program_on_scripted_local_and_cloud_backends() {
    let ws = Workspace::grasping();
    assert_eq!(
        stdout(&ws.run("script", &[])),
        format!(
            "{COMMON}tall vase: look closer, p(yes) = 40%\nbrick: pick, put in the review bin\n"
        )
    );
    assert_eq!(
        stdout(&ws.run("local", &[])),
        format!("{COMMON}tall vase: look closer, p(yes) = 52%\nbrick: look closer, p(yes) = 86%\n")
    );
    let mock = Mock::serve(jev("jev-1.13.0"));
    let vars = jev_env(&mock);
    assert_eq!(
        stdout(&ws.run("jev", &env(&vars))),
        format!("{COMMON}tall vase: leave it\nbrick: pick, sort into Category.box\n")
    );
}

#[test]
fn m3_exit_a_cloud_run_replays_offline_and_edits_diverge() {
    let ws = Workspace::grasping();
    let mock = Mock::serve(jev("jev-1.13.0"));
    let vars = jev_env(&mock);
    let recorded = ws.sway(
        &[
            "run",
            &ws.path("main.sway"),
            "--judge",
            "jev",
            "--trace",
            &ws.path("run.jsonl"),
        ],
        &env(&vars),
    );
    let expected = stdout(&recorded);
    let sent = mock.requests().len();
    // No key, no server address: replay needs neither.
    let replay = |ws: &Workspace| {
        ws.sway(
            &["replay", &ws.path("main.sway"), &ws.path("run.jsonl")],
            &[],
        )
    };
    assert_eq!(stdout(&replay(&ws)), expected);
    assert_eq!(
        mock.requests().len(),
        sent,
        "replay must not use the network"
    );
    for (file, from, to, message) in [
        (
            "main.sway",
            "policy strict = 0.9",
            "policy strict = 0.97",
            "led to 'unsure' but the trace recorded 'yes'",
        ),
        // A judgment is a question only once it is used: bind and read one first.
        (
            "main.sway",
            "let grasp = graspable(obj)",
            "print(category(obj).p(cup))\n  let grasp = graspable(obj)",
            "asks 'category' where the trace recorded 'graspable'",
        ),
        (
            "sway.toml",
            "Which kind of household object",
            "Which kind of kitchen object",
            "question 'category' changed",
        ),
        (
            "objects.sway",
            "\"blue mug\", 80.0",
            "\"blue mug\", 81.0",
            "'graspable' is asked about",
        ),
        (
            "objects.sway",
            "    Object(\"brick\", 78.0, 60.0, 90.0, 735.0, false),\n",
            "",
            "the program ended after",
        ),
    ] {
        let ws2 = Workspace::grasping();
        std::fs::copy(ws.0.join("run.jsonl"), ws2.0.join("run.jsonl")).unwrap();
        ws2.edit(file, from, to);
        let output = replay(&ws2);
        assert_eq!(output.status.code(), Some(3), "{from}: {}", stderr(&output));
        assert!(stderr(&output).contains("R007"), "{}", stderr(&output));
        assert!(
            stderr(&output).contains(message),
            "{from}: {}",
            stderr(&output)
        );
    }
}

#[test]
fn escalation_sends_only_undecided_questions_to_the_cloud() {
    let ws = Workspace::grasping();
    let mock = Mock::serve(jev("jev-1.13.0"));
    let vars = jev_env(&mock);
    let output = ws.sway(
        &[
            "run",
            &ws.path("main.sway"),
            "--judge",
            "local,jev",
            "--trace",
            &ws.path("t.jsonl"),
        ],
        &env(&vars),
    );
    assert_eq!(
        stdout(&output),
        format!("{COMMON}tall vase: leave it\nbrick: pick, sort into Category.box\n")
    );
    // The startup check and latency probe, then only the two objects the local model was
    // unsure about.
    let requests = mock.requests();
    assert_eq!(requests.len(), 4);
    let names: Vec<&str> = requests[2..]
        .iter()
        .map(|r| r.body["state"]["obj"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["tall vase", "brick"]);
    let records = ws.records("t.jsonl");
    let vase = records
        .iter()
        .find(|r| r["subject"].as_str().unwrap().contains("tall vase"))
        .unwrap();
    assert_eq!(vase["backend"], "jev");
    assert_eq!(vase["model"], "jev-1.13.0");
    let results: Vec<&str> = vase["attempts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["result"].as_str().unwrap())
        .collect();
    assert_eq!(results, ["undecided", "decisive"]);
    // The brick's category is decided locally, before the cloud is asked.
    let brick = records
        .iter()
        .filter(|r| r["subject"].as_str().unwrap().contains("brick"))
        .nth(1)
        .unwrap();
    assert_eq!(
        (brick["predicate"].as_str(), brick["backend"].as_str()),
        (Some("category"), Some("local"))
    );
}

#[test]
fn jev_requests_follow_the_api_and_fan_out() {
    let ws = Workspace::grasping();
    let mock = Mock::serve(jev("jev-1.13.0"));
    let vars = jev_env(&mock);
    let output = ws.sway(
        &[
            "run",
            &ws.path("main.sway"),
            "--judge",
            "jev",
            "--trace",
            &ws.path("t.jsonl"),
        ],
        &env(&vars),
    );
    stdout(&output);
    let requests = mock.requests();
    // A startup check and latency probe, then one request per object: each also answers
    // `category`.
    assert_eq!(requests.len(), 8);
    let first = &requests[2];
    assert_eq!(first.path, "/v1/systemone");
    assert_eq!(first.authorization.as_deref(), Some("Bearer test-key"));
    assert_eq!(first.body["model"], "jev-1.13.0");
    assert_eq!(
        first.body["state"],
        json!({"obj": {"name": "blue mug", "width": 80.0, "height": 95.0, "depth": 80.0, "mass": 300.0, "hollow": true}})
    );
    assert_eq!(
        first.body["questions"]["graspable"],
        json!({
            "type": "noul",
            "instructions": "Can a parallel gripper that opens to 80 mm pick up `obj` and lift it securely? Sizes are in millimetres and mass in grams.",
            "criteria": {
                "true": "Its narrowest side fits between the fingers and it is light enough to lift.",
                "false": "It is too wide or too heavy for the gripper.",
            },
        })
    );
    assert_eq!(
        first.body["questions"]["category"],
        json!({
            "type": "choice",
            "instructions": "Which kind of household object is `obj`?",
            "criteria": {"cup": null, "box": null, "bottle": null, "toy": null},
        })
    );
    let records = ws.records("t.jsonl");
    let categories: Vec<&Value> = records
        .iter()
        .filter(|r| r["predicate"] == "category")
        .collect();
    assert_eq!(categories.len(), 4);
    assert!(categories
        .iter()
        .all(|r| r["cached"] == true && r["model"] == "jev-1.13.0"));
}

#[test]
fn openai_asks_for_one_token_and_reads_logprobs() {
    let ws = Workspace::grasping();
    let mock = Mock::serve(openai("priority"));
    let vars = [
        ("OPENAI_BASE_URL", mock.url.clone()),
        ("OPENAI_API_KEY", "sk-test".into()),
    ];
    let output = ws.sway(
        &[
            "run",
            &ws.path("main.sway"),
            "--judge",
            "openai",
            "--trace",
            &ws.path("t.jsonl"),
        ],
        &env(&vars),
    );
    // Every question gets "A" (yes, cup) with probability 0.93 / 0.98.
    let text = stdout(&output);
    assert_eq!(text.lines().count(), 6);
    assert!(
        text.lines()
            .all(|l| l.ends_with("pick, sort into Category.cup")),
        "{text}"
    );
    assert!(stderr(&output).is_empty(), "{}", stderr(&output));
    let request = &mock.requests()[2];
    assert_eq!(request.path, "/v1/chat/completions");
    assert_eq!(request.authorization.as_deref(), Some("Bearer sk-test"));
    let body = &request.body;
    assert_eq!(
        (
            &body["model"],
            &body["max_completion_tokens"],
            &body["logprobs"],
            &body["top_logprobs"],
            &body["reasoning_effort"],
            &body["service_tier"]
        ),
        (
            &json!("gpt-6-luna"),
            &json!(1),
            &json!(true),
            &json!(20),
            &json!("none"),
            &json!("fast")
        )
    );
    let prompt = body["messages"][0]["content"].as_str().unwrap();
    assert_eq!(body["messages"][0]["role"], "developer");
    assert!(
        prompt.contains("A. yes: Its narrowest side fits")
            && prompt.contains("B. no: It is too wide"),
        "{prompt}"
    );
    assert_eq!(
        serde_json::from_str::<Value>(body["messages"][1]["content"].as_str().unwrap()).unwrap()
            ["obj"]["name"],
        "blue mug"
    );
    let record = &ws.records("t.jsonl")[0];
    let yes = record["distribution"][0][1].as_f64().unwrap();
    assert!((yes - 0.93 / 0.98).abs() < 1e-9, "{yes}");
}

#[test]
fn startup_checks_versions_keys_and_offline_mode() {
    let ws = Workspace::grasping();
    // A model that moved on: refused before the program runs, with the fix spelled out.
    let moved = Mock::serve(jev("jev-1.14.0"));
    let vars = jev_env(&moved);
    let output = ws.run("jev", &env(&vars));
    assert_eq!(output.status.code(), Some(4));
    assert!(
        stderr(&output).contains("J002")
            && stderr(&output).contains("pins jev-1.13.0 but jev-1.14.0 answered"),
        "{}",
        stderr(&output)
    );
    assert!(output.stdout.is_empty());
    ws.edit(
        "sway.toml",
        "model = \"jev-1.13.0\"",
        "model = \"jev-1.13.0\"\nallow_version_change = true",
    );
    assert!(stdout(&ws.run("jev", &env(&vars))).contains("brick: pick"));
    // No key.
    let output = ws.run("jev", &[]);
    assert_eq!(output.status.code(), Some(4));
    assert!(
        stderr(&output).contains("TYPESAFE_API_KEY is not set"),
        "{}",
        stderr(&output)
    );
    // Offline refuses network backends before contacting anything.
    let quiet = Mock::serve(jev("jev-1.13.0"));
    let vars = jev_env(&quiet);
    ws.edit("sway.toml", "[judge]\n", "[judge]\noffline = true\n");
    let output = ws.run("jev", &env(&vars));
    assert_eq!(output.status.code(), Some(4));
    assert!(
        stderr(&output).contains("offline = true, which forbids the network backend 'jev'"),
        "{}",
        stderr(&output)
    );
    assert!(quiet.requests().is_empty());
    assert_eq!(stdout(&ws.run("local", &[])).lines().count(), 6);
    // Unknown backends are usage errors.
    let output = ws.run("mystery", &[]);
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("unknown judge backend 'mystery'"));
}

#[test]
fn a_downgraded_service_tier_is_a_warning() {
    let ws = Workspace::grasping();
    let mock = Mock::serve(openai("default"));
    let vars = [
        ("OPENAI_BASE_URL", mock.url.clone()),
        ("OPENAI_API_KEY", "sk-test".into()),
    ];
    let output = ws.run("openai", &env(&vars));
    assert_eq!(output.status.code(), Some(0));
    let err = stderr(&output);
    assert!(
        err.contains("W020")
            && err.contains("service tier 'fast' was requested but 'default' served"),
        "{err}"
    );
}

#[test]
fn backend_errors_fall_through_to_unsure() {
    let ws = Workspace::grasping();
    // Healthy for the startup check and probe, overloaded afterwards.
    let calls = AtomicU64::new(0);
    let healthy = jev("jev-1.13.0");
    let mock = Mock::serve(move |r| {
        if calls.fetch_add(1, Ordering::Relaxed) < 2 {
            healthy(r)
        } else {
            (
                529,
                json!({"error": {"type": "overloaded", "message": "TypeSafe is temporarily overloaded"}}),
            )
        }
    });
    let vars = jev_env(&mock);
    let output = ws.sway(
        &[
            "run",
            &ws.path("main.sway"),
            "--judge",
            "jev",
            "--trace",
            &ws.path("t.jsonl"),
        ],
        &env(&vars),
    );
    let text = stdout(&output);
    assert!(
        text.lines().all(|l| l.contains("look closer, p(yes) = 0%")),
        "{text}"
    );
    let record = &ws.records("t.jsonl")[0];
    assert_eq!(record["backend"], "none");
    let result = record["attempts"][0]["result"].as_str().unwrap();
    assert!(
        result.starts_with("error: HTTP 529: ") && result.contains("temporarily overloaded"),
        "{result}"
    );
}

#[test]
fn calibrate_reports_accuracy_thresholds_and_temperature() {
    let ws = Workspace::grasping();
    let output = ws.sway(
        &[
            "calibrate",
            &ws.path("main.sway"),
            "--judge",
            "local",
            "--data",
            &ws.path("labelled.jsonl"),
            "--precision",
            "0.9",
        ],
        &[],
    );
    let report = stdout(&output);
    for expected in [
        "Calibration of judge backend 'local' on 120 examples",
        "graspable",
        "category",
        "all ",
        "Reliability",
        "reaches precision 0.9",
        "Temperature scaling: T = ",
    ] {
        assert!(report.contains(expected), "{expected}\n{report}");
    }
    let bad = ws.path("bad.jsonl");
    std::fs::write(
        &bad,
        "{\"question\": \"graspable\", \"arguments\": {\"obj\": {}}, \"answer\": \"maybe\"}\n",
    )
    .unwrap();
    let output = ws.sway(
        &[
            "calibrate",
            &ws.path("main.sway"),
            "--judge",
            "local",
            "--data",
            &bad,
        ],
        &[],
    );
    assert_eq!(output.status.code(), Some(4));
    assert!(
        stderr(&output).contains("'maybe' is not an answer of graspable"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn the_local_backend_skips_judges_it_has_no_model_for() {
    let ws = Workspace::grasping();
    ws.append(
        "main.sway",
        "judge fragile(obj: Object) -> ~(yes | no)\nprint(fragile(table()[0]).p(yes))\n",
    );
    let output = ws.sway(
        &[
            "run",
            &ws.path("main.sway"),
            "--judge",
            "local,script",
            "--trace",
            &ws.path("t.jsonl"),
        ],
        &[],
    );
    assert!(stdout(&output).ends_with("0.5\n"));
    let records = ws.records("t.jsonl");
    let fragile = records.last().unwrap();
    let results: Vec<&str> = fragile["attempts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["result"].as_str().unwrap())
        .collect();
    assert_eq!(results, ["skipped", "decisive"]);
    assert_eq!(fragile["backend"], "script");
}

/// Live runs against the real services, for when keys are available:
///   TYPESAFE_API_KEY=... cargo test --test backends -- --ignored live_jev --nocapture
///   OPENAI_API_KEY=... cargo test --test backends -- --ignored live_openai --nocapture
/// They escalate from the local model and print each network question's latency.
fn live(backend: &str, key_var: &'static str) {
    let key = std::env::var(key_var).unwrap_or_else(|_| panic!("set {key_var}"));
    let ws = Workspace::grasping();
    let chain = format!("local,{backend}");
    let output = ws.sway(
        &[
            "run",
            &ws.path("main.sway"),
            "--judge",
            &chain,
            "--trace",
            &ws.path("live.jsonl"),
        ],
        &[(key_var, key.as_str())],
    );
    println!("{}{}", stdout(&output), stderr(&output));
    for record in ws.records("live.jsonl") {
        if record["backend"] == backend {
            println!(
                "{} about {}: {} ms, model {}, distribution {}",
                record["predicate"],
                record["subject"],
                record["latency_ms"],
                record["model"],
                record["distribution"]
            );
        }
    }
    let replay = ws.sway(
        &["replay", &ws.path("main.sway"), &ws.path("live.jsonl")],
        &[],
    );
    assert_eq!(stdout(&replay), stdout(&output));
}
#[test]
#[ignore = "needs TYPESAFE_API_KEY and network access"]
fn live_jev() {
    live("jev", "TYPESAFE_API_KEY");
}
#[test]
#[ignore = "needs OPENAI_API_KEY and network access"]
fn live_openai() {
    live("openai", "OPENAI_API_KEY");
}
