//! M2: judged values, judge declarations, policies and the tier checker.
use std::{
    cell::Cell,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};
use sway::{
    check::check,
    diag::{Diagnostic, Severity},
    interp::Interpreter,
    parser::parse,
    runtime::{Distribution, Judge, ScriptedJudge},
};

/// (question, subject, distribution)
type Entry = (&'static str, &'static str, Vec<(&'static str, f64)>);
/// Answers from a fixed table keyed by (question, subject) and counts every question asked.
struct Table {
    answers: Vec<Entry>,
    asked: Cell<usize>,
}
impl Table {
    fn new(answers: Vec<Entry>) -> Self {
        Self {
            answers,
            asked: Cell::new(0),
        }
    }
}
impl Judge for Table {
    fn judge(&self, subject: &str, predicate: &str, answers: &[&str]) -> Distribution {
        self.asked.set(self.asked.get() + 1);
        let entry = self
            .answers
            .iter()
            .find(|(q, s, _)| *q == predicate && *s == subject);
        Distribution(
            answers
                .iter()
                .map(|a| {
                    let p = entry
                        .and_then(|(_, _, d)| d.iter().find(|(name, _)| name == a))
                        .map_or(0.0, |(_, p)| *p);
                    ((*a).to_owned(), p)
                })
                .collect(),
        )
    }
}
fn errors(src: &str) -> Vec<Diagnostic> {
    check(&parse(src).unwrap())
        .into_iter()
        .filter(|d| d.severity == Severity::Error)
        .collect()
}
fn run_with(judge: &impl Judge, src: &str) -> String {
    let program = parse(src).unwrap();
    let errors: Vec<_> = check(&program)
        .into_iter()
        .filter(|d| d.severity == Severity::Error)
        .collect();
    assert!(errors.is_empty(), "{errors:#?}");
    let mut out = vec![];
    Interpreter::new(judge, &mut out).run(&program).unwrap();
    String::from_utf8(out).unwrap()
}

#[test]
fn twenty_tier_violations_are_rejected_with_code_and_span() {
    let manifest: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/tiers/cases.json")).unwrap();
    let cases = manifest.as_array().unwrap();
    assert_eq!(cases.len(), 20);
    for case in cases {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/tiers")
            .join(case["file"].as_str().unwrap());
        let source = std::fs::read_to_string(&path).unwrap();
        let errors = errors(&source);
        let start = case["start"].as_u64().unwrap() as usize;
        let end = case["end"].as_u64().unwrap() as usize;
        // Each program breaks exactly one rule, and only that rule is reported.
        assert_eq!(errors.len(), 1, "{}: {errors:#?}", path.display());
        assert_eq!(
            Some(errors[0].code),
            case["code"].as_str(),
            "{}",
            path.display()
        );
        assert_eq!(errors[0].span, Some(start..end), "{}", path.display());
        assert!(errors[0].help.is_some(), "{}", path.display());
    }
}

#[test]
fn judged_values_are_asked_once_and_only_when_used() {
    let judge = Table::new(vec![(
        "graspable",
        "mug",
        vec![("yes", 0.95), ("no", 0.05)],
    )]);
    let src = r#"
        judge graspable(name: Str) -> ~(yes | no)
        let unused = graspable("never asked")
        let g = graspable("mug")
        let copy = g
        decide g {
          yes (>= 0.9) -> print("grasp")
          unsure -> print("look")
        }
        print(copy.p(yes))
        print(g)
    "#;
    assert_eq!(
        run_with(&judge, src),
        "grasp\n0.95\n~{yes: 0.95, no: 0.05}\n"
    );
    assert_eq!(judge.asked.get(), 1);
}

#[test]
fn any_arm_binds_the_first_answer_that_clears_its_threshold() {
    // Scripted probabilities are not normalized, so two answers can clear 0.5.
    let judge = Table::new(vec![
        ("category", "a", vec![("box", 0.6), ("toy", 0.7)]),
        ("category", "b", vec![("cup", 0.3), ("toy", 0.3)]),
    ]);
    let src = r#"
        import str.{from}
        enum Category { cup, box, bottle, toy }
        judge category(name: Str) -> ~Category
        policy loose = 0.5
        let shelf = { cup: 1, box: 2, bottle: 3, toy: 4 }
        for name in ["a", "b"] {
          let result = decide category(name) {
            toy (>= 0.99) -> "certainly a toy"
            any c (>= loose) -> from(c) + " on shelf " + from(shelf[c])
            unsure -> "review"
          }
          print(result)
        }
    "#;
    assert_eq!(run_with(&judge, src), "Category.box on shelf 2\nreview\n");
}

#[test]
fn exact_answers_are_certain_judgments() {
    let judge = Table::new(vec![]);
    let src = r#"
        enum Category { cup, box }
        judge category(name: Str) -> ~Category
        fn known(name: Str) -> ~Category {
          if name == "mug" { return Category.cup }
          return category(name)
        }
        print(known("mug").p(cup))
        print(decide known("mug") { box (>= 0.5) -> 1, cup (>= 1.0) -> 2, unsure -> 3 })
        print(decide known("crate") { any c (>= 0.5) -> 1, unsure -> 3 })
    "#;
    assert_eq!(run_with(&judge, src), "1\n2\n3\n");
    assert_eq!(judge.asked.get(), 1);
}

#[test]
fn top_returns_the_most_likely_answer_with_a_warning() {
    let judge = Table::new(vec![("category", "x", vec![("box", 0.4), ("toy", 0.4)])]);
    let src = r#"
        enum Category { cup, box, bottle, toy }
        judge category(name: Str) -> ~Category
        let best = category("x").top()
        print(best == Category.box)
    "#;
    let diagnostics = check(&parse(src).unwrap());
    assert_eq!(diagnostics.len(), 1);
    assert_eq!(diagnostics[0].code, "W010");
    assert_eq!(diagnostics[0].severity, Severity::Warning);
    let needle = "category(\"x\").top()";
    let start = src.find(needle).unwrap();
    assert_eq!(diagnostics[0].span, Some(start..start + needle.len()));
    // Ties go to the first answer in declaration order.
    assert_eq!(run_with(&judge, src), "true\n");
}

#[test]
fn judge_declarations_read_v0_judge_scripts() {
    let judge = ScriptedJudge::from_file(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/primes.judge.json"),
    )
    .unwrap();
    let src = r#"
        import str.{from}
        judge prime(n: Int) -> ~(yes | no)
        for n in 1..21 {
          decide prime(n) {
            yes (>= 0.95) -> print(n)
            no (>= 0.95) -> skip
            unsure -> print("unsure " + from(n))
          }
        }
    "#;
    assert_eq!(
        run_with(&judge, src),
        "unsure 2\n3\n5\n7\nunsure 9\n11\n13\nunsure 15\n17\n19\n"
    );
}

#[test]
fn judged_values_flow_through_types() {
    for src in [
        // A ~T binds, passes and returns as a value, also inside collections.
        "enum C { a, b } judge q(x: Int) -> ~C fn f(v: ~C) -> ~C { return v } let xs: List<~C> = [q(1), f(q(2))] print(xs)",
        // Exact answers are accepted where judgments are expected.
        "enum C { a, b } fn f(v: ~C) -> Float { return v.p(a) } print(f(C.a))",
        // An optional judgment: `~C?` is `(~C)?`.
        "enum C { a, b } judge q(x: Int) -> ~C let maybe: ~C? = Some(q(1)) print(match maybe { Some(v) -> v.p(a), None -> 0.0 })",
        // Probabilities and decisions are exact; policies are Floats.
        "judge q(x: Int) -> ~(yes | no) policy strict = 0.9 let p: Float = q(1).p(yes) + strict print(p)",
        // Qualified labels name the answer enum.
        "enum C { a, b } judge q(x: Int) -> ~C print(q(1).p(C.a))",
        // Judge parameters can be records and enums.
        "enum Shape { round, flat } struct Obj { id: Int, shape: Shape } judge q(o: Obj, n: List<Int>) -> ~(yes | no) let g = q(Obj(1, Shape.round), [1]) print(g)",
        // A decide whose arms all return ends the function.
        "judge q(x: Int) -> ~(yes | no) fn f(x: Int) -> Int { decide q(x) { yes (>= 0.9) -> return 1 unsure -> return 0 } }",
        // Answer enums may be declared after the judge that uses them.
        "judge q(x: Int) -> ~Later enum Later { a, b } print(q(1).p(a))",
    ] {
        assert_eq!(errors(src), vec![], "{src}");
    }
}

#[test]
fn decision_rules_apply_to_judged_decisions() {
    for (src, code, needle) in [
        (
            "judge q(x: Int) -> ~(yes | no) decide q(1) { yes (>= 0.9) -> skip }",
            "E001",
            "decide q(1)",
        ),
        (
            "judge q(x: Int) -> ~(yes | no) let v = decide q(1) { yes (>= 1.5) -> 1, unsure -> 0 }",
            "E002",
            "1.5",
        ),
        ("policy loose = 1.5", "E002", "1.5"),
        (
            "judge q(x: Int) -> ~(yes | no) decide q(1) { yes (>= 0.9) -> skip yes (>= 0.5) -> skip unsure -> skip }",
            "E003",
            "yes (>= 0.5)",
        ),
        (
            "judge q(x: Int) -> ~(yes | no) decide q(1) { yes (>= missing) -> skip unsure -> skip }",
            "E004",
            "missing",
        ),
        ("fn f() { policy inner = 0.9 }", "E014", "inner"),
        ("enum C { a } judge q(x: Int) -> C", "E015", "C"),
        ("judge q(x: Int) -> ~(yes | yes)", "E015", "~(yes | yes)"),
        ("judge q(callback: fn(Int) -> Int) -> ~(yes | no)", "E016", "callback"),
        (
            "judge q(x: Int) -> ~(yes | no) let v = decide q(1) { yes (>= 0.9) -> 1, unsure -> \"no\" }",
            "T001",
            "\"no\"",
        ),
        ("policy p = 0.9 policy p = 0.8", "T009", "p = 0.8"),
    ] {
        let errors = errors(src);
        assert_eq!(errors.len(), 1, "{src}: {errors:#?}");
        assert_eq!(errors[0].code, code, "{src}");
        let start = src.rfind(needle).unwrap();
        let span = errors[0].span.clone().unwrap();
        assert_eq!(span.start, start, "{src}: {errors:#?}");
        if code != "E003" && code != "T009" {
            assert_eq!(span.end, start + needle.len(), "{src}");
        }
    }
}

#[test]
fn v0_decide_subjects_must_be_exact() {
    let errors = errors("judge q(x: Int) -> ~(yes | no) decide q(1) is p { unsure -> skip }");
    assert_eq!(errors.len(), 1);
    assert_eq!(errors[0].code, "E010");
}

#[test]
fn judged_decisions_are_traced_with_their_question() {
    let judge = Table::new(vec![("category", "{id: 7}", vec![("toy", 0.97)])]);
    let src = "enum C { cup, toy }\nstruct O { id: Int }\njudge category(o: O) -> ~C\nprint(decide category(O(7)) { any c (>= 0.9) -> 1, unsure -> 0 })";
    let program = parse(src).unwrap();
    let mut out = vec![];
    let mut trace = vec![];
    Interpreter::new(&judge, &mut out)
        .with_source(src)
        .with_trace(Box::new(&mut trace))
        .run(&program)
        .unwrap();
    assert_eq!(out, b"1\n");
    let record: serde_json::Value = serde_json::from_slice(&trace).unwrap();
    assert_eq!(
        record,
        serde_json::json!({
            "kind": "judgment",
            "seq": 0,
            "line": 4,
            "predicate": "category",
            "subject": "{id: 7}",
            "arguments": {"o": {"id": 7}},
            "answers": ["cup", "toy"],
            "schema": record["schema"],
            "inputs": record["inputs"],
            "backend": "judge",
            "model": null,
            "latency_ms": record["latency_ms"],
            "cached": false,
            "attempts": [],
            "within_ms": null,
            "late": false,
            "distribution": [["cup", 0.0], ["toy", 0.97]],
            "chosen": "toy",
        })
    );
    for fingerprint in [&record["schema"], &record["inputs"]] {
        let hex = fingerprint.as_str().unwrap();
        assert!(
            hex.len() == 16 && hex.chars().all(|c| c.is_ascii_hexdigit()),
            "{hex}"
        );
    }
    assert!(record["latency_ms"].as_f64().unwrap() >= 0.0);
}

#[test]
fn policies_can_be_overridden_by_the_embedding_program() {
    let judge = Table::new(vec![("q", "1", vec![("yes", 0.85)])]);
    let src = "judge q(x: Int) -> ~(yes | no) policy strict = 0.8 print(decide q(1) { yes (>= strict) -> \"yes\", unsure -> \"unsure\" })";
    let program = parse(src).unwrap();
    for (policies, expected) in [
        (vec![], "yes\n"),
        (vec![("strict".to_owned(), 0.9)], "unsure\n"),
    ] {
        let mut out = vec![];
        Interpreter::new(&judge, &mut out)
            .with_policies(policies)
            .run(&program)
            .unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), expected);
    }
}

// --- CLI and project configuration -------------------------------------------------------

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);
struct Workspace(PathBuf);
impl Workspace {
    /// A copy of examples/sorting without its sway.toml.
    fn sorting() -> Self {
        let path = std::env::temp_dir().join(format!(
            "sway-judged-{}-{}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/sorting");
        for file in [
            "main.sway",
            "objects.sway",
            "questions.sway",
            "sorting.judge.json",
        ] {
            std::fs::copy(example.join(file), path.join(file)).unwrap();
        }
        Self(path)
    }
    fn config(&self, text: &str) {
        std::fs::write(self.0.join("sway.toml"), text).unwrap();
    }
    fn run(&self) -> Output {
        sway(&[
            "run",
            self.0.join("main.sway").to_str().unwrap(),
            "--judge-script",
            self.0.join("sorting.judge.json").to_str().unwrap(),
        ])
    }
}
impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn sway(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sway"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn sorting_example_runs_on_the_scripted_judge() {
    let output = sway(&[
        "run",
        "examples/sorting/main.sway",
        "--judge-script",
        "examples/sorting/sorting.judge.json",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        include_str!("../examples/sorting/expected.txt")
    );
}

#[test]
fn sway_toml_sets_policy_thresholds() {
    let ws = Workspace::sorting();
    // Without sway.toml the source default (0.8) applies: nothing goes to review.
    let output = ws.run();
    assert_eq!(output.status.code(), Some(0));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.starts_with("strict policy: 0.8\n"), "{text}");
    assert!(text.contains("cardboard box -> Category.box bin"), "{text}");
    assert!(
        text.contains("glass bottle -> Category.bottle bin"),
        "{text}"
    );
    // A stricter project setting sends every object below 0.99 elsewhere.
    ws.config("[policies]\nstrict = 0.99\n");
    let text = String::from_utf8(ws.run().stdout).unwrap();
    assert!(text.contains("blue mug: unsure"), "{text}");
    assert!(text.contains("rubber duck: unsure"), "{text}");
    ws.config("[policies]\nstrict = 1\n");
    assert!(String::from_utf8(ws.run().stdout)
        .unwrap()
        .starts_with("strict policy: 1\n"));
}

#[test]
fn invalid_sway_toml_is_a_configuration_error() {
    let ws = Workspace::sorting();
    for (text, message) in [
        (
            "[policies]\nstrict = 1.5\n",
            "must be a number in (0.0, 1.0]",
        ),
        (
            "[policies]\nstrict = \"high\"\n",
            "must be a number in (0.0, 1.0]",
        ),
        (
            "[policies]\nlenient = 0.5\n",
            "policy 'lenient' is not declared",
        ),
        ("[robots]\nlocal = true\n", "unknown field `robots`"),
        ("policies = 3\n", "invalid type"),
        ("offline = true\n", "unknown field `offline`"),
        ("[policies\n", "sway.toml"),
        (
            "[judges.nope]\ninstructions = \"x\"\n",
            "judge 'nope' is not declared",
        ),
        ("[judges.category]\nprompt = \"x\"\n", "unknown field `prompt`"),
        ("[backends.fast]\nkind = \"warp\"\n", "unknown variant `warp`"),
        ("[backends.j]\nkind = \"jev\"\nmodle = \"x\"\n", "unknown field `modle`"),
        (
            "[backends.j]\nkind = \"jev\"\nservice_tier = \"fast\"\n",
            "service_tier is an OpenAI setting",
        ),
        (
            "[backends.o]\nkind = \"openai\"\nservice_tier = \"turbo\"\n",
            "unknown service_tier 'turbo'",
        ),
        (
            "[backends.l]\nkind = \"local\"\n[backends.l.judges.nope]\nmodel = \"m.onnx\"\ninputs = []\n",
            "judge 'nope' is not declared",
        ),
        (
            "[judge]\nchain = [\"cloud\"]\n",
            "neither a [backends.cloud] table nor a built-in backend",
        ),
        ("[judge]\nchain = []\n", "must name at least one backend"),
        (
            "[judge]\noffline = true\nchain = [\"jev\"]\n",
            "offline = true forbids the network backend 'jev'",
        ),
    ] {
        ws.config(text);
        for command in ["check", "run"] {
            let output = if command == "run" {
                ws.run()
            } else {
                sway(&["check", ws.0.join("main.sway").to_str().unwrap()])
            };
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(2), "{text}: {stderr}");
            assert!(stderr.contains("C002"), "{text}: {stderr}");
            assert!(stderr.contains(message), "{text}: {stderr}");
            assert!(output.stdout.is_empty());
        }
    }
}

#[test]
fn top_warning_is_reported_without_failing_the_run() {
    let ws = Workspace::sorting();
    std::fs::write(
        ws.0.join("main.sway"),
        "import objects.{table}\nimport questions.{category}\nimport str.{from}\nprint(from(category(table()[0]).top()))\n",
    )
    .unwrap();
    let output = ws.run();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "{stderr}");
    assert!(stderr.contains("W010"), "{stderr}");
    assert!(stderr.contains("main.sway:4:"), "{stderr}");
    assert_eq!(String::from_utf8(output.stdout).unwrap(), "Category.cup\n");
}

#[test]
fn judge_answers_may_come_from_later_imports() {
    let ws = Workspace::sorting();
    std::fs::write(
        ws.0.join("main.sway"),
        "judge kind(name: Str) -> ~Category\nimport questions.{Category}\nprint(kind(\"x\").p(cup))\n",
    )
    .unwrap();
    let output = sway(&["run", ws.0.join("main.sway").to_str().unwrap()]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "{stderr}");
    // The uniform judge spreads probability over the four imported answers.
    assert_eq!(String::from_utf8(output.stdout).unwrap(), "0.25\n");
}

#[test]
fn policies_are_project_wide_names() {
    let ws = Workspace::sorting();
    std::fs::write(
        ws.0.join("main.sway"),
        "import questions.{strict}\npolicy strict = 0.7\n",
    )
    .unwrap();
    let output = sway(&["check", ws.0.join("main.sway").to_str().unwrap()]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("T009"), "{stderr}");
    assert!(stderr.contains("already declared in questions"), "{stderr}");
}
