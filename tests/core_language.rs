use sway::{
    check::check,
    diag::Severity,
    interp::Interpreter,
    parser::{parse, parse_recovering},
    runtime::UniformJudge,
};
fn run(src: &str) -> String {
    let p = parse(src).unwrap();
    let errors: Vec<_> = check(&p)
        .into_iter()
        .filter(|d| d.severity == Severity::Error)
        .collect();
    assert!(errors.is_empty(), "{errors:#?}");
    let mut out = vec![];
    Interpreter::new(&UniformJudge, &mut out).run(&p).unwrap();
    String::from_utf8(out).unwrap()
}
#[test]
fn recursion_and_forward_calls() {
    assert_eq!(run("fn factorial(n: Int) -> Int { if n <= 1 { return 1 } return n * factorial(n - 1) } print(factorial(6)) print(second()) fn second() -> Int { return 9 }"),"720\n9\n");
}
#[test]
fn returned_closure_captures_lexical_slots() {
    assert_eq!(run("fn adder(n: Int) -> fn(Int) -> Int { return |x| x + n } let f = adder(5) let n = 99 print(f(3))"),"8\n");
}
#[test]
fn captured_assignment_and_shadowing() {
    assert_eq!(
        run("let x = 1 let f: fn(Int) -> Int = |y| x + y x = 4 let x = 100 print(f(2)) print(x)"),
        "6\n100\n"
    );
}
#[test]
fn closures_and_lists() {
    assert_eq!(run("import list.{map, filter, max_by} let values = map([1,2,3], |x| x * 2) print(values) print(filter(values, |x| x > 2)) print(match max_by(values, |x| -x) { Some(v) -> v, None -> 0 })"),"[2, 4, 6]\n[4, 6]\n2\n");
}
#[test]
fn records_and_enums() {
    assert_eq!(run("struct Pose { x: Float, y: Float } enum State { idle, ready(Int) } fn value(s: State) -> Int { return match s { State.idle -> 0, State.ready(v) -> v } } let p: Pose = {x: 1.0, y: 2.0} print(p.x) print(Pose(3.0,4.0).y) print(value(State.ready(7)))"),"1\n4\n7\n");
}
#[test]
fn loops_and_early_returns() {
    assert_eq!(run("fn find() -> Int { let i = 0 while i < 10 { i = i + 1 if i < 3 { continue } if i == 4 { return i } } return 0 } let total = 0 for x in [1,2,3,4] { if x == 3 { break } total = total + x } print(total) print(find())"),"3\n4\n");
}
#[test]
fn optional_and_maps() {
    assert_eq!(run("import map.{new, insert, get, keys} let m: Map<Str, Int> = new() m = insert(m, \"a\", 5) print(match get(m, \"a\") { Some(v) -> v, None -> -1 }) print(keys(m)) let n: Int? = None print(match n { Some(v) -> v, None -> 0 })"),"5\n[a]\n0\n");
}
#[test]
fn result_propagation() {
    assert_eq!(run("import str.{int} fn positive(s: Str) -> Result<Int, Str> { let n = int(s)? if n < 0 { return Err(\"negative\") } return Ok(n) } print(match positive(\"-2\") { Ok(n) -> \"ok\", Err(e) -> e }) print(positive(\"8\")?)"),"negative\n8\n");
}
#[test]
fn parser_reports_multiple_errors() {
    let (_, errors) = parse_recovering("let x = )\nprint(1)\nlet y = ]\nprint(2)");
    assert_eq!(errors.len(), 2);
    assert!(errors.iter().all(|e| e.code == "P001"));
}
#[test]
fn json_is_typed_at_the_boundary() {
    assert_eq!(run("import json.{parse, get, int} let doc = parse(\"{\\\"count\\\":3}\")? print(int(get(doc, \"count\")?)?)"),"3\n");
}
#[test]
fn twenty_negative_programs_have_expected_code_and_span() {
    let manifest: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/types/cases.json")).unwrap();
    let cases = manifest.as_array().unwrap();
    assert_eq!(cases.len(), 20);
    for case in cases {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/types")
            .join(case["file"].as_str().unwrap());
        let source = std::fs::read_to_string(&path).unwrap();
        let diagnostics = check(&parse(&source).unwrap());
        let start = case["start"].as_u64().unwrap() as usize;
        let end = case["end"].as_u64().unwrap() as usize;
        assert!(
            diagnostics
                .iter()
                .any(|d| Some(d.code) == case["code"].as_str() && d.span == Some(start..end)),
            "{}: {diagnostics:#?}",
            path.display()
        );
    }
}

static NEXT_DIR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
struct Workspace(std::path::PathBuf);
impl Workspace {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "sway-core-{}-{}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn write(&self, name: &str, text: &str) {
        std::fs::write(self.0.join(name), text).unwrap();
    }
    fn project(&self) -> sway::project::Project {
        sway::project::Project::load(&self.0.join("main.sway"))
    }
}
impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
#[test]
fn inventory_exit_test() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_sway"))
        .args(["run", "examples/inventory/main.sway"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stderr.is_empty());
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        include_str!("../examples/inventory/expected.txt")
    );
}
#[test]
fn modules_are_isolated_and_source_spans_point_to_the_right_file() {
    let ws = Workspace::new();
    ws.write("main.sway", "let secret = 42 import helper.{f} print(f())");
    ws.write("helper.sway", "fn f() -> Int { return secret }");
    let project = ws.project();
    assert!(project.diagnostics.is_empty());
    let diagnostics = check(&project.program);
    let error = diagnostics.iter().find(|d| d.code == "E004").unwrap();
    let rendered = project.render(error);
    assert!(rendered.contains("helper.sway:1:"), "{rendered}");
}
#[test]
fn local_module_precedes_standard_library() {
    let ws = Workspace::new();
    ws.write("main.sway", "import math.{min} print(min())");
    ws.write("math.sway", "fn min() -> Int { return 17 }");
    let project = ws.project();
    assert!(project.diagnostics.is_empty());
    assert!(check(&project.program).is_empty());
    let mut out = vec![];
    Interpreter::new(&UniformJudge, &mut out)
        .run(&project.program)
        .unwrap();
    assert_eq!(out, b"17\n");
}
#[test]
fn cyclic_and_missing_imports() {
    let ws = Workspace::new();
    ws.write("main.sway", "import other.{f}");
    ws.write("other.sway", "import main.{f} fn f() {}");
    let p = ws.project();
    assert!(p.diagnostics.iter().any(|d| d.code == "M002"));
    ws.write("main.sway", "import absent.{f}");
    assert_eq!(ws.project().diagnostics[0].code, "IO01");
    ws.write("main.sway", "import json.{absent}");
    let p = ws.project();
    assert!(check(&p.program).iter().any(|d| d.code == "M003"));
}
#[test]
fn uncaught_error_and_index_failures_are_diagnostics() {
    for (src, code) in [("Err(\"bad\")?", "R006"), ("print([1][-1])", "R005")] {
        let p = parse(src).unwrap();
        let d = Interpreter::new(&UniformJudge, vec![]).run(&p).unwrap_err();
        assert_eq!(d.code, code);
        assert!(d.span.is_some());
    }
}
#[test]
fn recursion_limit_returns_diagnostic() {
    let p = parse("fn f(n: Int) -> Int { return f(n + 1) } print(f(0))").unwrap();
    assert_eq!(
        Interpreter::new(&UniformJudge, vec![])
            .run(&p)
            .unwrap_err()
            .code,
        "R005"
    );
}
#[test]
fn file_io_returns_results() {
    let ws = Workspace::new();
    let path = serde_json::to_string(&ws.0.join("output.txt").to_str().unwrap()).unwrap();
    assert_eq!(
        run(&format!(
            "import io.{{write, read}} write({path}, \"hello\")? print(read({path})?)"
        )),
        "hello\n"
    );
}
