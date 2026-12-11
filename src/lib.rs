pub mod ast;
pub mod backend;
pub mod calibrate;
pub mod check;
pub mod clock;
pub mod diag;
pub mod interp;
pub mod lexer;
pub mod onnx;
pub mod parser;
pub mod project;
pub mod replay;
pub mod resolve;
pub mod runtime;
pub mod stdlib;
pub mod types;

use backend::{Backend, Router, Scripted};
use clock::{Clock, VirtualClock, WallClock};
use diag::{Diagnostic, Severity};
use interp::Interpreter;
use project::{Config, Project};
use runtime::{Judge, ScriptedJudge};
use std::{
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    rc::Rc,
    sync::Arc,
    time::Duration,
};

pub enum Command {
    Parse,
    Check,
    Run {
        /// A v0 judge script: the only backend, overriding sway.toml.
        judge_script: Option<PathBuf>,
        /// Backends to try in order, overriding `[judge] chain`.
        judges: Option<Vec<String>>,
        trace: Option<PathBuf>,
        /// Run robots on a virtual clock that skips idle waiting.
        virtual_clock: bool,
        /// Stop every robot at this time.
        limit: Option<Duration>,
    },
    /// Run again, answering every question from a trace and stopping where it diverges.
    Replay {
        trace: PathBuf,
    },
    /// Score one backend on labelled examples.
    Calibrate {
        judge: String,
        data: PathBuf,
        precision: f64,
    },
}

/// A duration written like a Sway literal: `100ms`, `10s`, `1.5m`.
pub fn parse_duration(text: &str) -> Option<Duration> {
    match lexer::lex(text.trim()).ok()?.as_slice() {
        [(lexer::Token::Duration(ns), _)] if *ns >= 0 => Some(Duration::from_nanos(*ns as u64)),
        _ => None,
    }
}

/// Render a failure without panicking if stderr itself is unavailable.
pub fn report(diagnostic: &Diagnostic, path: &str, source: &str) {
    let _ = std::io::stderr()
        .lock()
        .write_all(diag::render(diagnostic, path, source).as_bytes());
}

pub fn execute(file: &Path, command: Command) -> ExitCode {
    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let mut status = execute_to(file, command, &mut out);
    if let Err(error) = out.flush() {
        report(
            &Diagnostic::error("IO01", format!("cannot flush stdout: {error}"), None),
            "stdout",
            "",
        );
        if status == 0 {
            status = 4;
        }
    }
    ExitCode::from(status)
}

fn execute_to(file: &Path, command: Command, out: &mut impl Write) -> u8 {
    let path = file.display().to_string();
    let source = match std::fs::read_to_string(file) {
        Ok(source) => source,
        Err(error) => {
            report(
                &Diagnostic::error("IO01", format!("{path}: {error}"), None),
                &path,
                "",
            );
            return 4;
        }
    };
    let (program, parse_errors) = parser::parse_recovering(&source);
    if !parse_errors.is_empty() {
        for error in parse_errors {
            report(&error, &path, &source);
        }
        return 2;
    }
    if matches!(command, Command::Parse) {
        if let Err(error) = writeln!(out, "{program:#?}") {
            report(
                &Diagnostic::error("IO01", format!("cannot write stdout: {error}"), None),
                &path,
                &source,
            );
            return 4;
        }
        return 0;
    }
    let project = Project::load(file);
    if !project.diagnostics.is_empty() {
        for d in &project.diagnostics {
            let _ = std::io::stderr()
                .lock()
                .write_all(project.render(d).as_bytes());
        }
        return if project.diagnostics.iter().any(|d| d.code == "IO01") {
            4
        } else {
            2
        };
    }
    let diagnostics = check::check(&project.program);
    for diagnostic in &diagnostics {
        let _ = std::io::stderr()
            .lock()
            .write_all(project.render(diagnostic).as_bytes());
    }
    if diagnostics.iter().any(|d| d.severity == Severity::Error) {
        return 1;
    }
    let rendered = |d: &Diagnostic| {
        let _ = std::io::stderr()
            .lock()
            .write_all(project.render(d).as_bytes());
    };
    let result = match command {
        Command::Parse | Command::Check => return 0,
        Command::Run {
            judge_script,
            judges,
            trace,
            virtual_clock,
            limit,
        } => {
            let clock: Arc<dyn Clock> = if virtual_clock {
                Arc::new(VirtualClock::default())
            } else {
                Arc::new(WallClock::new())
            };
            router(&project.config, judge_script, judges, &clock)
                .and_then(|router| start(&router, &rendered).map(|()| router))
                .and_then(|router| {
                    let run = Run {
                        clock: clock.clone(),
                        limit,
                        trace: trace.as_deref(),
                        events: None,
                    };
                    run_program(&router, out, &project, run)
                })
        }
        // Replay follows the recorded schedule and times on a virtual clock.
        Command::Replay { trace } => replay::ReplayJudge::from_file(&trace).and_then(|judge| {
            let run = Run {
                clock: Arc::new(VirtualClock::default()),
                limit: None,
                trace: None,
                events: Some(judge.events()),
            };
            run_program(&judge, out, &project, run)?;
            judge.finish()
        }),
        Command::Calibrate {
            judge,
            data,
            precision,
        } => {
            let clock: Arc<dyn Clock> = Arc::new(WallClock::new());
            router(&project.config, None, Some(vec![judge.clone()]), &clock)
                .and_then(|router| start(&router, &rendered).map(|()| router))
                .and_then(|router| {
                    Interpreter::new(&router, std::io::sink())
                        .with_judge_settings(project.config.judges.clone())
                        .declare_only(&project.program)?;
                    let examples = calibrate::examples(&data, &router.schemas())?;
                    let scored = calibrate::score(&router, &examples)?;
                    write!(out, "{}", calibrate::report(&judge, &scored, precision)).map_err(|e| {
                        Diagnostic::error("IO01", format!("cannot write stdout: {e}"), None)
                    })
                })
        }
    };
    match result {
        Ok(()) => 0,
        Err(error) => {
            rendered(&error);
            status(error.code)
        }
    }
}

/// Exit status by diagnostic family: 2 usage and configuration, 3 runtime, 4 input/output
/// and judge backends.
fn status(code: &str) -> u8 {
    match code {
        "C001" | "C002" => 2,
        "J001" | "J002" | "IO01" => 4,
        _ => 3,
    }
}

/// The judge chain: a v0 script, the `--judge` backends, sway.toml's chain, or uniform.
fn router(
    config: &Config,
    script: Option<PathBuf>,
    names: Option<Vec<String>>,
    clock: &Arc<dyn Clock>,
) -> Result<Router, Diagnostic> {
    if let Some(path) = script {
        let judge = ScriptedJudge::from_file(path)?;
        let scripted: Box<dyn Backend> = Box::new(Scripted::new(judge));
        return Ok(Router::new(vec![("scripted".into(), scripted)]).with_clock(clock.clone()));
    }
    let names = names
        .or_else(|| config.chain.clone())
        .unwrap_or_else(|| vec!["uniform".into()]);
    let mut stages = vec![];
    for name in names {
        let Some(settings) = config.backend(&name) else {
            return Err(Diagnostic::error(
                "C001",
                format!("unknown judge backend '{name}': add [backends.{name}] to sway.toml or use uniform, jev or openai"),
                None,
            ));
        };
        if config.offline && settings.network() {
            return Err(Diagnostic::error(
                "J002",
                format!(
                    "sway.toml sets offline = true, which forbids the network backend '{name}'"
                ),
                None,
            ));
        }
        let backend = backend::build(&settings, &config.root)
            .map_err(|e| Diagnostic::error("J002", format!("judge backend '{name}': {e}"), None))?;
        stages.push((name, backend));
    }
    Ok(Router::new(stages).with_clock(clock.clone()))
}

/// Start every backend before the program runs; startup warnings are reported, not fatal.
fn start(router: &Router, report: &dyn Fn(&Diagnostic)) -> Result<(), Diagnostic> {
    for warning in router.start()? {
        report(&Diagnostic {
            code: "W020",
            message: warning,
            span: None,
            severity: Severity::Warning,
            help: None,
        });
    }
    Ok(())
}

/// How a program runs: its clock, time limit, trace file and, for replay, recorded events.
struct Run<'a> {
    clock: Arc<dyn Clock>,
    limit: Option<Duration>,
    trace: Option<&'a Path>,
    events: Option<Rc<replay::Events>>,
}
fn run_program<J: Judge>(
    judge: &J,
    out: &mut impl Write,
    project: &Project,
    run: Run,
) -> Result<(), Diagnostic> {
    let trace = run.trace;
    let mut interpreter = Interpreter::new(judge, out)
        .with_source(&project.source)
        .with_policies(project.config.policies.clone())
        .with_judge_settings(project.config.judges.clone())
        .with_clock(run.clock)
        .with_limit(run.limit);
    if let Some(events) = run.events {
        interpreter = interpreter.with_events(events);
    }
    if let Some(path) = trace {
        let file = std::fs::File::create(path)
            .map_err(|e| Diagnostic::error("IO01", format!("{}: {e}", path.display()), None))?;
        interpreter = interpreter.with_trace(Box::new(BufWriter::new(file)));
    }
    interpreter.run(&project.program).map_err(|mut diagnostic| {
        if diagnostic.code == "IO01" && diagnostic.message.contains("trace") {
            if let Some(path) = trace {
                diagnostic.message = format!("{}: {}", path.display(), diagnostic.message);
            }
        }
        diagnostic
    })
}
