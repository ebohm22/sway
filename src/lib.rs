pub mod ast;
pub mod check;
pub mod diag;
pub mod interp;
pub mod lexer;
pub mod parser;
pub mod runtime;

use ast::Program;
use diag::{Diagnostic, Severity};
use interp::Interpreter;
use runtime::{Judge, ScriptedJudge, UniformJudge};
use std::{
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

pub enum Command {
    Parse,
    Check,
    Run {
        judge_script: Option<PathBuf>,
        trace: Option<PathBuf>,
    },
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
    let program = match parser::parse(&source) {
        Ok(program) => program,
        Err(error) => {
            report(&error, &path, &source);
            return 2;
        }
    };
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
    let diagnostics = check::check(&program);
    for diagnostic in &diagnostics {
        report(diagnostic, &path, &source);
    }
    if diagnostics.iter().any(|d| d.severity == Severity::Error) {
        return 1;
    }
    let Command::Run {
        judge_script,
        trace,
    } = command
    else {
        return 0;
    };
    let result = if let Some(script) = judge_script {
        ScriptedJudge::from_file(script)
            .and_then(|judge| run_program(&judge, out, &source, &program, trace.as_deref()))
    } else {
        run_program(&UniformJudge, out, &source, &program, trace.as_deref())
    };
    match result {
        Ok(()) => 0,
        Err(error) => {
            report(&error, &path, &source);
            if matches!(error.code, "J001" | "IO01") {
                4
            } else {
                3
            }
        }
    }
}

fn run_program<J: Judge>(
    judge: &J,
    out: &mut impl Write,
    source: &str,
    program: &Program,
    trace: Option<&Path>,
) -> Result<(), Diagnostic> {
    let mut interpreter = Interpreter::new(judge, out).with_source(source);
    if let Some(path) = trace {
        let file = std::fs::File::create(path)
            .map_err(|e| Diagnostic::error("IO01", format!("{}: {e}", path.display()), None))?;
        interpreter = interpreter.with_trace(Box::new(BufWriter::new(file)));
    }
    interpreter.run(program).map_err(|mut diagnostic| {
        if diagnostic.code == "IO01" && diagnostic.message.contains("trace") {
            if let Some(path) = trace {
                diagnostic.message = format!("{}: {}", path.display(), diagnostic.message);
            }
        }
        diagnostic
    })
}
