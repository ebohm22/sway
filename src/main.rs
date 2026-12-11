use clap::{Parser, Subcommand};
use std::{path::PathBuf, process::ExitCode};
use sway::{diag::Diagnostic, Command};

#[derive(Parser)]
#[command(version, about = "Check, run and replay Sway programs")]
struct Cli {
    #[command(subcommand)]
    command: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Print a source file's abstract syntax tree.
    Parse { file: PathBuf },
    /// Check a source file without executing it.
    Check { file: PathBuf },
    /// Execute a source file, answering judges with sway.toml's backends.
    Run {
        file: PathBuf,
        /// Answer every question from a v0 judge script (overrides sway.toml).
        #[arg(long)]
        judge_script: Option<PathBuf>,
        /// Judge backends to try in order, e.g. `local,jev` (overrides `[judge] chain`).
        #[arg(long, value_delimiter = ',')]
        judge: Option<Vec<String>>,
        /// Record every judgment and decision as JSON lines.
        #[arg(long)]
        trace: Option<PathBuf>,
        /// `wall` (default) or `virtual`: a clock that skips idle waiting, for fast
        /// development runs with scripted or local judges.
        #[arg(long, default_value = "wall", value_parser = ["wall", "virtual"])]
        clock: String,
        /// Stop every robot after this long, e.g. `10s`.
        #[arg(long = "for", value_parser = duration)]
        limit: Option<std::time::Duration>,
    },
    /// Run a program again, answering its questions from a trace, offline. Stops with an
    /// error where the program no longer asks what the trace recorded.
    Replay { file: PathBuf, trace: PathBuf },
    /// Report how well a judge backend's probabilities match labelled examples.
    Calibrate {
        file: PathBuf,
        /// The backend to score.
        #[arg(long)]
        judge: String,
        /// Labelled examples: JSON lines with question, arguments and answer.
        #[arg(long)]
        data: PathBuf,
        /// The precision the suggested threshold must reach.
        #[arg(long, default_value_t = 0.95)]
        precision: f64,
    },
}

fn duration(text: &str) -> Result<std::time::Duration, String> {
    sway::parse_duration(text)
        .ok_or_else(|| format!("'{text}' is not a duration like 10s or 500ms"))
}

fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(error) => {
            if error.use_stderr() {
                sway::report(
                    &Diagnostic::error("C001", error.to_string(), None),
                    "arguments",
                    "",
                );
                return ExitCode::from(2);
            }
            if let Err(error) = error.print() {
                sway::report(
                    &Diagnostic::error("IO01", format!("cannot write help: {error}"), None),
                    "stdout",
                    "",
                );
                return ExitCode::from(4);
            }
            return ExitCode::SUCCESS;
        }
    };
    match cli.command {
        Action::Parse { file } => sway::execute(&file, Command::Parse),
        Action::Check { file } => sway::execute(&file, Command::Check),
        Action::Run {
            file,
            judge_script,
            judge,
            trace,
            clock,
            limit,
        } => sway::execute(
            &file,
            Command::Run {
                judge_script,
                judges: judge,
                trace,
                virtual_clock: clock == "virtual",
                limit,
            },
        ),
        Action::Replay { file, trace } => sway::execute(&file, Command::Replay { trace }),
        Action::Calibrate {
            file,
            judge,
            data,
            precision,
        } => sway::execute(
            &file,
            Command::Calibrate {
                judge,
                data,
                precision,
            },
        ),
    }
}
