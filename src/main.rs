use clap::{Parser, Subcommand};
use std::{path::PathBuf, process::ExitCode};
use sway::{diag::Diagnostic, Command};

#[derive(Parser)]
#[command(version, about = "Check and interpret Sway v0 programs")]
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
    /// Execute a source file with an optional scripted judge and JSONL trace.
    Run {
        file: PathBuf,
        #[arg(long)]
        judge_script: Option<PathBuf>,
        #[arg(long)]
        trace: Option<PathBuf>,
    },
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
            trace,
        } => sway::execute(
            &file,
            Command::Run {
                judge_script,
                trace,
            },
        ),
    }
}
