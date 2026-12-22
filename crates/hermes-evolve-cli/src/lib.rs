//! Command surface: subcommands, flags, and exit codes for the `evolve` binary.

#![forbid(unsafe_code)]

/// Command-line argument definitions and pipeline option conversion.
pub mod args;
mod commands;
mod live;

use std::io::Write;

use clap::Parser as _;
use hermes_evolve_continuation::ContinuationError;
use hermes_evolve_continuation::cli::CliContext;
use hermes_evolve_dataset::DatasetError;
use hermes_evolve_pipeline::PipelineError;
use hermes_evolve_report::ReportError;
use hermes_evolve_routing::RoutingError;
use hermes_evolve_targets::TargetsError;
use thiserror::Error;

pub use args::{Cli, Command};

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Deterministic process exit codes used by the `evolve` command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitCode {
    /// Command completed successfully (pipeline `improved` or `dry_run`).
    Success = 0,
    /// A domain error, invalid input, or failed gate occurred.
    Error = 1,
    /// Command-line usage or argument parsing failed.
    Usage = 2,
    /// No deployable or significant improvement was found.
    NoImprovement = 3,
    /// Evaluation was skipped because too few examples were available.
    Skipped = 4,
    /// A shared model call or wall-clock budget was exhausted.
    Budget = 5,
}

impl ExitCode {
    /// Return the numeric process exit code.
    pub const fn code(self) -> i32 {
        self as i32
    }

    /// Return the numeric exit code as an unsigned byte for `std::process::ExitCode`.
    pub const fn code_u8(self) -> u8 {
        self as u8
    }

    /// Convert a pipeline error or status code into an exit code.
    pub const fn from_pipeline(code: u8) -> Self {
        match code {
            0 => Self::Success,
            3 => Self::NoImprovement,
            4 => Self::Skipped,
            5 => Self::Budget,
            _ => Self::Error,
        }
    }

    /// Convert a pipeline status string using `hermes_evolve_pipeline::status_exit_code`.
    pub fn from_status(status: &str) -> Self {
        Self::from_pipeline(hermes_evolve_pipeline::status_exit_code(status))
    }

    /// Convert an arbitrary integer exit status into a bounded CLI exit code.
    pub const fn from_i32(code: i32) -> Self {
        match code {
            0 => Self::Success,
            2 => Self::Usage,
            3 => Self::NoImprovement,
            4 => Self::Skipped,
            5 => Self::Budget,
            _ => Self::Error,
        }
    }
}

/// Errors surfaced by the CLI parser and subcommand handlers.
#[derive(Debug, Error)]
pub enum CliError {
    /// Invalid command-line usage, including strict clap parse failures.
    #[error("{0}")]
    Usage(String),
    /// Help text requested through clap; the exit status is success.
    #[error("{0}")]
    Help(String),
    /// Version text requested through clap; the exit status is success.
    #[error("{0}")]
    Version(String),
    /// A deterministic command error with no more specific error type.
    #[error("error: {0}")]
    Message(String),
    /// A pipeline preflight or execution error.
    #[error("error: {0}")]
    Pipeline(#[from] PipelineError),
    /// A run report or filesystem error.
    #[error("error: {0}")]
    Report(#[from] ReportError),
    /// A target suite contract error.
    #[error("error: {0}")]
    Targets(#[from] TargetsError),
    /// A continuation manifest error.
    #[error("error: {0}")]
    Continuation(#[from] ContinuationError),
    /// A routing catalog, dataset, or operation error.
    #[error("error: {0}")]
    Routing(#[from] RoutingError),
    /// A dataset loading, splitting, or audit error.
    #[error("error: {0}")]
    Dataset(#[from] DatasetError),
    /// A JSON encoding or decoding error.
    #[error("error: {0}")]
    Json(#[from] serde_json::Error),
    /// A filesystem operation error.
    #[error("error: {0}")]
    Io(#[from] std::io::Error),
}

impl CliError {
    /// Create a plain deterministic CLI error.
    pub fn message(message: impl Into<String>) -> Self {
        Self::Message(message.into())
    }

    /// Return the process exit code associated with this error.
    pub const fn exit_code(&self) -> ExitCode {
        match self {
            Self::Help(_) | Self::Version(_) => ExitCode::Success,
            Self::Usage(_) => ExitCode::Usage,
            Self::Pipeline(error) => ExitCode::from_pipeline(error.exit_code()),
            Self::Message(_)
            | Self::Report(_)
            | Self::Targets(_)
            | Self::Continuation(_)
            | Self::Routing(_)
            | Self::Dataset(_)
            | Self::Json(_)
            | Self::Io(_) => ExitCode::Error,
        }
    }
}

/// Parse an argument vector excluding the program name into [`Cli`].
///
/// Help and version requests are returned as [`CliError::Help`] and
/// [`CliError::Version`], whose exit code is [`ExitCode::Success`], so callers
/// can route them to standard output. Strict clap failures return
/// [`CliError::Usage`] with exit code [`ExitCode::Usage`].
pub fn parse_args(args: &[String]) -> Result<Cli, CliError> {
    refuse_duplicate_smoke_flags(args)?;
    let mut full_args = Vec::with_capacity(args.len() + 1);
    full_args.push("evolve".to_owned());
    let mut json = false;
    let mut positional_only = false;
    for argument in args {
        if !positional_only && argument.as_str() == "--" {
            positional_only = true;
        } else if !positional_only && argument.as_str() == "--json" {
            json = true;
            continue;
        }
        full_args.push(argument.clone());
    }
    match Cli::try_parse_from(full_args) {
        Ok(mut cli) => {
            cli.json |= json;
            Ok(cli)
        }
        Err(error) => {
            let kind = error.kind();
            let text = error.to_string();
            match kind {
                clap::error::ErrorKind::DisplayHelp => Err(CliError::Help(text)),
                clap::error::ErrorKind::DisplayVersion => Err(CliError::Version(text)),
                _ => Err(CliError::Usage(text)),
            }
        }
    }
}

/// Refuse a repeated flag on `lesson-smoke run` before any file or client.
///
/// The smoke command surface accepts each flag exactly once, mirroring the
/// reference parser. Values may start with a single hyphen; only a second
/// `--flag` occurrence is refused.
fn refuse_duplicate_smoke_flags(args: &[String]) -> Result<(), CliError> {
    if args.first().map(String::as_str) != Some("lesson-smoke")
        || args.get(1).map(String::as_str) != Some("run")
    {
        return Ok(());
    }
    let mut seen = std::collections::BTreeSet::new();
    for argument in args.iter().skip(2) {
        let Some(flag) = argument.strip_prefix("--") else {
            continue;
        };
        let name = flag.split('=').next().unwrap_or(flag);
        if !seen.insert(name.to_owned()) {
            return Err(CliError::Usage(format!(
                "argument --{name} cannot be used multiple times"
            )));
        }
    }
    Ok(())
}

/// Execute a parsed command against captured output streams.
///
/// Returns the process exit code. Domain failures are written to `stderr` with
/// deterministic codes; this function never panics on invalid input.
pub fn run(cli: &Cli, stdout: &mut dyn Write, stderr: &mut dyn Write) -> i32 {
    run_with_context(cli, stdout, stderr, &CliContext::default())
}

/// Execute a parsed command with injected environment and request transport.
///
/// The context supplies credentials and an HTTPS transport to commands that
/// dispatch remote requests; passing [`CliContext::default`] performs no
/// injection.
pub fn run_with_context(
    cli: &Cli,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
    context: &CliContext,
) -> i32 {
    match commands::execute(cli, context) {
        Ok(output) => {
            let stdout_ok =
                output.stdout.is_empty() || write_message(stdout, &output.stdout).is_ok();
            let stderr_ok =
                output.stderr.is_empty() || write_message(stderr, &output.stderr).is_ok();
            if stdout_ok && stderr_ok {
                output.code.code()
            } else {
                ExitCode::Error.code()
            }
        }
        Err(error) => {
            let code = error.exit_code().code();
            let _ = write_message(stderr, &error.to_string());
            code
        }
    }
}

/// Parse and execute process arguments excluding the program name.
pub fn run_cli(args: &[String]) -> i32 {
    let mut stdout = std::io::stdout().lock();
    let mut stderr = std::io::stderr().lock();
    match parse_args(args) {
        Ok(cli) => run(&cli, &mut stdout, &mut stderr),
        Err(error) => {
            let exit = error.exit_code();
            let code = exit.code();
            let target: &mut dyn Write = if exit == ExitCode::Success {
                &mut stdout
            } else {
                &mut stderr
            };
            let _ = write_message(target, &error.to_string());
            code
        }
    }
}

/// Run the CLI using the current process arguments and return a `u8` exit code.
pub fn run_env() -> u8 {
    let mut args = Vec::new();
    for (index, raw) in std::env::args_os().skip(1).enumerate() {
        if let Ok(text) = raw.into_string() {
            args.push(text);
        } else {
            let mut stderr = std::io::stderr().lock();
            let _ = write_message(
                &mut stderr,
                &format!("error: argument {index} is not valid UTF-8"),
            );
            return ExitCode::Usage.code_u8();
        }
    }
    let code = run_cli(&args);
    match u8::try_from(code) {
        Ok(value) => value,
        Err(_) => ExitCode::Error.code_u8(),
    }
}

/// Write text and a trailing newline when one is missing.
fn write_message(stream: &mut dyn Write, text: &str) -> std::io::Result<()> {
    stream.write_all(text.as_bytes())?;
    if !text.ends_with('\n') {
        stream.write_all(b"\n")?;
    }
    Ok(())
}
