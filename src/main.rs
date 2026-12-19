//! `evolve` binary entrypoint for the hermes-evolve workspace.

#![forbid(unsafe_code)]

use std::process::ExitCode;

fn main() -> ExitCode {
    ExitCode::from(hermes_evolve_cli::run_env())
}
