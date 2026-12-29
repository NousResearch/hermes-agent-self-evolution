//! Restricted-integer bridge: Python subset translation and equivalence audits.
//!
//! Translation fails closed outside a closed node whitelist. The equivalence
//! pipeline combines differential execution, kernel-checked refutations, and
//! closed proof templates guarded by a positioned axiom audit.
//!
//! # Feature flags
//!
//! The `cpython-reference` feature is off by default. When enabled,
//! [`run_cpython`] resolves `python3` and runs the embedded reference program
//! with `-I -S`, a cleared environment with a fixed minimal `PATH`, an isolated
//! working directory, and a 60-second timeout. The child applies CPU,
//! address-space, file-descriptor, and process-count limits, but the bridge
//! provides no filesystem sandbox.
//!
//! With the feature disabled, [`run_cpython`] and [`run_cpython_with`] return a
//! typed error whose message contains `reference interpreter not built in`
//! without resolving or spawning an interpreter.

mod ast;
mod bridge;
mod lexer;
mod parser;
mod proof;
mod translate;

pub use bridge::{InputValue, random_cases, run_cpython, run_cpython_with, run_lean_exec};
pub use proof::{
    AuditResult, CheckOptions, DEFAULT_LEAN_PATH, LeanMessage, LeanPosition, MAX_POW, PRELUDE,
    STANDARD_AXIOMS, TEMPLATES, VERSION, Verdict, VerdictStatus, audit, challenge, challenge_sha,
    check, default_lean, lean_messages, main, prelude_guards, screen_proof,
};
pub use translate::{Unit, extract_function, extract_function_from_source, translate};
