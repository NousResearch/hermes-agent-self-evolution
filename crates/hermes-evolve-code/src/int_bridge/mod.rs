//! Restricted-integer bridge: Python subset translation and equivalence audits.
//!
//! Translation fails closed outside a closed node whitelist. The equivalence
//! pipeline combines differential execution, kernel-checked refutations, and
//! closed proof templates guarded by a positioned axiom audit.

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
