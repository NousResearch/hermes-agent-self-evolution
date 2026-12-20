//! Targets: suite contracts, decision policies, selection gates, and the CLI.
//!
//! The crate is pure Rust and provides read-only source extraction, frozen
//! suite validation, deterministic group-aware splits, offline and backend
//! decision policies, constraint-checked proposal search, and a fail-closed
//! selection gate.
//!
//! [`search::run_gepa`] is a pure-Rust bounded GEPA-style local search with a
//! train-feedback warm start and best-mean selection. It is not bit-identical
//! to external `gepa.optimize` with Pareto selection. Live execution uses an
//! injected [`cli::LiveBackend`] trait rather than external `dspy`/LiteLLM.

#![forbid(unsafe_code)]

mod fsutil;
mod util;

pub mod cli;
pub mod contract;
pub mod error;
pub mod gate;
pub mod policy;
pub mod search;
pub mod source;

pub use contract::MAX_SUITE_BYTES;
pub use error::{Result, TargetsError};
pub use source::{MAX_DICT_DEPTH, MAX_SOURCE_BYTES};

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
