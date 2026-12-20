//! Continuation benchmark: frozen task fixtures, context policies, episode
//! execution, visibility checks, and paired reporting.
//!
//! The crate ports the reference continuation workflow: deterministic seeded
//! tasks, state-machine environments, mechanical checkpoint policies, paired
//! episode grids, replay verification, and per-family statistics.
//!
//! # Remote transport
//!
//! The built-in [`transport::BuiltinTransport`] is a loopback-only HTTP client
//! for Ollama (`http://127.0.0.1`, `http://localhost`, or `http://[::1]`).
//! The remote Nous route uses HTTPS and this crate deliberately links no TLS
//! stack: callers must supply their own HTTPS [`transport::HttpTransport`]
//! implementation to [`nous::Nous::with_transport`] or
//! [`nous::Nous::from_env_with_transport`]. The built-in Nous constructors
//! return an explicit [`ContinuationError`] explaining that an HTTPS
//! `Transport` implementation must be supplied by the caller.

#![forbid(unsafe_code)]

/// Command surface for the continuation workflow.
pub mod cli;
/// Deterministic task environments with real state transitions.
pub mod envs;
/// Error and result types shared by the continuation modules.
pub mod error;
/// Explicit metered route helpers for public continuation fixtures.
pub mod nous;
/// Checkpoint context policies.
pub mod policies;
/// Episode execution, call budgets, replay verification, and route clients.
pub mod runner;
/// Per-family paired statistics and Markdown rendering.
pub mod stats;
/// Seeded task generation, checkpoint transcripts, and frozen splits.
pub mod tasks;
/// HTTP transport used by inference route clients.
pub mod transport;
/// Offline visibility checks for the vault checkpoint families.
pub mod visibility;

mod pyjson;
mod pytext;
/// Filesystem helpers used by the continuation command surface.
pub mod util;

pub use error::{ContinuationError, Result};

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
