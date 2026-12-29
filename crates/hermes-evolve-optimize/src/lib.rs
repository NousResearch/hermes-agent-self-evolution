//! Optimization: constrained instruction search, skill document loading, and
//! lesion-validated lesson probes.

#![forbid(unsafe_code)]

/// Shared error types for optimization operations.
pub mod error;
/// Logical GEPA evaluation budgets and metric-call accounting.
pub mod gepa_budget;
/// Lesion-validated lesson probes and gate integration.
pub mod lesson_probes;
/// One metered lesson-smoke request and its offline replay.
pub mod lesson_smoke;
/// Constraint-aware instruction propositions for skill evolution.
pub mod proposer;
/// Reference-compatible JSON encoding for identity digests.
pub mod pyjson;
/// Self-contained SHA-256 for exact probe-removal digests.
pub mod sha256;
/// Skill document loading, discovery, and module wrapping.
pub mod skill_module;

mod util;

pub use error::{OptimizeError, Result};

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
