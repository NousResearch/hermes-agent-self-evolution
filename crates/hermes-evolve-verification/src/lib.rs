//! Verification: sealed hidden sets, freeze, evaluation, replay, and grading.

#![forbid(unsafe_code)]

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Structured answer record grading.
pub mod answer;
/// arXiv metadata, splits, tasks, and grading.
pub mod arxiv;
/// Deterministic command-line interface.
pub mod cli;
/// Exact decimal parsing and adjusted-exponent handling.
pub mod decimal;
/// Optimistic decision ceiling screening.
pub mod decision_ceiling;
/// Training support checks for target decision rows.
pub mod decision_support;
/// Economics and usage summaries.
pub mod economics;
/// Verification error and result types.
pub mod error;
/// Evidence-stop summaries, probes, and budget frontiers.
pub mod evidence_stop;
/// Futility screening over verified receipts and routes.
pub mod futility;
/// Sealed hidden-set harness and replay.
pub mod harness;
/// Strict JSON parsing and Python-compatible JSON formatting.
pub mod json;
/// Order-equivalence checks across pytest reports.
pub mod order_equivalence;
/// Order selection and payback calculations.
pub mod order_selection;
/// Pure pytest evidence digest helpers.
pub mod pytest_evidence;
/// Pytest freshness and snapshot comparisons.
pub mod pytest_freshness;
/// Ratchet comparison of required check sets.
pub mod ratchet;
/// Content-addressed repair checkpoints and speculative grading.
pub mod repair_checkpoint;
/// Retry controller for repair attempts.
pub mod repair_controller;
/// Filesystem snapshot diff collection for repair edits.
pub mod repair_edits;
/// Repair outcome and fault-panel evaluation.
pub mod repair_outcome;
/// Exact CPU and RSS resource ceilings for repair panels.
pub mod repair_resources;
/// Standalone repair source and bytecode cache auditing.
pub mod repair_sources;
/// Required scope evidence validation against pipeline runs.
pub mod scope_evidence;
/// Exact rational selection bounds and suggestions.
pub mod selection_bounds;
/// Selector ceiling screening with cost and time feasibility.
pub mod selector_ceiling;
/// Restricted Unicode normalization helpers.
pub mod unicode;
/// Bounded file access and numeric helpers.
pub mod util;
/// Weighted workload mixture screening.
pub mod workload_mix;
/// Count-only workload preflight and rebalance proposals.
pub mod workload_preflight;
/// Reach funnel screening.
pub mod workload_reach;

/// Re-exported paper metadata and grading entry points.
pub use arxiv::{Paper, grade, split_by_paper};
/// Re-exported error and result types.
pub use error::{Result, VerificationError};
/// Re-exported sealed hidden-set evaluation entry points.
pub use harness::{evaluate, freeze, hidden_questions, replay, seal};
