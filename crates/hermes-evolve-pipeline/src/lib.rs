//! End-to-end skill evolution pipeline: preflight validation, dataset
//! selection, constrained optimization, guardrail checks, paired holdout
//! scoring, and run artifact persistence.
//!
//! Model, dataset, optimizer, and test-suite effects are injected through
//! traits so execution stays deterministic and never spawns subprocesses.

#![forbid(unsafe_code)]

pub mod artifacts;
pub mod dataset;
pub mod diff;
pub mod error;
pub mod fsutil;
pub mod holdout_evidence;
pub mod holdout_replay;
pub mod judge_client;
pub mod keyword_tail;
pub mod mock;
pub mod optimizer;
pub mod options;
pub mod pipeline;
pub mod protected_holdout;
pub mod reflective;

mod scoring;
mod util;

pub use error::{PipelineError, Result};
pub use judge_client::ClientJudge;
pub use options::{EvalSource, MetricKind, OptimizerKind, PipelineOptions};
pub use pipeline::{
    CandidateTestGate, EvolveResult, PipelineDependencies, RunStatus, evolve,
    preflight_model_factory, status_exit_code,
};
pub use reflective::ReflectiveOptimizer;

/// Exit status for a completed improvement or a dry run.
pub const EXIT_OK: u8 = 0;
/// Exit status for a fatal setup, model, or verification error.
pub const EXIT_ERROR: u8 = 1;
/// Exit status when no deployable improvement was found.
pub const EXIT_NO_IMPROVEMENT: u8 = 3;
/// Exit status when there are too few evaluation examples to optimize or verify.
pub const EXIT_SKIPPED: u8 = 4;
/// Exit status when the shared model call budget was exhausted.
pub const EXIT_BUDGET: u8 = 5;
/// Minimum training examples required before optimization starts.
pub const MIN_TRAIN_EXAMPLES: usize = 2;
/// Minimum holdout examples required before verification starts.
pub const MIN_HOLDOUT_EXAMPLES: usize = 1;
/// Maximum number of characters a baseline skill may freeze its size budget at.
pub const MAX_FROZEN_SKILL_SIZE: usize = 100_000;
/// Maximum size in bytes of a candidate skill body returned by an optimizer.
pub const MAX_CANDIDATE_BYTES: usize = 1_048_576;
/// Maximum number of examples accepted in an evaluation dataset.
pub const MAX_DATASET_EXAMPLES: usize = 10_000;
/// Maximum number of characters accepted in one dataset field.
pub const MAX_FIELD_CHARS: usize = 65_536;

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
