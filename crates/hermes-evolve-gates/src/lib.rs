//! Guardrails for evolved artifacts: size, growth, retention, structure,
//! scoring, literal targets, process outcome, and local probe gates.
//!
//! The crate is pure Rust and side-effect free apart from configuration-driven
//! environment reads in the discovery and probe-selection helpers. External
//! effects such as running a test suite or calling a probe endpoint are
//! represented by traits so callers can supply deterministic implementations.

#![forbid(unsafe_code)]

pub mod config;
pub mod constraints;
mod decimal;
pub mod error;
pub mod fitness;
pub mod judge;
pub mod local_probe;
pub mod metric;
pub mod process_outcome;
mod pycompat;

pub use config::EvolutionConfig;
pub use constraints::{
    ArtifactType, CandidateEnvironment, ConstraintLimits, ConstraintResult, ConstraintValidator,
    TestSuiteOutcome, TestSuiteRunner, artifact_type_from_name, limits_from_config,
};
pub use error::{GatesError, Result};
pub use fitness::{
    FitnessScore, Fraction, ScoreValue, canonical_object, exact_target, heuristic_ratio,
    heuristic_score, parse_score,
};
pub use judge::{
    JudgeAdapter, JudgeCompletion, JudgeRequest, JudgeResult, LLMJudge, RubricJudge,
    length_penalty, score_judge_result,
};
pub use local_probe::{
    DEFAULT_TIMEOUT_SECONDS, LOCAL_MODELS, LocalProbeTransport, PROBE_CONTENT_TYPE, PROBE_HOST,
    PROBE_PATH, PROBE_PORT, ProbeHttpResponse, ProbeRequest, local_chat, local_chat_default,
    local_chat_with, local_probe_model, local_probe_model_from,
};
pub use metric::{
    GoldExample, MetricScore, Prediction, SkillMetric, make_skill_metric,
    make_skill_metric_holdout, skill_fitness_metric,
};
pub use process_outcome::{ProcessOutcome, assess};

/// Version of this crate at compile time, mirroring `CARGO_PKG_VERSION`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
