//! Run options and enumerated pipeline modes.

use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

use hermes_evolve_core::config::EvolutionConfig;
use hermes_evolve_lm::budget::{DEFAULT_NUM_RETRIES, DEFAULT_TIMEOUT_SECONDS};

use crate::{PipelineError, Result};

/// Source used to build or load the evaluation dataset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum EvalSource {
    /// Generate examples from the skill document.
    #[default]
    Synthetic,
    /// Load curated examples from a golden dataset path.
    Golden,
    /// Import and filter examples from local session history.
    SessionDb,
}

impl EvalSource {
    /// Return the lowercase reference name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Synthetic => "synthetic",
            Self::Golden => "golden",
            Self::SessionDb => "sessiondb",
        }
    }
}

impl fmt::Display for EvalSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for EvalSource {
    type Err = PipelineError;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "synthetic" => Ok(Self::Synthetic),
            "golden" => Ok(Self::Golden),
            "sessiondb" => Ok(Self::SessionDb),
            other => Err(PipelineError::Value(format!(
                "Unknown eval source: {other}"
            ))),
        }
    }
}

/// Optimizer family used to propose a revised skill body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum OptimizerKind {
    /// Reflective search over the skill body.
    #[default]
    Gepa,
    /// Whole-instruction proposal search.
    Mipro,
}

impl OptimizerKind {
    /// Return the lowercase reference name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gepa => "gepa",
            Self::Mipro => "mipro",
        }
    }
}

impl fmt::Display for OptimizerKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for OptimizerKind {
    type Err = PipelineError;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "gepa" => Ok(Self::Gepa),
            "mipro" => Ok(Self::Mipro),
            other => Err(PipelineError::Value(format!("Unknown optimizer: {other}"))),
        }
    }
}

/// Fitness metric used to score candidate outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MetricKind {
    /// Rubric judging through an injected judge.
    #[default]
    Judge,
    /// Offline keyword-overlap scoring.
    Heuristic,
    /// Literal `exact:` and `json:` answer comparison.
    Exact,
}

impl MetricKind {
    /// Return the lowercase reference name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Judge => "judge",
            Self::Heuristic => "heuristic",
            Self::Exact => "exact",
        }
    }
}

impl fmt::Display for MetricKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for MetricKind {
    type Err = PipelineError;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "judge" => Ok(Self::Judge),
            "heuristic" => Ok(Self::Heuristic),
            "exact" => Ok(Self::Exact),
            other => Err(PipelineError::Value(format!("Unknown metric: {other}"))),
        }
    }
}

/// Options controlling one evolution run.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq)]
pub struct PipelineOptions {
    /// Skill name, directory path, or `SKILL.md` path.
    pub skill_name: String,
    /// GEPA logical iteration allowance; MIPRO selects its automatic budget instead.
    pub iterations: usize,
    /// Start each GEPA search case once and reconcile physical starts with charges.
    pub cap_task_starts: bool,
    /// Source used to obtain evaluation examples.
    pub eval_source: EvalSource,
    /// Golden dataset path, or the save directory for generated data.
    pub dataset_path: Option<PathBuf>,
    /// Optimizer family to run.
    pub optimizer: OptimizerKind,
    /// Fitness metric used during optimization and holdout scoring.
    pub metric: MetricKind,
    /// Model identifier for the reflection role.
    pub optimizer_model: String,
    /// Model identifier for the task role.
    pub eval_model: String,
    /// Optional model identifier for the judge role.
    pub judge_model: Option<String>,
    /// Optional model identifier for the synthetic dataset role.
    pub dataset_model: Option<String>,
    /// Whether the shared response cache is enabled.
    pub response_cache: bool,
    /// Exact provider-reported identifier required for the task role.
    pub served_task_model: Option<String>,
    /// Exact provider-reported identifier required for the judge role.
    pub served_judge_model: Option<String>,
    /// Exact provider-reported identifier required for the dataset role.
    pub served_dataset_model: Option<String>,
    /// Exact provider-reported identifier required for the relevance role.
    pub served_relevance_model: Option<String>,
    /// Exact provider-reported identifier required for the reflection role.
    pub served_reflection_model: Option<String>,
    /// Optional cache-only trial tag for task and judge cache entries.
    pub trial_id: Option<String>,
    /// Optional repository root used for skill discovery and tests.
    pub hermes_repo: Option<PathBuf>,
    /// Whether to run the candidate test-suite gate.
    pub run_tests: bool,
    /// Validate setup and return without running the optimizer.
    pub dry_run: bool,
    /// Overwrite the source skill after a significant improvement.
    pub apply: bool,
    /// Directory receiving run artifacts.
    pub output_dir: Option<PathBuf>,
    /// Whether session history may be sent to model providers.
    pub allow_session_data: bool,
    /// Whether to load and apply the lesson-probe sidecar gate.
    pub lesson_probes: bool,
    /// Whether to write local-only holdout evidence for offline replay.
    pub record_holdout: bool,
    /// Whether to include local project transcripts in session import.
    pub claude_projects: bool,
    /// Whether the session judge sees the saved task instead of a preview.
    pub score_saved_task: bool,
    /// Optional OpenAI-compatible endpoint shared by inference roles.
    pub api_base: Option<String>,
    /// Environment variable name holding the shared endpoint key.
    pub api_key_env: Option<String>,
    /// Optional separate endpoint for the reflection role.
    pub reflection_api_base: Option<String>,
    /// Environment variable name holding the reflection endpoint key.
    pub reflection_api_key_env: Option<String>,
    /// Whether non-local endpoints are permitted.
    pub allow_remote_endpoint: bool,
    /// Exact HTTPS hostnames allowed to resolve to private addresses.
    pub allow_private_hosts: Vec<String>,
    /// Per-request timeout in seconds.
    pub request_timeout: f64,
    /// Retry count for transient request failures.
    pub lm_retries: u32,
    /// Optional shared model call limit.
    pub max_lm_calls: Option<u64>,
    /// Optional shared wall-clock limit in seconds.
    pub max_wall_seconds: Option<f64>,
    /// Holdout categories whose baseline-passing rows must keep passing.
    pub protected_categories: Vec<String>,
    /// Score at or above which a protected row counts as passing.
    pub protected_pass_threshold: Option<f64>,
    /// Minimum independent baseline-passing units required per protected category.
    pub protected_min_units: Option<usize>,
    /// Base configuration supplying limits, ratios, seed, and thresholds.
    pub config: EvolutionConfig,
}

impl PipelineOptions {
    /// Create options for one skill with reference defaults.
    pub fn new(skill_name: impl Into<String>) -> Self {
        Self {
            skill_name: skill_name.into(),
            iterations: 10,
            cap_task_starts: false,
            eval_source: EvalSource::Synthetic,
            dataset_path: None,
            optimizer: OptimizerKind::Gepa,
            metric: MetricKind::Judge,
            optimizer_model: String::new(),
            eval_model: String::new(),
            judge_model: None,
            dataset_model: None,
            response_cache: true,
            served_task_model: None,
            served_judge_model: None,
            served_dataset_model: None,
            served_relevance_model: None,
            served_reflection_model: None,
            trial_id: None,
            hermes_repo: None,
            run_tests: false,
            dry_run: false,
            apply: false,
            output_dir: None,
            allow_session_data: false,
            lesson_probes: true,
            record_holdout: false,
            claude_projects: false,
            score_saved_task: false,
            api_base: None,
            api_key_env: None,
            reflection_api_base: None,
            reflection_api_key_env: None,
            allow_remote_endpoint: false,
            allow_private_hosts: Vec::new(),
            request_timeout: DEFAULT_TIMEOUT_SECONDS,
            lm_retries: DEFAULT_NUM_RETRIES,
            max_lm_calls: None,
            max_wall_seconds: None,
            protected_categories: Vec::new(),
            protected_pass_threshold: None,
            protected_min_units: None,
            config: EvolutionConfig::default(),
        }
    }
}

impl Default for PipelineOptions {
    fn default() -> Self {
        Self::new(String::new())
    }
}
