//! Clap command-line surface and conversions into pipeline options.

use std::fmt;
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use hermes_evolve_pipeline::{EvalSource, MetricKind, PipelineOptions};

/// Top-level command-line parser for the `evolve` binary.
#[derive(Debug, Clone, PartialEq, Parser)]
#[command(
    name = "evolve",
    version,
    about = "Offline command surface for the hermes-evolve toolkit",
    long_about = "Deterministic offline command surface for the hermes-evolve workspace. \
                  File access is bounded and symlink-safe; no subprocesses or network calls are performed.",
    disable_help_subcommand = true,
    propagate_version = true
)]
pub struct Cli {
    /// Emit machine-readable JSON output where supported.
    #[arg(long, global = true)]
    pub json: bool,
    /// Selected subcommand.
    #[command(subcommand)]
    pub command: Command,
}

/// Subcommands exposed by `evolve`.
#[derive(Debug, Clone, PartialEq, Subcommand)]
pub enum Command {
    /// Validate skill evolution preflight options without live model calls.
    Skill(Box<SkillArgs>),
    /// Inspect one evolution run directory.
    Report(ReportArgs),
    /// Validate a skill document or target suite JSON file.
    Validate(ValidateArgs),
    /// Run an offline verification subcommand with safe file transport.
    Verify(VerifyArgs),
    /// Verify and summarize the embedded continuation manifest.
    Continuation,
    /// Print binary version and workspace crate status.
    Version,
}

/// Flags for `evolve skill`, mirroring the pipeline option surface.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Args)]
pub struct SkillArgs {
    /// Skill name, directory path, or `SKILL.md` path.
    #[arg(long, value_name = "SKILL")]
    pub skill: String,
    /// Optional hermes-agent repository path used for skill discovery.
    #[arg(long = "hermes-path", value_name = "PATH")]
    pub hermes_path: Option<PathBuf>,
    /// Golden dataset path or output path for generated datasets.
    #[arg(long, value_name = "PATH")]
    pub dataset: Option<PathBuf>,
    /// Dataset source mode.
    #[arg(long = "dataset-mode", value_enum, default_value_t = DatasetMode::Synthetic)]
    pub dataset_mode: DatasetMode,
    /// Fitness metric used for scoring.
    #[arg(long, value_enum, default_value_t = MetricChoice::Judge)]
    pub metric: MetricChoice,
    /// Model identifier for the optimizer role.
    #[arg(long = "optimizer-model", value_name = "MODEL")]
    pub optimizer_model: Option<String>,
    /// Model identifier for the evaluation role.
    #[arg(long = "eval-model", value_name = "MODEL")]
    pub eval_model: Option<String>,
    /// Model identifier for the synthetic dataset role.
    #[arg(long = "dataset-model", value_name = "MODEL")]
    pub dataset_model: Option<String>,
    /// Disable the shared response cache.
    #[arg(long = "no-response-cache")]
    pub no_response_cache: bool,
    /// Exact provider-reported model identifier required for the task role.
    #[arg(long = "served-task-model", value_name = "MODEL")]
    pub served_task_model: Option<String>,
    /// Exact provider-reported model identifier required for the judge role.
    #[arg(long = "served-judge-model", value_name = "MODEL")]
    pub served_judge_model: Option<String>,
    /// Exact provider-reported model identifier required for the dataset role.
    #[arg(long = "served-dataset-model", value_name = "MODEL")]
    pub served_dataset_model: Option<String>,
    /// Exact provider-reported model identifier required for the relevance role.
    #[arg(long = "served-relevance-model", value_name = "MODEL")]
    pub served_relevance_model: Option<String>,
    /// Exact provider-reported model identifier required for the reflection role.
    #[arg(long = "served-reflection-model", value_name = "MODEL")]
    pub served_reflection_model: Option<String>,
    /// Cache-only trial tag for task and judge cache entries.
    #[arg(long = "trial-id", value_name = "ID")]
    pub trial_id: Option<String>,
    /// Directory receiving run artifacts.
    #[arg(long = "output-dir", value_name = "PATH")]
    pub output_dir: Option<PathBuf>,
    /// Validate setup and return without running the optimizer.
    #[arg(long = "dry-run")]
    pub dry_run: bool,
    /// Overwrite the source skill after a significant improvement.
    #[arg(long)]
    pub apply: bool,
    /// Skip the `SKILL.probes.jsonl` behavioral gate.
    #[arg(long = "no-lesson-probes")]
    pub no_lesson_probes: bool,
    /// Seed for deterministic runs.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Maximum optimization iterations.
    #[arg(long = "max-iterations", value_name = "N", default_value_t = 10)]
    pub max_iterations: usize,
    /// Significance threshold strictly between 0 and 1.
    #[arg(
        long = "significance-alpha",
        value_name = "ALPHA",
        default_value_t = 0.05
    )]
    pub significance_alpha: f64,
    /// Consent to sending session history to model providers.
    #[arg(long = "consent-sessions")]
    pub consent_sessions: bool,
    /// Optional test command for the candidate test gate; never executed offline.
    #[arg(long = "test-cmd", value_name = "CMD")]
    pub test_cmd: Option<String>,
}

/// Flags for `evolve report`.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct ReportArgs {
    /// Evolution run directory containing `metrics.json` and saved artifacts.
    #[arg(long = "run-dir", value_name = "PATH")]
    pub run_dir: PathBuf,
}

/// Flags for `evolve validate`.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct ValidateArgs {
    /// Skill document or target suite JSON file to validate.
    #[arg(long, value_name = "PATH")]
    pub file: PathBuf,
    /// Override the maximum skill size in characters.
    #[arg(long = "max-skill-size", value_name = "CHARS")]
    pub max_skill_size: Option<usize>,
}

/// Arguments for `evolve verify`.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct VerifyArgs {
    /// Verification subcommand to run, for example `workload-reach`.
    #[arg(value_name = "COMMAND")]
    pub command: String,
    /// Arguments forwarded to the verification subcommand.
    #[arg(
        value_name = "ARG",
        trailing_var_arg = true,
        allow_hyphen_values = true,
        required = false
    )]
    pub args: Vec<String>,
}

/// Dataset source mode accepted by `evolve skill`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum DatasetMode {
    /// Generate examples from the skill document.
    #[default]
    Synthetic,
    /// Load curated examples from a golden dataset.
    Golden,
    /// Import and filter examples from local session history.
    #[value(name = "sessiondb")]
    SessionDb,
}

impl DatasetMode {
    /// Convert to the pipeline evaluation source.
    pub const fn eval_source(self) -> EvalSource {
        match self {
            Self::Synthetic => EvalSource::Synthetic,
            Self::Golden => EvalSource::Golden,
            Self::SessionDb => EvalSource::SessionDb,
        }
    }
}

impl fmt::Display for DatasetMode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Synthetic => "synthetic",
            Self::Golden => "golden",
            Self::SessionDb => "sessiondb",
        })
    }
}

/// Fitness metric accepted by `evolve skill`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum MetricChoice {
    /// Rubric judging through an injected judge.
    #[default]
    Judge,
    /// Offline keyword-overlap scoring.
    Heuristic,
    /// Literal `exact:` and `json:` answer comparison.
    Exact,
}

impl MetricChoice {
    /// Convert to the pipeline metric kind.
    pub const fn metric_kind(self) -> MetricKind {
        match self {
            Self::Judge => MetricKind::Judge,
            Self::Heuristic => MetricKind::Heuristic,
            Self::Exact => MetricKind::Exact,
        }
    }
}

impl fmt::Display for MetricChoice {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Judge => "judge",
            Self::Heuristic => "heuristic",
            Self::Exact => "exact",
        })
    }
}

impl SkillArgs {
    /// Build pipeline options from parsed flags without reading credentials.
    pub fn pipeline_options(&self) -> PipelineOptions {
        let mut options = PipelineOptions::new(self.skill.clone());
        options.iterations = self.max_iterations;
        options.eval_source = self.dataset_mode.eval_source();
        options.dataset_path.clone_from(&self.dataset);
        options.metric = self.metric.metric_kind();
        self.optimizer_model
            .as_deref()
            .unwrap_or_default()
            .clone_into(&mut options.optimizer_model);
        self.eval_model
            .as_deref()
            .unwrap_or_default()
            .clone_into(&mut options.eval_model);
        options.dataset_model.clone_from(&self.dataset_model);
        options.response_cache = !self.no_response_cache;
        options
            .served_task_model
            .clone_from(&self.served_task_model);
        options
            .served_judge_model
            .clone_from(&self.served_judge_model);
        options
            .served_dataset_model
            .clone_from(&self.served_dataset_model);
        options
            .served_relevance_model
            .clone_from(&self.served_relevance_model);
        options
            .served_reflection_model
            .clone_from(&self.served_reflection_model);
        options.trial_id.clone_from(&self.trial_id);
        options.hermes_repo.clone_from(&self.hermes_path);
        options.dry_run = self.dry_run;
        options.apply = self.apply;
        options.output_dir.clone_from(&self.output_dir);
        options.allow_session_data = self.consent_sessions;
        options.lesson_probes = !self.no_lesson_probes;
        options
            .config
            .hermes_agent_path
            .clone_from(&self.hermes_path);
        options.config.seed = self.seed;
        options.config.significance_alpha = self.significance_alpha;
        options
    }
}
