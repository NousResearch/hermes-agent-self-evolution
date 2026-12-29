//! Clap command-line surface and conversions into pipeline options.

use std::fmt;
use std::path::{Path, PathBuf};

use clap::{Args, Parser, Subcommand, ValueEnum};
use hermes_evolve_lm::budget::{DEFAULT_NUM_RETRIES, DEFAULT_TIMEOUT_SECONDS};
use hermes_evolve_pipeline::{EvalSource, MetricKind, OptimizerKind, PipelineOptions};

/// Top-level command-line parser for the `evolve` binary.
#[derive(Debug, Clone, PartialEq, Parser)]
#[command(
    name = "evolve",
    version,
    about = "Skill evolution with offline checks and guarded live HTTP execution",
    long_about = "Command surface for the hermes-evolve workspace. File access is bounded and \
                  symlink-safe, and no subprocesses are spawned. `skill --dry-run`, offline \
                  target operations, routing, reporting, and dataset commands are network-free. \
                  Live skill and target runs use validated OpenAI-compatible HTTP endpoints; \
                  local endpoints are the default and remote HTTPS requires explicit opt-in. \
                  Skill accepts upstream aliases --iterations, --eval-source, --dataset-path, \
                  --hermes-repo, and --allow-session-data; --run-tests and --test-cmd are \
                  recognized but refused because no subprocesses are spawned.",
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
    /// Validate preflight offline or evolve through guarded live HTTP model calls.
    Skill(Box<SkillArgs>),
    /// Inspect one evolution run directory.
    Report(ReportArgs),
    /// Recompute a recorded holdout verdict offline; never calls a model.
    HoldoutReplay(HoldoutReplayArgs),
    /// Validate a skill document or target suite JSON file.
    Validate(ValidateArgs),
    /// Run an offline verification subcommand with safe file transport.
    Verify(VerifyArgs),
    /// Run one metered lesson smoke or replay its saved evidence offline.
    LessonSmoke(LessonSmokeArgs),
    /// Run lesion-validated lesson probes against a candidate skill.
    LessonProbes(LessonProbesArgs),
    /// Freeze or score a paired performance confirmation plan.
    PairGate(PairGateArgs),
    /// Forward arguments to the target-suite command surface.
    Targets(ForwardArgs),
    /// Verify the embedded continuation manifest or run `freeze`, `verify`, `run`, or `report`.
    Continuation(ForwardArgs),
    /// Inspect catalogs, evaluate selectors, and replay routing evidence.
    Routing(RoutingArgs),
    /// Inspect a skill library, run directories, snapshots, or portable reports.
    Monitor(MonitorArgs),
    /// Audit or create bounded dataset splits.
    Dataset(DatasetArgs),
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
    #[arg(long = "hermes-path", alias = "hermes-repo", value_name = "PATH")]
    pub hermes_path: Option<PathBuf>,
    /// Golden dataset path or output path for generated datasets.
    #[arg(long, alias = "dataset-path", value_name = "PATH")]
    pub dataset: Option<PathBuf>,
    /// Dataset source mode.
    #[arg(
        long = "dataset-mode",
        alias = "eval-source",
        value_enum,
        default_value_t = DatasetMode::Synthetic
    )]
    pub dataset_mode: DatasetMode,
    /// Bounded whole-instruction optimizer family.
    #[arg(long, value_enum, default_value_t = OptimizerChoice::Gepa)]
    pub optimizer: OptimizerChoice,
    /// Fitness metric used for scoring.
    #[arg(long, value_enum, default_value_t = MetricChoice::Judge)]
    pub metric: MetricChoice,
    /// Model identifier for the optimizer role.
    #[arg(long = "optimizer-model", value_name = "MODEL")]
    pub optimizer_model: Option<String>,
    /// Model identifier for the evaluation role.
    #[arg(long = "eval-model", value_name = "MODEL")]
    pub eval_model: Option<String>,
    /// Optional model identifier for the judge role (defaults to the task model).
    #[arg(long = "judge-model", value_name = "MODEL")]
    pub judge_model: Option<String>,
    /// Model identifier for the synthetic dataset role.
    #[arg(long = "dataset-model", value_name = "MODEL")]
    pub dataset_model: Option<String>,
    /// Shared OpenAI-compatible endpoint required for live HTTP evolution.
    #[arg(long = "api-base", value_name = "URL")]
    pub api_base: Option<String>,
    /// Environment variable name holding the shared endpoint credential.
    #[arg(long = "api-key-env", value_name = "ENV_NAME")]
    pub api_key_env: Option<String>,
    /// Owner-only regular file holding the shared endpoint credential.
    #[arg(
        long = "api-key-file",
        value_name = "PATH",
        conflicts_with = "api_key_env"
    )]
    pub api_key_file: Option<PathBuf>,
    /// Optional separate endpoint for the reflection role.
    #[arg(long = "reflection-api-base", value_name = "URL")]
    pub reflection_api_base: Option<String>,
    /// Environment variable name holding the reflection endpoint credential.
    #[arg(long = "reflection-api-key-env", value_name = "ENV_NAME")]
    pub reflection_api_key_env: Option<String>,
    /// Owner-only regular file holding the reflection endpoint credential.
    #[arg(
        long = "reflection-api-key-file",
        value_name = "PATH",
        conflicts_with = "reflection_api_key_env"
    )]
    pub reflection_api_key_file: Option<PathBuf>,
    /// Permit remote endpoints; remote routes still require HTTPS and public addresses.
    #[arg(long = "allow-remote-endpoint")]
    pub allow_remote_endpoint: bool,
    /// Allow one exact HTTPS hostname to resolve to private addresses; repeat
    /// for multiple hosts. Loopback, link-local, and cloud metadata addresses
    /// stay refused.
    #[arg(long = "allow-private-host", value_name = "HOST")]
    pub allow_private_hosts: Vec<String>,
    /// Per-request timeout in seconds, greater than zero and at most 300.
    #[arg(
        long = "request-timeout",
        value_name = "SECS",
        allow_hyphen_values = true
    )]
    pub request_timeout: Option<f64>,
    /// Retry count for transient request failures.
    #[arg(long = "lm-retries", value_name = "N")]
    pub lm_retries: Option<u32>,
    /// Optional shared model call limit, at least one when supplied.
    #[arg(long = "max-lm-calls", value_name = "N")]
    pub max_lm_calls: Option<u64>,
    /// Optional shared positive finite wall-clock limit in seconds.
    #[arg(
        long = "max-wall-seconds",
        value_name = "SECS",
        allow_hyphen_values = true
    )]
    pub max_wall_seconds: Option<f64>,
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
    /// Validate setup and return without running the optimizer or making network calls.
    #[arg(long = "dry-run")]
    pub dry_run: bool,
    /// Overwrite the source skill after a significant improvement.
    #[arg(long)]
    pub apply: bool,
    /// Skip the `SKILL.probes.jsonl` behavioral gate.
    #[arg(long = "no-lesson-probes")]
    pub no_lesson_probes: bool,
    /// Holdout category whose baseline-passing rows must keep passing; repeatable.
    #[arg(long = "protect-category", value_name = "CATEGORY")]
    pub protected_categories: Vec<String>,
    /// Row score that counts as a pass for protected categories.
    #[arg(
        long = "protect-pass-threshold",
        value_name = "SCORE",
        allow_hyphen_values = true
    )]
    pub protected_pass_threshold: Option<f64>,
    /// Independent baseline-passing holdout units required per protected category.
    #[arg(long = "protect-min-units", value_name = "N")]
    pub protected_min_units: Option<usize>,
    /// Write local-only holdout evidence for offline verdict replay.
    #[arg(long = "record-holdout")]
    pub record_holdout: bool,
    /// Seed for deterministic runs.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// GEPA only: limit logical slots to this many times the train + val cases.
    /// Feedback scoring, reflection and the holdout are extra; MIPRO ignores this flag.
    #[arg(
        long = "max-iterations",
        alias = "iterations",
        value_name = "N",
        default_value_t = 10
    )]
    pub max_iterations: usize,
    /// GEPA only: start each search case once and count physical task starts.
    #[arg(long = "cap-task-starts")]
    pub cap_task_starts: bool,
    /// Significance threshold strictly between 0 and 1.
    #[arg(
        long = "significance-alpha",
        value_name = "ALPHA",
        default_value_t = 0.05
    )]
    pub significance_alpha: f64,
    /// Consent to sending session history to model providers.
    #[arg(long = "consent-sessions", alias = "allow-session-data")]
    pub consent_sessions: bool,
    /// Include local project transcripts during consented session import.
    #[arg(long = "claude-projects")]
    pub claude_projects: bool,
    /// Let the session relevance judge see the full saved task.
    #[arg(long = "score-saved-task")]
    pub score_saved_task: bool,
    /// Recognized for upstream parity, but refused because subprocesses are never spawned.
    #[arg(long = "run-tests")]
    pub run_tests: bool,
    /// Recognized test command, refused because subprocesses are never spawned.
    #[arg(long = "test-cmd", value_name = "CMD")]
    pub test_cmd: Option<String>,
}

/// Inputs for `evolve pair-gate`.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct PairGateArgs {
    /// Request document to freeze, or frozen plan to score.
    #[arg(value_name = "PLAN")]
    pub plan: PathBuf,
    /// Evidence rows to score; omit to freeze a plan.
    #[arg(value_name = "EVIDENCE")]
    pub evidence: Option<PathBuf>,
    /// External commitment required when scoring.
    #[arg(long, value_name = "DIGEST")]
    pub commitment: Option<String>,
    /// Earlier run file, or a plan/evidence pair as two values; repeat per run.
    #[arg(
        long = "prior",
        value_name = "PATH",
        action = clap::ArgAction::Append,
        num_args = 1..=2
    )]
    pub prior: Vec<PathBuf>,
}

/// Flags for `evolve holdout-replay`.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct HoldoutReplayArgs {
    /// Run directory containing `metrics.json` and `holdout_evidence.jsonl`.
    #[arg(value_name = "RUN_DIR")]
    pub run_dir: PathBuf,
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
    /// Verification subcommand to run, for example `rival-confirmation`,
    /// `shared-confirmation`, `campaign-usage` or `label-sensitivity`.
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

/// Arguments forwarded verbatim to a delegated command surface.
#[derive(Debug, Clone, Default, PartialEq, Eq, Args)]
pub struct ForwardArgs {
    /// Arguments forwarded to the delegated command.
    #[arg(
        value_name = "ARG",
        trailing_var_arg = true,
        allow_hyphen_values = true,
        required = false
    )]
    pub args: Vec<String>,
}

/// Arguments for `evolve lesson-smoke`.
#[derive(Debug, Clone, PartialEq, Args)]
pub struct LessonSmokeArgs {
    /// Smoke operation to execute.
    #[command(subcommand)]
    pub command: LessonSmokeCommand,
}

/// Lesson-smoke operations.
#[derive(Debug, Clone, PartialEq, Subcommand)]
pub enum LessonSmokeCommand {
    /// Send one metered request for the pinned public probe.
    Run(LessonSmokeRunArgs),
    /// Replay the saved plan, receipt and result offline.
    Verify(LessonSmokeVerifyArgs),
}

/// Flags for `evolve lesson-smoke run`; every flag is required.
#[derive(Debug, Clone, PartialEq, Args)]
pub struct LessonSmokeRunArgs {
    /// Request mode; only `smoke` is accepted.
    #[arg(long, value_name = "MODE")]
    pub mode: String,
    /// Request provider; only `nous` is accepted.
    #[arg(long, value_name = "PROVIDER")]
    pub provider: String,
    /// Exact approved route identifier.
    #[arg(long, value_name = "IDENTIFIER")]
    pub model: String,
    /// Output token limit.
    #[arg(long = "max-tokens", value_name = "N", allow_hyphen_values = true)]
    pub max_tokens: i64,
    /// Request count; must be one.
    #[arg(long = "max-requests", value_name = "N", allow_hyphen_values = true)]
    pub max_requests: i64,
    /// Positive finite charge cap in USD.
    #[arg(long = "max-usd", value_name = "USD", allow_hyphen_values = true)]
    pub max_usd: f64,
    /// Pinned probe identifier.
    #[arg(long = "lesson-id", value_name = "ID")]
    pub lesson_id: String,
    /// Result path; plan and receipt paths derive from it.
    #[arg(long, value_name = "PATH")]
    pub out: PathBuf,
}

/// Arguments for `evolve lesson-smoke verify`.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct LessonSmokeVerifyArgs {
    /// Result path written by `run`.
    #[arg(value_name = "PATH")]
    pub out: PathBuf,
}

/// Arguments for `evolve lesson-probes`.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct LessonProbesArgs {
    /// Baseline `SKILL.md` path.
    #[arg(long, value_name = "PATH")]
    pub baseline: PathBuf,
    /// Candidate `SKILL.md` path.
    #[arg(long, value_name = "PATH")]
    pub candidate: PathBuf,
    /// Probe sidecar path; defaults to `SKILL.probes.jsonl` next to the baseline.
    #[arg(long, value_name = "PATH")]
    pub probes: Option<PathBuf>,
    /// Probe responder; only the offline `extractive` responder is available.
    #[arg(long, value_name = "RESPONDER", default_value = "extractive")]
    pub responder: String,
    /// Write the JSON report here.
    #[arg(long, value_name = "PATH")]
    pub report: Option<PathBuf>,
}

/// Arguments for `evolve routing`.
#[derive(Debug, Clone, PartialEq, Args)]
pub struct RoutingArgs {
    /// Routing operation to execute.
    #[command(subcommand)]
    pub command: RoutingCommand,
}

/// Routing operations backed by the routing library.
#[derive(Debug, Clone, PartialEq, Subcommand)]
pub enum RoutingCommand {
    /// Summarize a skill directory as a routing catalog.
    Catalog(RoutingCatalogArgs),
    /// Evaluate the default lexical selector on a labelled dataset, or
    /// score recorded external predictions on one split.
    Evaluate(RoutingDatasetArgs),
    /// Replay a trace, or summarize the counterbalanced collection plan.
    Order(RoutingOrderArgs),
    /// Audit shortlist reachability and body-fill behavior.
    Shortlist(RoutingShortlistArgs),
    /// Run the offline benchmark with ablations and negative controls.
    Benchmark(RoutingBenchmarkArgs),
}

/// Catalog inputs shared by routing operations.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct RoutingCatalogArgs {
    /// Directory containing `SKILL.md` documents.
    #[arg(
        long = "skills",
        value_name = "DIR",
        aliases = ["skills-dir", "dir", "root"]
    )]
    pub skills: PathBuf,
}

/// Catalog and labelled-dataset inputs.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct RoutingDatasetArgs {
    /// Directory containing `SKILL.md` documents.
    #[arg(
        long = "skills",
        value_name = "DIR",
        aliases = ["skills-dir", "dir", "root"]
    )]
    pub skills: PathBuf,
    /// JSONL file of labelled routing requests.
    #[arg(
        long = "dataset",
        value_name = "PATH",
        aliases = ["dataset-path", "data", "file"]
    )]
    pub dataset: PathBuf,
    /// JSONL file of recorded external selector outputs to replay.
    #[arg(long = "predictions", value_name = "PATH", aliases = ["predictions-path"])]
    pub predictions: Option<PathBuf>,
    /// Dataset split scored with `--predictions`, named before collection.
    #[arg(long = "split", value_name = "NAME", default_value = "test")]
    pub split: String,
}

/// Order-stress inputs.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct RoutingOrderArgs {
    /// Directory containing `SKILL.md` documents.
    #[arg(
        long = "skills",
        value_name = "DIR",
        aliases = ["skills-dir", "dir", "root"]
    )]
    pub skills: PathBuf,
    /// JSONL file of labelled routing requests.
    #[arg(
        long = "dataset",
        value_name = "PATH",
        aliases = ["dataset-path", "data", "file"]
    )]
    pub dataset: PathBuf,
    /// Optional JSONL trace to replay against the frozen collection plan.
    #[arg(long = "trace", value_name = "PATH", aliases = ["rows", "input"])]
    pub trace: Option<PathBuf>,
    /// Require prompt digests in every replayed trace row.
    #[arg(long = "require-prompt")]
    pub require_prompt: bool,
}

/// Shortlist inputs.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct RoutingShortlistArgs {
    /// Directory containing `SKILL.md` documents.
    #[arg(
        long = "skills",
        value_name = "DIR",
        aliases = ["skills-dir", "dir", "root"]
    )]
    pub skills: PathBuf,
    /// JSONL file of labelled routing requests.
    #[arg(
        long = "dataset",
        value_name = "PATH",
        aliases = ["dataset-path", "data", "file"]
    )]
    pub dataset: PathBuf,
    /// Shortlist width.
    #[arg(long = "k", value_name = "N", default_value_t = 3)]
    pub k: usize,
}

/// Benchmark inputs.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct RoutingBenchmarkArgs {
    /// Directory containing `SKILL.md` documents.
    #[arg(
        long = "skills",
        value_name = "DIR",
        aliases = ["skills-dir", "dir", "root"]
    )]
    pub skills: PathBuf,
    /// JSONL file of labelled routing requests.
    #[arg(
        long = "dataset",
        value_name = "PATH",
        aliases = ["dataset-path", "data", "file"]
    )]
    pub dataset: PathBuf,
    /// Optional catalog skill to broaden in the benchmark section.
    #[arg(long = "broaden", value_name = "SKILL", aliases = ["skill"])]
    pub broaden: Option<String>,
}

/// Arguments for `evolve monitor`.
#[derive(Debug, Clone, PartialEq, Args)]
pub struct MonitorArgs {
    /// Monitoring operation to execute.
    #[command(subcommand)]
    pub command: MonitorCommand,
}

/// Read-only monitoring operations and portable report export.
#[derive(Debug, Clone, PartialEq, Subcommand)]
pub enum MonitorCommand {
    /// Inventory skills below one or more roots.
    Inventory(MonitorInventoryArgs),
    /// Report exact, same-name, and near duplicates in a skill library.
    Duplicates(MonitorDuplicatesArgs),
    /// Inspect one evolution run directory.
    Inspect(MonitorInspectArgs),
    /// Write a snapshot of one skill library.
    Snapshot(MonitorSnapshotArgs),
    /// Compare two library snapshots.
    DiffSnapshots(MonitorDiffArgs),
    /// Render a portable library summary.
    Portable(MonitorPortableArgs),
}

/// Skill roots shared by inventory, snapshot, and portable commands.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct MonitorInventoryArgs {
    /// Skill root to walk; repeat for multiple roots.
    #[arg(
        long = "root",
        value_name = "DIR",
        required = true,
        aliases = ["skills", "path"]
    )]
    pub roots: Vec<PathBuf>,
    /// Optional dataset root used to compute readiness metadata.
    #[arg(long = "datasets", value_name = "DIR", alias = "dataset-root")]
    pub datasets: Option<PathBuf>,
    /// Skip dot-prefixed and excluded skill directories.
    #[arg(long = "visible-only")]
    pub visible_only: bool,
}

/// Duplicate-report inputs.
#[derive(Debug, Clone, PartialEq, Args)]
pub struct MonitorDuplicatesArgs {
    /// Skill root to walk; repeat for multiple roots.
    #[arg(
        long = "root",
        value_name = "DIR",
        required = true,
        aliases = ["skills", "path"]
    )]
    pub roots: Vec<PathBuf>,
    /// Optional dataset root used to compute readiness metadata.
    #[arg(long = "datasets", value_name = "DIR", alias = "dataset-root")]
    pub datasets: Option<PathBuf>,
    /// Skip dot-prefixed and excluded skill directories.
    #[arg(long = "visible-only")]
    pub visible_only: bool,
    /// Optional near-duplicate Jaccard threshold in the inclusive range 0 to 1.
    #[arg(long = "threshold", value_name = "RATIO")]
    pub threshold: Option<f64>,
}

/// Run-inspection inputs.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct MonitorInspectArgs {
    /// Run directory containing `metrics.json` and saved artifacts.
    #[arg(long = "run-dir", value_name = "PATH", aliases = ["run", "path"])]
    pub run_dir: PathBuf,
    /// Compare the live skill with recorded baseline and evolved bodies.
    #[arg(long = "live")]
    pub live: bool,
}

/// Snapshot inputs.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct MonitorSnapshotArgs {
    /// Skill root to walk; repeat for multiple roots.
    #[arg(
        long = "root",
        value_name = "DIR",
        required = true,
        aliases = ["skills", "path"]
    )]
    pub roots: Vec<PathBuf>,
    /// Optional dataset root used to compute readiness metadata.
    #[arg(long = "datasets", value_name = "DIR", alias = "dataset-root")]
    pub datasets: Option<PathBuf>,
    /// Snapshot file to write atomically outside every skill root.
    #[arg(long = "out", value_name = "PATH", alias = "output")]
    pub out: PathBuf,
    /// Skip dot-prefixed and excluded skill directories.
    #[arg(long = "visible-only")]
    pub visible_only: bool,
}

/// Snapshot-diff inputs.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct MonitorDiffArgs {
    /// Current snapshot file.
    #[arg(long = "current", value_name = "PATH", alias = "after")]
    pub current: PathBuf,
    /// Previous snapshot file.
    #[arg(long = "previous", value_name = "PATH", alias = "before")]
    pub previous: PathBuf,
}

/// Portable summary inputs.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct MonitorPortableArgs {
    /// Skill root to walk; repeat for multiple roots.
    #[arg(
        long = "root",
        value_name = "DIR",
        required = true,
        aliases = ["skills", "path"]
    )]
    pub roots: Vec<PathBuf>,
    /// Optional dataset root used to compute readiness metadata.
    #[arg(long = "datasets", value_name = "DIR", alias = "dataset-root")]
    pub datasets: Option<PathBuf>,
    /// Report file to write atomically.
    #[arg(long = "out", value_name = "PATH", alias = "output")]
    pub out: PathBuf,
    /// Report format: `html`, `markdown`, or `json`.
    #[arg(long = "format", value_name = "FORMAT", default_value = "markdown")]
    pub format: String,
    /// Report title.
    #[arg(
        long = "title",
        value_name = "TEXT",
        default_value = "Skill library summary"
    )]
    pub title: String,
    /// Skip dot-prefixed and excluded skill directories.
    #[arg(long = "visible-only")]
    pub visible_only: bool,
}

/// Arguments for `evolve dataset`.
#[derive(Debug, Clone, PartialEq, Args)]
pub struct DatasetArgs {
    /// Dataset operation to execute.
    #[command(subcommand)]
    pub command: DatasetCommand,
}

/// Dataset operations backed by bounded JSONL helpers.
#[derive(Debug, Clone, PartialEq, Subcommand)]
pub enum DatasetCommand {
    /// Audit split balance, leakage, repeated tasks, and diversity.
    Audit(DatasetAuditArgs),
    /// Link related cases and write deterministic train, val, and holdout files.
    Split(DatasetSplitArgs),
}

/// Dataset audit inputs.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct DatasetAuditArgs {
    /// Dataset directory or single JSONL file.
    #[arg(value_name = "INPUT", required = false)]
    pub input: Option<PathBuf>,
    /// Dataset directory or single JSONL file.
    #[arg(
        long = "input",
        value_name = "PATH",
        aliases = ["file", "path", "dataset", "data"],
        conflicts_with = "input"
    )]
    pub input_option: Option<PathBuf>,
    /// Split seed used when the input is a single JSONL file.
    #[arg(long = "seed", default_value_t = 0)]
    pub seed: i64,
    /// Check the holdout against saved earlier train and validation splits.
    ///
    /// Repeating the flag is a usage error: run one audit per earlier history.
    #[arg(long = "previous", value_name = "DIR")]
    pub previous: Option<PathBuf>,
}

/// Dataset split inputs.
#[derive(Debug, Clone, PartialEq, Args)]
pub struct DatasetSplitArgs {
    /// Source JSONL file.
    #[arg(value_name = "INPUT", required = false)]
    pub input: Option<PathBuf>,
    /// Source JSONL file.
    #[arg(
        long = "input",
        value_name = "PATH",
        aliases = ["file", "path", "dataset", "data"],
        conflicts_with = "input"
    )]
    pub input_option: Option<PathBuf>,
    /// Output directory for `train.jsonl`, `val.jsonl`, and `holdout.jsonl`.
    #[arg(long = "out", value_name = "DIR", alias = "output")]
    pub out: PathBuf,
    /// Split seed.
    #[arg(long = "seed", default_value_t = 0)]
    pub seed: i64,
    /// Training fraction.
    #[arg(long = "train-ratio", value_name = "RATIO", default_value_t = 0.5)]
    pub train_ratio: f64,
    /// Validation fraction.
    #[arg(long = "val-ratio", value_name = "RATIO", default_value_t = 0.25)]
    pub val_ratio: f64,
}

impl DatasetAuditArgs {
    /// Return the positional or flag-supplied input path.
    pub fn input_path(&self) -> Option<&Path> {
        self.input_option.as_deref().or(self.input.as_deref())
    }
}

impl DatasetSplitArgs {
    /// Return the positional or flag-supplied input path.
    pub fn input_path(&self) -> Option<&Path> {
        self.input_option.as_deref().or(self.input.as_deref())
    }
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

/// Optimizer family accepted by `evolve skill`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum OptimizerChoice {
    /// Reflective minibatch search.
    #[default]
    Gepa,
    /// Bounded whole-instruction proposal search.
    Mipro,
}

impl OptimizerChoice {
    /// Convert to the pipeline optimizer kind.
    pub const fn optimizer_kind(self) -> OptimizerKind {
        match self {
            Self::Gepa => OptimizerKind::Gepa,
            Self::Mipro => OptimizerKind::Mipro,
        }
    }
}

impl fmt::Display for OptimizerChoice {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Gepa => "gepa",
            Self::Mipro => "mipro",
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
        options.cap_task_starts = self.cap_task_starts;
        options.eval_source = self.dataset_mode.eval_source();
        options.dataset_path.clone_from(&self.dataset);
        options.optimizer = self.optimizer.optimizer_kind();
        options.metric = self.metric.metric_kind();
        self.optimizer_model
            .as_deref()
            .unwrap_or_default()
            .clone_into(&mut options.optimizer_model);
        self.eval_model
            .as_deref()
            .unwrap_or_default()
            .clone_into(&mut options.eval_model);
        options.judge_model.clone_from(&self.judge_model);
        options.dataset_model.clone_from(&self.dataset_model);
        options.api_base.clone_from(&self.api_base);
        options.api_key_env.clone_from(&self.api_key_env);
        options
            .reflection_api_base
            .clone_from(&self.reflection_api_base);
        options
            .reflection_api_key_env
            .clone_from(&self.reflection_api_key_env);
        options.allow_remote_endpoint = self.allow_remote_endpoint;
        options
            .allow_private_hosts
            .clone_from(&self.allow_private_hosts);
        options.request_timeout = self.request_timeout.unwrap_or(DEFAULT_TIMEOUT_SECONDS);
        options.lm_retries = self.lm_retries.unwrap_or(DEFAULT_NUM_RETRIES);
        options.max_lm_calls = self.max_lm_calls;
        options.max_wall_seconds = self.max_wall_seconds;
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
        options.run_tests = self.run_tests || self.test_cmd.is_some();
        options.dry_run = self.dry_run;
        options.apply = self.apply;
        options.output_dir.clone_from(&self.output_dir);
        options.allow_session_data = self.consent_sessions;
        options.claude_projects = self.claude_projects;
        options.score_saved_task = self.score_saved_task;
        options.lesson_probes = !self.no_lesson_probes;
        options
            .protected_categories
            .clone_from(&self.protected_categories);
        options.protected_pass_threshold = self.protected_pass_threshold;
        options.protected_min_units = self.protected_min_units;
        options.record_holdout = self.record_holdout;
        options
            .config
            .hermes_agent_path
            .clone_from(&self.hermes_path);
        options.config.seed = self.seed;
        options.config.significance_alpha = self.significance_alpha;
        options
    }
}
