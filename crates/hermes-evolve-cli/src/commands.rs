//! Subcommand implementations backed by workspace crates.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use hermes_evolve_continuation::cli as continuation_cli;
use hermes_evolve_continuation::cli::CliContext;
use hermes_evolve_continuation::nous::{Nous, SmokeAuthorization};
use hermes_evolve_continuation::runner::Model as _;
use hermes_evolve_continuation::tasks;
use hermes_evolve_core::config::EvolutionConfig;
use hermes_evolve_dataset::audit::{NEAR_DUPLICATE_THRESHOLD, audit_dataset};
use hermes_evolve_dataset::io::{load_dataset_dir, load_jsonl, save_dataset};
use hermes_evolve_dataset::split::{link_related, split_examples};
use hermes_evolve_dataset::types::{DatasetSplit, Split};
use hermes_evolve_gates::ConstraintValidator;
use hermes_evolve_lm::budget::{DEFAULT_NUM_RETRIES, DEFAULT_TIMEOUT_SECONDS, MAX_NUM_RETRIES};
use hermes_evolve_lm::client::ChatMessage;
use hermes_evolve_lm::roles::{Endpoint, SecretKey};
use hermes_evolve_optimize::lesson_probes::{
    ProbeReport, ResponderError, extractive_responder, load_probes, run_probes, sidecar_for,
    unguarded_lessons,
};
use hermes_evolve_optimize::lesson_smoke::{self, RunOptions, SmokeDispatch, SmokeReply};
use hermes_evolve_optimize::skill_module::load_skill;
use hermes_evolve_pipeline::fsutil;
use hermes_evolve_pipeline::mock::{ScriptedPredictor, StaticDatasetProvider, StaticOptimizer};
use hermes_evolve_pipeline::protected_holdout::ProtectedRule;
use hermes_evolve_pipeline::{PipelineDependencies, evolve};
use hermes_evolve_report::library::{
    DuplicateReport, Inventory, InventoryOptions, RunInfo, SnapshotDiff, compare_snapshot,
    duplicate_report, duplicate_report_with, inspect_run, inventory_with, read_snapshot,
    snapshot_view, write_snapshot,
};
use hermes_evolve_report::{
    ReportField, ReportFormat, ReportTable, ReportValue, SummaryBlock, SummaryReport,
    SummarySection, write_portable_report,
};
use hermes_evolve_routing::benchmark;
use hermes_evolve_routing::catalog::SkillCatalog;
use hermes_evolve_routing::dataset::RoutingDataset;
use hermes_evolve_routing::evaluate::evaluate as evaluate_routing;
use hermes_evolve_routing::order;
use hermes_evolve_routing::selectors::{LexicalSelector, PredictionsSelector};
use hermes_evolve_routing::shortlist;
use hermes_evolve_stats::pair_gate::{self, PriorRun};
use hermes_evolve_targets::cli as targets_cli;
use hermes_evolve_targets::contract::parse_suite;
use hermes_evolve_verification::cli as verification_cli;
use hermes_evolve_verification::cli::CliTransport;
use hermes_evolve_verification::error::VerificationError;
use hermes_evolve_verification::util::{MAX_DOCUMENT_BYTES, read_bounded, write_bytes};
use serde::Serialize;
use serde_json::{Value, json};

use crate::args::{
    DatasetArgs, DatasetAuditArgs, DatasetCommand, DatasetSplitArgs, ForwardArgs,
    HoldoutReplayArgs, LessonProbesArgs, LessonSmokeArgs, LessonSmokeCommand, MonitorArgs,
    MonitorCommand, MonitorDiffArgs, MonitorDuplicatesArgs, MonitorInspectArgs,
    MonitorInventoryArgs, MonitorPortableArgs, MonitorSnapshotArgs, PairGateArgs, ReportArgs,
    RoutingArgs, RoutingBenchmarkArgs, RoutingCatalogArgs, RoutingCommand, RoutingDatasetArgs,
    RoutingOrderArgs, RoutingShortlistArgs, SkillArgs, ValidateArgs, VerifyArgs,
};
use crate::{Cli, CliError, Command, ExitCode};

/// Hard byte cap applied to validation file reads.
const MAX_VALIDATE_BYTES: usize = 16 * 1024 * 1024;
/// Total number of crates in the hermes-evolve workspace.
const WORKSPACE_CRATE_COUNT: usize = 20;

/// Captured output and status for one executed command.
pub(crate) struct CommandOutput {
    /// Process exit code.
    pub(crate) code: ExitCode,
    /// Standard output text.
    pub(crate) stdout: String,
    /// Standard error text.
    pub(crate) stderr: String,
}

/// Execute one parsed command.
pub(crate) fn execute(cli: &Cli, context: &CliContext) -> Result<CommandOutput, CliError> {
    match &cli.command {
        Command::Skill(args) => run_skill(args.as_ref(), cli.json),
        Command::Report(args) => run_report(args, cli.json),
        Command::HoldoutReplay(args) => run_holdout_replay(args, cli.json),
        Command::Validate(args) => run_validate(args, cli.json),
        Command::Verify(args) => Ok(run_verify(args)),
        Command::LessonSmoke(args) => run_lesson_smoke(args, context),
        Command::LessonProbes(args) => run_lesson_probes(args, cli.json),
        Command::PairGate(args) => run_pair_gate(args),
        Command::Targets(args) => run_targets(args),
        Command::Continuation(args) => run_continuation(args, cli.json),
        Command::Routing(args) => run_routing(args, cli.json),
        Command::Monitor(args) => run_monitor(args, cli.json),
        Command::Dataset(args) => run_dataset(args, cli.json),
        Command::Version => run_version(cli.json),
    }
}

/// Run offline skill preflight or guarded live HTTP evolution.
fn run_skill(args: &SkillArgs, json: bool) -> Result<CommandOutput, CliError> {
    if args.cap_task_starts && args.optimizer != crate::args::OptimizerChoice::Gepa {
        return Err(CliError::message(
            "--cap-task-starts requires --optimizer gepa",
        ));
    }
    validate_skill_paths(args)?;
    if args.test_cmd.is_some() {
        return Err(CliError::message(
            "--test-cmd is refused: the pure-Rust CLI never executes subprocesses",
        ));
    }
    if args.run_tests {
        return Err(CliError::message(
            "--run-tests is refused: the pure-Rust CLI never executes subprocesses",
        ));
    }
    validate_skill_options(args)?;
    let api_key = read_file_api_key(args.api_key_file.as_deref(), "--api-key-file")?;
    let reflection_api_key = read_file_api_key(
        args.reflection_api_key_file.as_deref(),
        "--reflection-api-key-file",
    )?;
    let options = args.pipeline_options();
    let result = if args.dry_run {
        let predictor = ScriptedPredictor::new();
        let dataset = StaticDatasetProvider::new(DatasetSplit::default());
        let mut optimizer = StaticOptimizer::unchanged();
        evolve(
            &options,
            PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
        )?
    } else {
        crate::live::run_live_skill(&options, api_key.as_ref(), reflection_api_key)?
    };
    let code = ExitCode::from_status(result.status_str());
    let stdout = if json {
        let value = result.to_value();
        format!("{}\n", serde_json::to_string_pretty(&value)?)
    } else {
        let status = result.status_str();
        let skill_path = result.skill_path.display();
        let exit_code = code.code();
        format!("status: {status}\nskill_path: {skill_path}\nexit_code: {exit_code}\n")
    };
    let stderr = result
        .metric("message")
        .and_then(Value::as_str)
        .map_or_else(String::new, |message| format!("{message}\n"));
    Ok(CommandOutput {
        code,
        stdout,
        stderr,
    })
}

fn read_file_api_key(path: Option<&Path>, flag: &str) -> Result<Option<SecretKey>, CliError> {
    path.map(|path| {
        hermes_evolve_core::fs::read_api_key_file(path)
            .map(SecretKey::new)
            .map_err(|error| CliError::message(format!("invalid {flag}: {error}")))
    })
    .transpose()
}

fn validate_skill_options(args: &SkillArgs) -> Result<(), CliError> {
    ProtectedRule::build(
        &args.protected_categories,
        args.protected_pass_threshold,
        args.protected_min_units,
    )
    .map_err(|error| CliError::message(error.to_string()))?;
    if args.max_iterations == 0 {
        return Err(CliError::message("Iterations must be positive"));
    }
    if !args.significance_alpha.is_finite()
        || args.significance_alpha <= 0.0
        || args.significance_alpha >= 1.0
    {
        return Err(CliError::message(
            "significance_alpha must be strictly between 0 and 1",
        ));
    }
    let timeout = args.request_timeout.unwrap_or(DEFAULT_TIMEOUT_SECONDS);
    if !timeout.is_finite() || timeout <= 0.0 || timeout > 300.0 {
        return Err(CliError::message(
            "--request-timeout must be finite and in (0, 300] seconds",
        ));
    }
    if args.lm_retries.unwrap_or(DEFAULT_NUM_RETRIES) > MAX_NUM_RETRIES {
        return Err(CliError::message(format!(
            "--lm-retries must be in [0, {MAX_NUM_RETRIES}]"
        )));
    }
    if args.max_lm_calls == Some(0) {
        return Err(CliError::message("--max-lm-calls must be at least 1"));
    }
    if args
        .max_wall_seconds
        .is_some_and(|seconds| !seconds.is_finite() || seconds <= 0.0)
    {
        return Err(CliError::message(
            "--max-wall-seconds must be a positive finite number",
        ));
    }
    if args.api_key_file.is_some() && args.api_base.is_none() {
        return Err(CliError::message("--api-key-file needs --api-base"));
    }
    if args.reflection_api_key_file.is_some() && args.reflection_api_base.is_none() {
        return Err(CliError::message(
            "--reflection-api-key-file needs --reflection-api-base",
        ));
    }
    for (flag, name) in [
        ("--api-key-env", args.api_key_env.as_deref()),
        (
            "--reflection-api-key-env",
            args.reflection_api_key_env.as_deref(),
        ),
    ] {
        if let Some(name) = name {
            Endpoint::new("http://127.0.0.1/v1", Some(name), false)
                .map_err(|error| CliError::message(format!("invalid {flag}: {error}")))?;
        }
    }
    if !args.dry_run
        && (args
            .eval_model
            .as_deref()
            .is_none_or(|model| model.trim().is_empty())
            || args
                .optimizer_model
                .as_deref()
                .is_none_or(|model| model.trim().is_empty()))
    {
        return Err(CliError::message(
            "live HTTP evolution requires --eval-model and --optimizer-model",
        ));
    }
    if !args.dry_run
        && args
            .api_base
            .as_deref()
            .is_none_or(|base| base.trim().is_empty())
    {
        return Err(CliError::message(
            "live HTTP evolution requires --api-base; use --dry-run for offline preflight",
        ));
    }
    Ok(())
}

/// Refuse symbolic links in every user-supplied skill path.
///
/// A leading `~` component is expanded against the process home directory
/// before the check, so `--output-dir ~/symlink` is refused before any dataset
/// or model HTTP request.
fn validate_skill_paths(args: &SkillArgs) -> Result<(), CliError> {
    refuse_symlink(&fsutil::expand_tilde(Path::new(args.skill.as_str())))?;
    for path in [
        args.hermes_path.as_deref(),
        args.dataset.as_deref(),
        args.output_dir.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        refuse_symlink(&fsutil::expand_tilde(path))?;
    }
    Ok(())
}

/// Replay one recorded holdout verdict offline and render the result.
fn run_holdout_replay(args: &HoldoutReplayArgs, json: bool) -> Result<CommandOutput, CliError> {
    match hermes_evolve_pipeline::holdout_replay::replay(&args.run_dir) {
        Ok(report) => {
            let stdout = if json {
                format!("{}\n", serde_json::to_string_pretty(&report)?)
            } else {
                format!(
                    "Verdict reproduced ({} rows, {} votes)\n  {}: baseline {:.3} -> evolved {:.3} ({:+.3}, p={:.3})\n",
                    report.rows,
                    report.units,
                    report.status,
                    report.baseline_score,
                    report.evolved_score,
                    report.improvement,
                    report.p_value,
                )
            };
            Ok(CommandOutput {
                code: ExitCode::Success,
                stdout,
                stderr: String::new(),
            })
        }
        Err(error) => {
            let code = ExitCode::from_i32(i32::from(error.exit_code()));
            Ok(CommandOutput {
                code,
                stdout: String::new(),
                stderr: format!("holdout replay: {error}\n"),
            })
        }
    }
}

fn run_report(args: &ReportArgs, json: bool) -> Result<CommandOutput, CliError> {
    validate_directory(args.run_dir.as_path(), "run directory")?;
    let info = inspect_run(args.run_dir.as_path(), false);
    let stdout = if json {
        format!("{}\n", serde_json::to_string_pretty(&info)?)
    } else {
        let mut lines = vec![
            format!("run_dir: {}", info.run_dir),
            format!("status: {}", info.status_text().unwrap_or("unknown")),
            format!("skill_slug: {}", info.skill_slug),
            format!("timestamp: {}", info.timestamp),
            format!(
                "artifacts: baseline_skill.md={} evolved_skill.md={} skill.diff={}",
                yes_no(info.artifacts.baseline_skill_md),
                yes_no(info.artifacts.evolved_skill_md),
                yes_no(info.artifacts.skill_diff)
            ),
        ];
        if info.findings.is_empty() {
            lines.push("findings: none".to_owned());
        } else {
            for finding in &info.findings {
                lines.push(format!("finding: {finding}"));
            }
        }
        format!("{}\n", lines.join("\n"))
    };
    Ok(CommandOutput {
        code: ExitCode::Success,
        stdout,
        stderr: String::new(),
    })
}

/// Validate a skill document or target suite file.
fn run_validate(args: &ValidateArgs, json: bool) -> Result<CommandOutput, CliError> {
    let text = fsutil::read_bounded_utf8(args.file.as_path(), MAX_VALIDATE_BYTES)?;
    let file = args.file.to_string_lossy().into_owned();
    let report = build_validation_report(&text, &file, args.max_skill_size);
    let stdout = if json {
        format!("{}\n", serde_json::to_string_pretty(&report)?)
    } else {
        render_validation_report(&report)
    };
    if report.valid {
        Ok(CommandOutput {
            code: ExitCode::Success,
            stdout,
            stderr: String::new(),
        })
    } else {
        let summary = validation_failure_summary(&report);
        let file = args.file.display();
        Ok(CommandOutput {
            code: ExitCode::Error,
            stdout,
            stderr: format!("error: validation failed for {file}: {summary}\n"),
        })
    }
}

/// Summarize failing validation checks for standard error.
fn validation_failure_summary(report: &ValidationReport) -> String {
    let failed: Vec<String> = report
        .checks
        .iter()
        .filter(|check| !check.passed)
        .map(|check| format!("{}: {}", check.name, check.message))
        .collect();
    if failed.is_empty() {
        match &report.message {
            Some(message) => message.clone(),
            None => "validation failed".to_owned(),
        }
    } else {
        failed.join("; ")
    }
}

/// One validation check rendered to text or JSON.
#[derive(Debug, Serialize)]
struct ValidationCheck {
    name: String,
    passed: bool,
    message: String,
    details: Option<String>,
}

/// Result of validating one skill or target suite file.
#[derive(Debug, Serialize)]
struct ValidationReport {
    file: String,
    kind: &'static str,
    valid: bool,
    checks: Vec<ValidationCheck>,
    message: Option<String>,
}

/// Select skill or target validation based on the document prefix.
fn build_validation_report(
    text: &str,
    file: &str,
    max_skill_size: Option<usize>,
) -> ValidationReport {
    let trimmed = text.strip_prefix('\u{feff}').unwrap_or(text).trim_start();
    if trimmed.starts_with('{') {
        validate_target_suite(trimmed, file)
    } else {
        validate_skill_text(text, file, max_skill_size)
    }
}

/// Parse and validate a target suite JSON document.
fn validate_target_suite(text: &str, file: &str) -> ValidationReport {
    match serde_json::from_str::<Value>(text) {
        Err(error) => invalid_target_report(file, format!("invalid target suite JSON: {error}")),
        Ok(value) => match parse_suite(&value) {
            Ok(suite) => ValidationReport {
                file: file.to_owned(),
                kind: "target",
                valid: true,
                checks: vec![ValidationCheck {
                    name: "target_suite".to_owned(),
                    passed: true,
                    message: format!(
                        "target {} ({}) validated with {} labels and {} examples",
                        suite.target.name,
                        suite.target.kind,
                        suite.cards.len(),
                        suite.examples.len()
                    ),
                    details: None,
                }],
                message: None,
            },
            Err(error) => invalid_target_report(file, error.to_string()),
        },
    }
}

/// Build an invalid target suite report.
fn invalid_target_report(file: &str, message: String) -> ValidationReport {
    ValidationReport {
        file: file.to_owned(),
        kind: "target",
        valid: false,
        checks: vec![ValidationCheck {
            name: "target_suite".to_owned(),
            passed: false,
            message: message.clone(),
            details: None,
        }],
        message: Some(message),
    }
}

/// Validate a Markdown skill against the gate constraints.
fn validate_skill_text(text: &str, file: &str, max_skill_size: Option<usize>) -> ValidationReport {
    let mut config = EvolutionConfig {
        hermes_agent_path: None,
        ..EvolutionConfig::default()
    };
    if let Some(limit) = max_skill_size {
        config.max_skill_size = limit;
    }
    let validator = ConstraintValidator::new(config);
    let results = validator.validate_all_named(text, "skill", None);
    let valid = results.iter().all(|result| result.passed);
    let checks = results
        .into_iter()
        .map(|result| ValidationCheck {
            name: result.constraint_name.to_owned(),
            passed: result.passed,
            message: result.message,
            details: result.details,
        })
        .collect();
    ValidationReport {
        file: file.to_owned(),
        kind: "skill",
        valid,
        checks,
        message: if valid {
            None
        } else {
            Some("skill failed one or more constraints".to_owned())
        },
    }
}

/// Render one validation report as deterministic plain text.
fn render_validation_report(report: &ValidationReport) -> String {
    let mut lines = vec![
        format!("valid: {}", report.valid),
        format!("kind: {}", report.kind),
        format!("file: {}", report.file),
    ];
    for check in &report.checks {
        let status = if check.passed { "passed" } else { "failed" };
        lines.push(format!("{}: {status} - {}", check.name, check.message));
        if let Some(details) = &check.details {
            lines.push(format!("details: {details}"));
        }
    }
    if let Some(message) = &report.message {
        lines.push(format!("message: {message}"));
    }
    format!("{}\n", lines.join("\n"))
}

/// Forward a verification subcommand through a symlink-safe offline transport.
///
/// Commands that own the filesystem directly, including `attempt-ledger`,
/// `rival-confirmation`, `shared-confirmation`, `campaign-usage`,
/// `label-sensitivity`, `group-regressions`, `grader-controls`, `power-ceiling`,
/// and `learned-selection`, dispatch inside the verification crate and do not
/// use this transport.
fn run_verify(args: &VerifyArgs) -> CommandOutput {
    let mut full_args = Vec::with_capacity(args.args.len() + 1);
    full_args.push(args.command.clone());
    full_args.extend(args.args.iter().cloned());
    let outcome = verification_cli::run_with_transport(&full_args, &OfflineVerificationTransport);
    CommandOutput {
        code: ExitCode::from_i32(outcome.exit_code),
        stdout: outcome.stdout,
        stderr: outcome.stderr,
    }
}

/// Filesystem transport that refuses symlinked paths and bounds every read.
struct OfflineVerificationTransport;

impl CliTransport for OfflineVerificationTransport {
    fn read(&self, path: &str) -> hermes_evolve_verification::Result<String> {
        let bytes = self.read_bytes(path)?;
        String::from_utf8(bytes)
            .map_err(|error| VerificationError::Value(format!("{path}: invalid utf-8: {error}")))
    }

    fn read_bytes(&self, path: &str) -> hermes_evolve_verification::Result<Vec<u8>> {
        let target = Path::new(path);
        refuse_verification_symlink(target)?;
        read_bounded(target, MAX_DOCUMENT_BYTES)
    }

    fn write(
        &self,
        path: &str,
        text: &str,
        exclusive: bool,
    ) -> hermes_evolve_verification::Result<()> {
        let target = Path::new(path);
        refuse_verification_symlink(target)?;
        let limit = match usize::try_from(MAX_DOCUMENT_BYTES) {
            Ok(limit) => limit,
            Err(_) => usize::MAX,
        };
        if text.len() > limit {
            return Err(VerificationError::Value(format!(
                "{}: output exceeds {MAX_DOCUMENT_BYTES} bytes",
                target.display()
            )));
        }
        write_bytes(target, text.as_bytes(), exclusive)
    }
}

/// Refuse symbolic link components for verification inputs and outputs.
fn refuse_verification_symlink(path: &Path) -> hermes_evolve_verification::Result<()> {
    if fsutil::has_symlink_component(path) {
        let display = path.display();
        return Err(VerificationError::Value(format!(
            "refusing symlink: {display}"
        )));
    }
    Ok(())
}

/// Verify and summarize the embedded continuation manifest or delegate one command.
fn run_continuation(args: &ForwardArgs, json: bool) -> Result<CommandOutput, CliError> {
    if !args.args.is_empty() {
        let outcome = continuation_cli::run(&args.args);
        return Ok(CommandOutput {
            code: ExitCode::from_i32(outcome.code),
            stdout: outcome.stdout,
            stderr: outcome.stderr,
        });
    }
    let manifest = tasks::verify_manifest()?;
    let mut dev = 0_usize;
    let mut test = 0_usize;
    for entry in manifest.instances.values() {
        match entry.split.as_str() {
            "dev" => dev = dev.saturating_add(1),
            "test" => test = test.saturating_add(1),
            _ => {}
        }
    }
    let report = ContinuationReport {
        status: "ok",
        generator: manifest.generator,
        instances: manifest.instances.len(),
        dev,
        test,
        families: tasks::FAMILIES.to_vec(),
        seeds_per_family: tasks::SEEDS_PER_FAMILY,
        crate_version: hermes_evolve_continuation::CRATE_VERSION,
    };
    let stdout = if json {
        format!("{}\n", serde_json::to_string_pretty(&report)?)
    } else {
        let status = report.status;
        let generator = &report.generator;
        let instances = report.instances;
        let dev = report.dev;
        let test = report.test;
        let families = report.families.join(", ");
        let seeds = report.seeds_per_family;
        let crate_version = report.crate_version;
        format!(
            "status: {status}\ngenerator: {generator}\ninstances: {instances}\ndev: {dev}\ntest: {test}\nfamilies: {families}\nseeds_per_family: {seeds}\ncrate_version: {crate_version}\n"
        )
    };
    Ok(CommandOutput {
        code: ExitCode::Success,
        stdout,
        stderr: String::new(),
    })
}

/// Adapter from the scoped route client to the smoke request edge.
struct NousSmokeDispatch<'a> {
    client: &'a Nous,
}

impl SmokeDispatch for NousSmokeDispatch<'_> {
    fn request_sha256(&self, messages: &[ChatMessage]) -> Option<String> {
        Some(hermes_evolve_core::digest::sha256_str(
            &self.client.body(messages),
        ))
    }

    fn dispatch(&self, messages: &[ChatMessage]) -> std::result::Result<SmokeReply, String> {
        match self.client.call(messages) {
            Ok(output) => Ok(SmokeReply {
                text: output.text,
                incomplete: output.incomplete,
                receipt_sha256: output.receipt_sha256,
                prompt_tokens: output.prompt_tokens,
                output_tokens: output.output_tokens,
                seconds: output.seconds,
            }),
            Err(error) => Err(error.to_string()),
        }
    }
}

/// Run the standalone offline lesson-probe command.
///
/// The extractive responder is deterministic and makes no model calls. The
/// command prints one line per outcome, one `unguarded:` line for every
/// baseline passage without a discriminating probe, and a final `PASS`/`FAIL`
/// summary. It mirrors the reference exit status: `0` on pass and `2` when the
/// report does not pass. With no sidecar, nothing gates and no report is
/// written; an existing `--report` file is refused with exit `2` and left
/// unchanged.
fn run_lesson_probes(args: &LessonProbesArgs, json: bool) -> Result<CommandOutput, CliError> {
    if args.responder.as_str() != "extractive" {
        return Err(CliError::Usage(
            "--responder must be 'extractive' on the offline Rust CLI".to_owned(),
        ));
    }
    let baseline = load_skill(&args.baseline)
        .map_err(|error| CliError::message(format!("baseline: {error}")))?;
    let candidate = load_skill(&args.candidate)
        .map_err(|error| CliError::message(format!("candidate: {error}")))?;
    let sidecar = args
        .probes
        .as_deref()
        .map_or_else(|| sidecar_for(&baseline.path), Path::to_path_buf);
    let mut stdout = String::new();
    let report = match load_probes(&sidecar, Some(baseline.body.as_str())) {
        Ok(Some(probes)) => {
            if !json {
                let _ = writeln!(
                    stdout,
                    "preflight: ≤{} model calls (budget {}, {} samples/arm)",
                    probes.worst_case_calls(),
                    probes.max_model_calls,
                    probes.samples
                );
            }
            let mut responder = |skill: &str, scenario: &str| -> Result<String, ResponderError> {
                Ok(extractive_responder(skill, scenario))
            };
            match run_probes(&baseline.body, &candidate.body, &probes, &mut responder) {
                Ok(report) => report,
                Err(error) => {
                    return Ok(CommandOutput {
                        code: ExitCode::Error,
                        stdout: String::new(),
                        stderr: format!("error: {error}\n"),
                    });
                }
            }
        }
        Ok(None) => {
            let _ = writeln!(
                stdout,
                "no probe sidecar at {}; nothing gates. Unguarded lesson-like passages:",
                sidecar.display()
            );
            for line in unguarded_lessons(&baseline.body, &[]) {
                let _ = writeln!(stdout, "  · {line}");
            }
            if let Some(path) = args.report.as_deref() {
                match std::fs::symlink_metadata(path) {
                    Ok(_) => {
                        let _ = writeln!(
                            stdout,
                            "REFUSED no probes ran; {} is from an earlier run and was left unchanged",
                            path.display()
                        );
                        return Ok(CommandOutput {
                            code: ExitCode::Usage,
                            stdout,
                            stderr: String::new(),
                        });
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                    Err(err) => {
                        return Ok(CommandOutput {
                            code: ExitCode::Error,
                            stdout,
                            stderr: format!("error: {}: {err}\n", path.display()),
                        });
                    }
                }
            }
            return Ok(CommandOutput {
                code: ExitCode::Success,
                stdout,
                stderr: String::new(),
            });
        }
        Err(error) => ProbeReport::invalid(error.message),
    };
    if json {
        let _ = writeln!(stdout, "{}", report.to_json_pretty());
    } else {
        write_probe_report(&mut stdout, &report);
    }
    if let Some(path) = args.report.as_deref()
        && let Err(error) = fsutil::write_atomic(path, report.to_json_pretty().as_bytes())
    {
        return Ok(CommandOutput {
            code: ExitCode::Error,
            stdout,
            stderr: format!("error: {}: {error}\n", path.display()),
        });
    }
    let code = if report.passed() {
        ExitCode::Success
    } else {
        // The reference standalone CLI returns 2 for a failed report.
        ExitCode::Usage
    };
    Ok(CommandOutput {
        code,
        stdout,
        stderr: String::new(),
    })
}

/// Append the human-readable probe report to `stdout`.
///
/// Per-outcome lines come first, then one `unguarded:` line for each baseline
/// passage without a discriminating probe, then the `PASS`/`FAIL` summary.
fn write_probe_report(stdout: &mut String, report: &ProbeReport) {
    for outcome in &report.outcomes {
        let note = if outcome.diagnostic.is_empty() {
            String::new()
        } else {
            format!(" [{}]", outcome.diagnostic)
        };
        let _ = writeln!(
            stdout,
            "  {:<15} {}: {}{}",
            outcome.status, outcome.lesson_id, outcome.detail, note
        );
    }
    for line in &report.unguarded {
        let _ = writeln!(stdout, "  unguarded: {line}");
    }
    let verdict = if report.passed() { "PASS" } else { "FAIL" };
    let _ = writeln!(stdout, "{verdict} {}", report.summary());
}

/// Run or replay one metered lesson smoke.
fn run_lesson_smoke(
    args: &LessonSmokeArgs,
    context: &CliContext,
) -> Result<CommandOutput, CliError> {
    match &args.command {
        LessonSmokeCommand::Verify(verify) => match lesson_smoke::verify(&verify.out) {
            Ok(outcome) => {
                let stdout = serde_json::to_string(&outcome.value)?;
                Ok(CommandOutput {
                    code: ExitCode::from_i32(outcome.code),
                    stdout: format!("{stdout}\n"),
                    stderr: String::new(),
                })
            }
            Err(error) => Ok(CommandOutput {
                code: ExitCode::Usage,
                stdout: String::new(),
                stderr: format!("smoke rejected: {error}\n"),
            }),
        },
        LessonSmokeCommand::Run(run) => {
            let options = RunOptions {
                mode: run.mode.clone(),
                provider: run.provider.clone(),
                model: run.model.clone(),
                max_tokens: run.max_tokens,
                max_requests: run.max_requests,
                max_usd: run.max_usd,
                lesson_id: run.lesson_id.clone(),
                out: run.out.clone(),
            };
            let plan = match lesson_smoke::plan_smoke(&options) {
                Ok(plan) => plan,
                Err(lesson_smoke::SmokeError::Usage(message)) => {
                    return Ok(smoke_usage_failure(&message));
                }
                Err(lesson_smoke::SmokeError::Failure(message)) => {
                    return Ok(smoke_failure(&message));
                }
            };
            let Some(key) = resolve_lesson_smoke_key(context) else {
                return Ok(smoke_usage_failure("set NOUS_API_KEY for --provider nous"));
            };
            let Some(transport) = context.nous_transport.clone() else {
                return Ok(smoke_usage_failure(
                    "lesson smoke run requires an injected HTTPS transport",
                ));
            };
            let authorization = match SmokeAuthorization::new(
                plan.expected_request_sha256.clone(),
                plan.max_usd,
                plan.worst_case_usd,
            ) {
                Ok(authorization) => authorization,
                Err(error) => return Ok(smoke_usage_failure(&error.to_string())),
            };
            let (_, _, receipts) = lesson_smoke::paths(&options.out);
            let client = match Nous::with_lesson_smoke_transport(
                &plan.model,
                plan.max_tokens,
                receipts,
                &key,
                transport,
                authorization,
            ) {
                Ok(client) => client.with_bind_output(true),
                Err(error) => return Ok(smoke_usage_failure(&error.to_string())),
            };
            let dispatch = NousSmokeDispatch { client: &client };
            match lesson_smoke::run(&options, &dispatch) {
                Ok(outcome) => Ok(CommandOutput {
                    code: ExitCode::from_i32(outcome.code),
                    stdout: outcome.stdout,
                    stderr: outcome.stderr,
                }),
                Err(lesson_smoke::SmokeError::Usage(message)) => Ok(smoke_usage_failure(&message)),
                Err(lesson_smoke::SmokeError::Failure(message)) => Ok(smoke_failure(&message)),
            }
        }
    }
}

/// Build a usage failure for the lesson-smoke command.
fn smoke_usage_failure(message: &str) -> CommandOutput {
    CommandOutput {
        code: ExitCode::Usage,
        stdout: String::new(),
        stderr: format!(
            "usage: evolve lesson-smoke run --mode smoke --provider nous --model IDENTIFIER \
             --max-tokens N --max-requests 1 --max-usd USD --lesson-id ID --out PATH\n\
             error: {message}\n"
        ),
    }
}

/// Build a post-dispatch failure for the lesson-smoke command.
fn smoke_failure(message: &str) -> CommandOutput {
    CommandOutput {
        code: ExitCode::NoImprovement,
        stdout: String::new(),
        stderr: format!("error: {message}\n"),
    }
}

/// Resolve the smoke credential from the injected environment or the process.
fn resolve_lesson_smoke_key(context: &CliContext) -> Option<String> {
    let value = match &context.environ {
        Some(environ) => environ.get("NOUS_API_KEY").cloned(),
        None => std::env::var("NOUS_API_KEY").ok(),
    };
    value
        .map(|key| key.trim().to_owned())
        .filter(|key| !key.is_empty())
}

/// Hard byte cap for a confirmation-plan, evidence, or prior-run document.
const MAX_PAIR_GATE_BYTES: usize = 16 * 1024 * 1024;
/// Hard line cap for a confirmation-plan, evidence, or prior-run document.
const MAX_PAIR_GATE_LINES: usize = 1_000_000;
/// Hard row cap for one declared prior run.
const MAX_PRIOR_ROWS: usize = 1_000_000;
/// Hard cap on the number of declared prior-run paths.
const MAX_PRIOR_RUNS: usize = 256;

/// One declared prior run, either complete or split across two paths.
#[derive(Debug)]
enum PriorDocument {
    /// A plan and its recorded rows in one document.
    Combined { plan: Value, rows: Vec<Value> },
    /// A plan document waiting for an adjacent evidence document.
    Plan(Value),
    /// An evidence document that is missing its plan.
    Rows(Vec<Value>),
}

/// Freeze or score one paired confirmation plan.
fn run_pair_gate(args: &PairGateArgs) -> Result<CommandOutput, CliError> {
    let document = read_pair_gate_value(&args.plan, "plan")?;
    let history = read_prior_runs(&args.prior)?;
    let Some(evidence_path) = args.evidence.as_deref() else {
        if document.get("prior").is_some() {
            return Err(pair_gate_usage(
                "declare earlier runs with --prior, not in the request",
            ));
        }
        let gate = pair_gate::plan_with_history(&document, &history)
            .map_err(|error| pair_gate_usage(&error.to_string()))?;
        let text = serde_json::to_string_pretty(&gate)?;
        return Ok(CommandOutput {
            code: ExitCode::Success,
            stdout: format!("{text}\n"),
            stderr: String::new(),
        });
    };
    let evidence = read_pair_gate_value(evidence_path, "evidence")?;
    let rows = evidence
        .as_array()
        .cloned()
        .ok_or_else(|| pair_gate_usage("evidence must be a JSON array"))?;
    let commitment = args.commitment.as_deref().unwrap_or_default();
    if commitment.is_empty()
        || document.get("commitment").and_then(Value::as_str) != Some(commitment)
    {
        return Err(pair_gate_usage("wrong or missing external commitment"));
    }
    match pair_gate::decide_with_history(&document, &rows, &history) {
        Ok(decision) => {
            let code = if decision.status == pair_gate::Status::Pass {
                ExitCode::Success
            } else {
                ExitCode::NoImprovement
            };
            let text = serde_json::to_string_pretty(&decision)?;
            Ok(CommandOutput {
                code,
                stdout: format!("{text}\n"),
                stderr: String::new(),
            })
        }
        Err(error) => Ok(CommandOutput {
            code: ExitCode::Error,
            stdout: String::new(),
            stderr: format!("error: {}\n", sanitize_report_text(&error.to_string())),
        }),
    }
}

/// Build one usage failure for the pair-gate command.
fn pair_gate_usage(message: &str) -> CliError {
    CliError::Usage(format!("error: {}", sanitize_report_text(message)))
}

/// Render a path, identifier, or error fragment without terminal controls.
fn sanitize_report_text(text: &str) -> String {
    let mut out = String::new();
    for (index, character) in text.chars().enumerate() {
        if index >= 512 {
            out.push_str("...");
            break;
        }
        if character.is_control()
            || matches!(character, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
        {
            let _ = write!(out, "\\u{{{:x}}}", u32::from(character));
        } else {
            out.push(character);
        }
    }
    out
}

/// Render a path for diagnostics with control characters escaped.
fn display_pair_gate_path(path: &Path) -> String {
    sanitize_report_text(&path.to_string_lossy())
}

/// Read one bounded, symlink-safe plan or evidence document.
fn read_pair_gate_value(path: &Path, kind: &str) -> Result<Value, CliError> {
    let text = read_pair_gate_text(path, kind)?;
    serde_json::from_str(&text).map_err(|error| {
        pair_gate_usage(&format!(
            "invalid {kind} JSON in {}: {error}",
            display_pair_gate_path(path)
        ))
    })
}

/// Read one bounded UTF-8 document after refusing symlinked components.
fn read_pair_gate_text(path: &Path, kind: &str) -> Result<String, CliError> {
    let display = display_pair_gate_path(path);
    if fsutil::has_symlink_component(path) {
        return Err(pair_gate_usage(&format!(
            "refusing symlink {kind} path: {display}"
        )));
    }
    let text = fsutil::read_bounded_utf8(path, MAX_PAIR_GATE_BYTES)
        .map_err(|error| pair_gate_usage(&format!("{kind} {display}: {error}")))?;
    if text.trim().is_empty() {
        return Err(pair_gate_usage(&format!(
            "{kind} {display}: empty document"
        )));
    }
    if text.split('\n').count() > MAX_PAIR_GATE_LINES {
        return Err(pair_gate_usage(&format!(
            "{kind} {display}: exceeds {MAX_PAIR_GATE_LINES} lines"
        )));
    }
    Ok(text)
}

/// Load every declared prior run, pairing adjacent plan and evidence paths.
fn read_prior_runs(paths: &[PathBuf]) -> Result<Vec<PriorRun>, CliError> {
    if paths.len() > MAX_PRIOR_RUNS {
        return Err(pair_gate_usage(&format!(
            "at most {MAX_PRIOR_RUNS} prior paths are supported"
        )));
    }
    let mut documents = Vec::with_capacity(paths.len());
    for path in paths {
        documents.push(parse_prior_document(path)?);
    }
    let mut history = Vec::new();
    let mut documents = documents.into_iter();
    while let Some(document) = documents.next() {
        match document {
            PriorDocument::Combined { plan, rows } => history.push((plan, rows)),
            PriorDocument::Plan(plan) => {
                let Some(PriorDocument::Rows(rows)) = documents.next() else {
                    return Err(pair_gate_usage(
                        "prior plan is missing its evidence document",
                    ));
                };
                history.push((plan, rows));
            }
            PriorDocument::Rows(_) => {
                return Err(pair_gate_usage(
                    "prior evidence is missing its plan document",
                ));
            }
        }
    }
    Ok(history)
}

/// Parse one prior-run file as JSON, a JSON pair, or JSONL plan-plus-rows.
fn parse_prior_document(path: &Path) -> Result<PriorDocument, CliError> {
    let text = read_pair_gate_text(path, "prior")?;
    let json_error = match serde_json::from_str::<Value>(&text) {
        Ok(value) => return classify_prior_value(value, path),
        Err(error) => error,
    };
    let lines: Vec<&str> = text.split('\n').collect();
    let mut values = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        let line = line.strip_suffix('\r').unwrap_or(line);
        if line.trim().is_empty() {
            if index + 1 == lines.len() {
                continue;
            }
            return Err(pair_gate_usage(&format!(
                "prior {}: blank line {}",
                display_pair_gate_path(path),
                index + 1
            )));
        }
        match serde_json::from_str::<Value>(line) {
            Ok(value) => values.push(value),
            Err(_) => {
                return Err(pair_gate_usage(&format!(
                    "invalid prior JSON in {}: {json_error}",
                    display_pair_gate_path(path)
                )));
            }
        }
    }
    classify_prior_lines(values, path)
}

/// Classify one parsed prior-run document.
fn classify_prior_value(value: Value, path: &Path) -> Result<PriorDocument, CliError> {
    let display = display_pair_gate_path(path);
    match value {
        Value::Object(mut map) => {
            if let Some(plan) = map.remove("plan") {
                if map.len() != 1 {
                    return Err(pair_gate_usage(&format!(
                        "prior {display}: a plan document needs exactly one rows or evidence key"
                    )));
                }
                let Some(rows_value) = map.remove("rows").or_else(|| map.remove("evidence")) else {
                    return Err(pair_gate_usage(&format!(
                        "prior {display}: a plan document needs rows or evidence"
                    )));
                };
                if !plan_like(&plan) {
                    return Err(pair_gate_usage(&format!(
                        "prior {display}: missing or malformed plan"
                    )));
                }
                return Ok(PriorDocument::Combined {
                    plan,
                    rows: prior_rows(rows_value, &display)?,
                });
            }
            let value = Value::Object(map);
            if plan_like(&value) {
                return Ok(PriorDocument::Plan(value));
            }
            if value.get("rows").is_some() || value.get("evidence").is_some() {
                let Value::Object(mut map) = value else {
                    return Err(pair_gate_usage(&format!(
                        "prior {display}: malformed evidence document"
                    )));
                };
                if map.len() != 1 {
                    return Err(pair_gate_usage(&format!(
                        "prior {display}: malformed evidence document"
                    )));
                }
                let rows_value = map
                    .remove("rows")
                    .or_else(|| map.remove("evidence"))
                    .unwrap_or(Value::Null);
                return Ok(PriorDocument::Rows(prior_rows(rows_value, &display)?));
            }
            Ok(PriorDocument::Rows(vec![value]))
        }
        Value::Array(mut items) => {
            if items.len() == 2 && plan_like(&items[0]) && items[1].is_array() {
                let rows = items.remove(1);
                let plan = items.remove(0);
                return Ok(PriorDocument::Combined {
                    plan,
                    rows: prior_rows(rows, &display)?,
                });
            }
            if items.iter().all(Value::is_object) {
                return Ok(PriorDocument::Rows(items));
            }
            Err(pair_gate_usage(&format!(
                "prior {display}: expected a plan/evidence pair or evidence rows"
            )))
        }
        _ => Err(pair_gate_usage(&format!(
            "prior {display}: expected a JSON object or array"
        ))),
    }
}

/// Classify JSONL values as a plan followed by rows, or as evidence rows.
fn classify_prior_lines(mut values: Vec<Value>, path: &Path) -> Result<PriorDocument, CliError> {
    let display = display_pair_gate_path(path);
    if values.is_empty() {
        return Err(pair_gate_usage(&format!("prior {display}: empty document")));
    }
    if values.len() == 1 {
        let value = values.remove(0);
        return classify_prior_value(value, path);
    }
    let first = values.remove(0);
    if plan_like(&first) {
        if !values.iter().all(Value::is_object) {
            return Err(pair_gate_usage(&format!(
                "prior {display}: evidence rows must be objects"
            )));
        }
        if values.len() > MAX_PRIOR_ROWS {
            return Err(pair_gate_usage(&format!(
                "prior {display}: exceeds {MAX_PRIOR_ROWS} rows"
            )));
        }
        return Ok(PriorDocument::Combined {
            plan: first,
            rows: values,
        });
    }
    if !values.iter().all(Value::is_object) || !first.is_object() {
        return Err(pair_gate_usage(&format!(
            "prior {display}: expected JSON objects"
        )));
    }
    values.insert(0, first);
    Ok(PriorDocument::Rows(values))
}

/// Whether a value carries the required shape of a plan document.
fn plan_like(value: &Value) -> bool {
    value.as_object().is_some_and(|map| {
        map.get("cases").is_some_and(Value::is_array)
            && map.get("commitment").is_some_and(Value::is_string)
            && map.contains_key("looks")
            && map.contains_key("baseline")
    })
}

/// Validate and return a bounded nonempty evidence-row list.
fn prior_rows(value: Value, display: &str) -> Result<Vec<Value>, CliError> {
    let Value::Array(rows) = value else {
        return Err(pair_gate_usage(&format!(
            "prior {display}: rows must be a JSON array"
        )));
    };
    if rows.is_empty() {
        return Err(pair_gate_usage(&format!(
            "prior {display}: evidence rows are empty"
        )));
    }
    if rows.len() > MAX_PRIOR_ROWS {
        return Err(pair_gate_usage(&format!(
            "prior {display}: exceeds {MAX_PRIOR_ROWS} rows"
        )));
    }
    if !rows.iter().all(Value::is_object) {
        return Err(pair_gate_usage(&format!(
            "prior {display}: evidence rows must be objects"
        )));
    }
    Ok(rows)
}

/// Metadata summary for the embedded continuation manifest.
#[derive(Debug, Serialize)]
struct ContinuationReport {
    status: &'static str,
    generator: String,
    instances: usize,
    dev: usize,
    test: usize,
    families: Vec<&'static str>,
    seeds_per_family: i64,
    crate_version: &'static str,
}

/// Forward arguments to offline target evaluation or the guarded live HTTP backend.
fn run_targets(args: &ForwardArgs) -> Result<CommandOutput, CliError> {
    let parsed = if contains_help(&args.args) {
        None
    } else {
        let parser = targets_cli::build_parser();
        match parser.parse_args(&args.args) {
            Ok(parsed) => {
                validate_target_paths(&parsed)?;
                Some(parsed)
            }
            Err(message) => {
                return Err(CliError::Usage(format!("{}\n{message}", parser.usage())));
            }
        }
    };
    let mut buffer = Vec::new();
    let code = match parsed {
        Some(parsed) if parsed.mode == targets_cli::Mode::Live => {
            match crate::live::HttpTargetsBackend::new(&parsed) {
                Ok(backend) => {
                    targets_cli::run_with_live_backend(&args.args, &backend, &mut buffer)
                }
                Err(error) => {
                    let value = json!({"decision": "incomplete", "error": error.to_string()});
                    return Ok(CommandOutput {
                        code: ExitCode::Usage,
                        stdout: format!("{}\n", serde_json::to_string(&value)?),
                        stderr: String::new(),
                    });
                }
            }
        }
        _ => targets_cli::run_with_writer(&args.args, &mut buffer),
    };
    let stdout = String::from_utf8(buffer).map_err(|error| {
        CliError::message(format!("targets output is not valid UTF-8: {error}"))
    })?;
    Ok(CommandOutput {
        code: ExitCode::from_i32(code),
        stdout,
        stderr: String::new(),
    })
}

/// Refuse symlinked target inputs and outputs before delegation.
fn validate_target_paths(args: &targets_cli::CliArgs) -> Result<(), CliError> {
    refuse_symlink(&args.suite)?;
    if let Some(out) = &args.out {
        refuse_symlink(out)?;
    }
    if let Some(source) = &args.from_source {
        // A value without `:` is malformed: treat the whole string as a path
        // for the symlink refusal instead of skipping the check.
        let path = match source.rsplit_once(':') {
            Some((path, _)) => path,
            None => source.as_str(),
        };
        refuse_symlink(Path::new(path))?;
    }
    Ok(())
}

/// Report whether help was requested before any `--` separator.
fn contains_help(args: &[String]) -> bool {
    args.iter()
        .take_while(|argument| argument.as_str() != "--")
        .any(|argument| argument.as_str() == "-h" || argument.as_str() == "--help")
}

/// Render a serializable value as pretty JSON with one trailing newline.
fn json_output<T>(value: &T) -> Result<String, CliError>
where
    T: Serialize + ?Sized,
{
    Ok(format!("{}\n", serde_json::to_string_pretty(value)?))
}

/// Build a successful command output.
fn success_output(stdout: String) -> CommandOutput {
    CommandOutput {
        code: ExitCode::Success,
        stdout,
        stderr: String::new(),
    }
}

/// Execute a routing operation against the routing library.
fn run_routing(args: &RoutingArgs, json: bool) -> Result<CommandOutput, CliError> {
    match &args.command {
        RoutingCommand::Catalog(catalog_args) => run_routing_catalog(catalog_args, json),
        RoutingCommand::Evaluate(evaluate_args) => run_routing_evaluate(evaluate_args, json),
        RoutingCommand::Order(order_args) => run_routing_order(order_args, json),
        RoutingCommand::Shortlist(shortlist_args) => run_routing_shortlist(shortlist_args, json),
        RoutingCommand::Benchmark(benchmark_args) => run_routing_benchmark(benchmark_args, json),
    }
}

/// Summarize a routing catalog without emitting skill bodies.
fn run_routing_catalog(args: &RoutingCatalogArgs, json: bool) -> Result<CommandOutput, CliError> {
    let catalog = load_catalog(&args.skills)?;
    let names: Vec<&str> = catalog
        .entries
        .iter()
        .map(|entry| entry.name.as_str())
        .collect();
    let value = json!({
        "skills": catalog.entries.len(),
        "digest": catalog.digest(),
        "catalog_tokens": catalog.token_cost(),
        "names": &names,
    });
    let stdout = if json {
        json_output(&value)?
    } else {
        format!(
            "skills: {}\ndigest: {}\ncatalog_tokens: {}\nnames: {}\n",
            catalog.entries.len(),
            catalog.digest(),
            catalog.token_cost(),
            names.join(", ")
        )
    };
    Ok(success_output(stdout))
}

/// Evaluate the default lexical selector, or score recorded external
/// predictions on one split, and render routing metrics.
fn run_routing_evaluate(args: &RoutingDatasetArgs, json: bool) -> Result<CommandOutput, CliError> {
    let dataset = load_routing_dataset(&args.dataset)?;
    let catalog = load_catalog(&args.skills)?;
    let (metrics, replay) = if let Some(predictions) = &args.predictions {
        validate_file(predictions, "predictions")?;
        let split = dataset.split(&args.split);
        if split.examples.is_empty() {
            return Err(CliError::Usage(format!("split '{}' is empty", args.split)));
        }
        let refusal =
            |error: hermes_evolve_routing::RoutingError| CliError::Usage(format!("error: {error}"));
        let selector =
            PredictionsSelector::load(predictions, &dataset.examples).map_err(refusal)?;
        let report = selector
            .provenance(&split.examples, &catalog)
            .map_err(refusal)?;
        let metrics = evaluate_routing(&split, &catalog, &selector)?;
        (metrics, Some(report))
    } else {
        let selector = LexicalSelector::default();
        let metrics = evaluate_routing(&dataset, &catalog, &selector)?;
        (metrics, None)
    };
    let replay_line = |report: &serde_json::Value| {
        let arm = report["arm"].as_str().unwrap_or("null");
        let model = report["model"].as_str().unwrap_or("null");
        format!(
            "replay: dataset_bound={} catalog_bound={} arm={} model={}\n",
            report["dataset_bound"], report["catalog_bound"], arm, model
        )
    };
    let stdout = if json {
        let mut value = serde_json::to_value(&metrics)?;
        if let Some(report) = &replay
            && let Some(object) = value.as_object_mut()
        {
            object.insert("replay".to_owned(), report.clone());
        }
        json_output(&value)?
    } else {
        let mut text = format!(
            "n: {}\naccuracy: {}\naccuracy_ci95: [{}, {}]\npositive_accuracy: {}\nabstention_recall: {}\nfalse_load_rate: {}\nunknown_rate: {}\ncatalog_tokens: {}\n",
            metrics.n,
            metrics.accuracy,
            metrics.accuracy_ci95.0,
            metrics.accuracy_ci95.1,
            metrics.positive_accuracy,
            metrics.abstention_recall,
            metrics.false_load_rate,
            metrics.unknown_rate,
            metrics.catalog_tokens
        );
        if let Some(report) = &replay {
            text.push_str(&replay_line(report));
        }
        text
    };
    Ok(success_output(stdout))
}

/// Replay an order trace or summarize the deterministic collection plan.
fn run_routing_order(args: &RoutingOrderArgs, json: bool) -> Result<CommandOutput, CliError> {
    let dataset = load_routing_dataset(&args.dataset)?;
    let catalog = load_catalog(&args.skills)?;
    if let Some(trace) = &args.trace {
        validate_file(trace, "order trace")?;
        let rows = order::read_rows_from_path(trace)?;
        let report = order::replay_with_prompt(&dataset, &catalog, &rows, args.require_prompt)?;
        let stdout = if json {
            json_output(&report)?
        } else {
            format!(
                "model: {}\nprompt_verified: {}\nrequests: {}\nunknown_outputs: {}\nstable_order_flips: {}\nrepeat_disagreements: {}\nreverse_wins_stable: {}\nreverse_losses_stable: {}\n",
                report.model.as_deref().unwrap_or("unrecorded"),
                report.prompt_verified,
                report.requests,
                report.unknown_outputs,
                report.stable_order_flips,
                report.repeat_disagreements,
                report.reverse_wins_stable,
                report.reverse_losses_stable
            )
        };
        return Ok(success_output(stdout));
    }
    let planned = order::plan(&dataset, &catalog)?;
    let value = json!({
        "requests": dataset.examples.len(),
        "rows": planned.len(),
        "repeats": 2,
        "arms": ["original", "reverse"],
    });
    let stdout = if json {
        json_output(&value)?
    } else {
        format!(
            "requests: {}\nrows: {}\nrepeats: 2\narms: original, reverse\n",
            dataset.examples.len(),
            planned.len()
        )
    };
    Ok(success_output(stdout))
}

/// Audit shortlist reachability and body-fill behavior.
fn run_routing_shortlist(
    args: &RoutingShortlistArgs,
    json: bool,
) -> Result<CommandOutput, CliError> {
    if args.k == 0 {
        return Err(CliError::Usage("--k must be greater than zero".to_owned()));
    }
    let dataset = load_routing_dataset(&args.dataset)?;
    let catalog = load_catalog(&args.skills)?;
    let audit = shortlist::fill_audit(&dataset, &catalog, args.k)?;
    let stdout = if json {
        json_output(&audit)?
    } else {
        format!(
            "k: {}\nn: {}\nlabelled: {}\nchanged: {}\nrescued: {}\nlost: {}\nbaseline_visible: {}\nfilled_visible: {}\ncatalog: {}\ndataset: {}\n",
            audit.k,
            audit.n,
            audit.labelled,
            audit.changed,
            audit.rescued,
            audit.lost,
            audit.baseline_visible,
            audit.filled_visible,
            audit.catalog,
            audit.dataset
        )
    };
    Ok(success_output(stdout))
}

/// Run the offline benchmark and map an integrity refusal to exit code one.
fn run_routing_benchmark(
    args: &RoutingBenchmarkArgs,
    json: bool,
) -> Result<CommandOutput, CliError> {
    let dataset = load_routing_dataset(&args.dataset)?;
    let catalog = load_catalog(&args.skills)?;
    let value = benchmark::run_benchmark(&catalog, &dataset, args.broaden.as_deref())?;
    let failed = value.get("error").is_some();
    let stdout = if json {
        json_output(&value)?
    } else {
        render_benchmark_plain(&value)
    };
    Ok(CommandOutput {
        code: if failed {
            ExitCode::Error
        } else {
            ExitCode::Success
        },
        stdout,
        stderr: if failed {
            "error: benchmark integrity check failed\n".to_owned()
        } else {
            String::new()
        },
    })
}

/// Render a compact benchmark summary from the library report.
fn render_benchmark_plain(value: &Value) -> String {
    let mut lines = Vec::new();
    if let Some(error) = value.get("error").and_then(Value::as_str) {
        lines.push(format!("error: {error}"));
    }
    lines.push(format!(
        "catalog_skills: {}",
        value
            .pointer("/catalog/skills")
            .and_then(Value::as_u64)
            .unwrap_or(0)
    ));
    lines.push(format!(
        "catalog_digest: {}",
        value
            .pointer("/catalog/digest")
            .and_then(Value::as_str)
            .unwrap_or("")
    ));
    lines.push(format!(
        "test_digest: {}",
        value
            .get("test_digest")
            .and_then(Value::as_str)
            .unwrap_or("")
    ));
    lines.push(format!(
        "ablations: {}",
        value
            .get("ablations")
            .and_then(Value::as_object)
            .map_or(0, serde_json::Map::len)
    ));
    format!("{}\n", lines.join("\n"))
}

/// Load and validate a routing catalog directory.
fn load_catalog(path: &Path) -> Result<SkillCatalog, CliError> {
    validate_directory(path, "skill directory")?;
    Ok(SkillCatalog::from_skills_dir(path)?)
}

/// Load a bounded routing dataset from a regular JSONL file.
fn load_routing_dataset(path: &Path) -> Result<RoutingDataset, CliError> {
    validate_file(path, "routing dataset")?;
    Ok(RoutingDataset::load(path)?)
}

/// Execute a monitoring operation against the report library.
fn run_monitor(args: &MonitorArgs, json: bool) -> Result<CommandOutput, CliError> {
    match &args.command {
        MonitorCommand::Inventory(inventory_args) => run_monitor_inventory(inventory_args, json),
        MonitorCommand::Duplicates(duplicate_args) => run_monitor_duplicates(duplicate_args, json),
        MonitorCommand::Inspect(inspect_args) => run_monitor_inspect(inspect_args, json),
        MonitorCommand::Snapshot(snapshot_args) => run_monitor_snapshot(snapshot_args, json),
        MonitorCommand::DiffSnapshots(diff_args) => run_monitor_diff(diff_args, json),
        MonitorCommand::Portable(portable_args) => run_monitor_portable(portable_args, json),
    }
}

/// Inventory skills below one or more roots.
fn run_monitor_inventory(
    args: &MonitorInventoryArgs,
    json: bool,
) -> Result<CommandOutput, CliError> {
    let inventory = build_inventory(&args.roots, args.datasets.as_deref(), args.visible_only)?;
    let stdout = if json {
        json_output(&inventory)?
    } else {
        render_inventory_plain(&inventory)
    };
    Ok(success_output(stdout))
}

/// Report duplicate skills across one or more roots.
fn run_monitor_duplicates(
    args: &MonitorDuplicatesArgs,
    json: bool,
) -> Result<CommandOutput, CliError> {
    let inventory = build_inventory(&args.roots, args.datasets.as_deref(), args.visible_only)?;
    let report = match args.threshold {
        Some(threshold) => {
            if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
                return Err(CliError::Usage(
                    "--threshold must be a finite number from 0 to 1".to_owned(),
                ));
            }
            duplicate_report_with(&inventory.skills, threshold, 25)?
        }
        None => duplicate_report(&inventory.skills)?,
    };
    let stdout = if json {
        json_output(&report)?
    } else {
        render_duplicates_plain(&report)
    };
    Ok(success_output(stdout))
}

/// Inspect one run directory.
fn run_monitor_inspect(args: &MonitorInspectArgs, json: bool) -> Result<CommandOutput, CliError> {
    validate_directory(&args.run_dir, "run directory")?;
    let info = inspect_run(&args.run_dir, args.live);
    let stdout = if json {
        json_output(&info)?
    } else {
        render_run_info_plain(&info)
    };
    Ok(success_output(stdout))
}

/// Write a snapshot of one skill inventory.
fn run_monitor_snapshot(args: &MonitorSnapshotArgs, json: bool) -> Result<CommandOutput, CliError> {
    let inventory = build_inventory(&args.roots, args.datasets.as_deref(), args.visible_only)?;
    let snapshot = snapshot_view(&inventory);
    if args.out.as_os_str().is_empty() {
        return Err(CliError::Usage("snapshot output path is empty".to_owned()));
    }
    refuse_symlink(&args.out)?;
    write_snapshot(&args.out, &snapshot, &args.roots)?;
    let value = json!({
        "out": args.out.to_string_lossy(),
        "schema": &snapshot.schema,
        "roots": &snapshot.roots,
        "skills": snapshot.skills.len(),
        "skipped": inventory.skipped.len(),
    });
    let stdout = if json {
        json_output(&value)?
    } else {
        format!(
            "out: {}\nschema: {}\nskills: {}\nskipped: {}\n",
            args.out.display(),
            snapshot.schema,
            snapshot.skills.len(),
            inventory.skipped.len()
        )
    };
    Ok(success_output(stdout))
}

/// Compare current and previous snapshots.
fn run_monitor_diff(args: &MonitorDiffArgs, json: bool) -> Result<CommandOutput, CliError> {
    validate_file(&args.current, "current snapshot")?;
    validate_file(&args.previous, "previous snapshot")?;
    let current = read_snapshot(&args.current)?;
    let previous = read_snapshot(&args.previous)?;
    let diff = compare_snapshot(&current, &previous)?;
    let stdout = if json {
        json_output(&diff)?
    } else {
        render_snapshot_diff_plain(&diff)
    };
    Ok(success_output(stdout))
}

/// Render a portable summary of the current library.
fn run_monitor_portable(args: &MonitorPortableArgs, json: bool) -> Result<CommandOutput, CliError> {
    let format = ReportFormat::parse(&args.format)
        .map_err(|error| CliError::Usage(format!("invalid --format: {error}")))?;
    let inventory = build_inventory(&args.roots, args.datasets.as_deref(), args.visible_only)?;
    let duplicates = duplicate_report(&inventory.skills)?;
    let report = build_portable_report(&inventory, &duplicates, &args.title);
    if args.out.as_os_str().is_empty() {
        return Err(CliError::Usage("report output path is empty".to_owned()));
    }
    refuse_symlink(&args.out)?;
    write_portable_report(&args.out, &report, format)?;
    let value = json!({
        "out": args.out.to_string_lossy(),
        "format": format.as_str(),
        "title": args.title,
        "skills": inventory.skills.len(),
        "skipped": inventory.skipped.len(),
        "exact_body_groups": duplicates.exact_body.len(),
        "same_name_groups": duplicates.same_name.len(),
        "near_body_pairs": duplicates.near_body.len(),
    });
    let stdout = if json {
        json_output(&value)?
    } else {
        format!(
            "out: {}\nformat: {}\ntitle: {}\nskills: {}\nexact_body_groups: {}\nsame_name_groups: {}\nnear_body_pairs: {}\n",
            args.out.display(),
            format.as_str(),
            args.title,
            inventory.skills.len(),
            duplicates.exact_body.len(),
            duplicates.same_name.len(),
            duplicates.near_body.len()
        )
    };
    Ok(success_output(stdout))
}

/// Build a bounded inventory after refusing invalid roots and symlinks.
fn build_inventory(
    roots: &[PathBuf],
    datasets: Option<&Path>,
    visible_only: bool,
) -> Result<Inventory, CliError> {
    if roots.is_empty() {
        return Err(CliError::Usage(
            "at least one --root is required".to_owned(),
        ));
    }
    for root in roots {
        validate_directory(root, "skill root")?;
    }
    if let Some(datasets) = datasets {
        validate_directory(datasets, "dataset root")?;
    }
    let options = InventoryOptions {
        visible_only,
        ..InventoryOptions::default()
    };
    Ok(inventory_with(roots, datasets, &options))
}

/// Render an inventory summary without skill bodies.
fn render_inventory_plain(inventory: &Inventory) -> String {
    let mut lines = vec![
        format!("roots: {}", inventory.roots.join(", ")),
        format!("skills: {}", inventory.skills.len()),
        format!("skipped: {}", inventory.skipped.len()),
    ];
    for skill in &inventory.skills {
        lines.push(format!(
            "skill: {} path={} issues={}",
            skill.name,
            skill.rel_path,
            skill.issues.len()
        ));
    }
    for skipped in &inventory.skipped {
        lines.push(format!(
            "skipped_path: {} ({})",
            skipped.path, skipped.reason
        ));
    }
    format!("{}\n", lines.join("\n"))
}

/// Render duplicate counts and findings.
fn render_duplicates_plain(report: &DuplicateReport) -> String {
    let mut lines = vec![
        format!("exact_body_groups: {}", report.exact_body.len()),
        format!("same_name_groups: {}", report.same_name.len()),
        format!("near_body_pairs: {}", report.near_body.len()),
        format!("candidate_pairs: {}", report.candidate_pairs),
    ];
    for group in &report.exact_body {
        lines.push(format!("exact_body: {}", group.join(", ")));
    }
    for group in &report.same_name {
        lines.push(format!(
            "same_name: {} -> {}",
            group.name,
            group.paths.join(", ")
        ));
    }
    for pair in &report.near_body {
        lines.push(format!(
            "near_body: {} ~ {} ({:.3})",
            pair.a, pair.b, pair.jaccard
        ));
    }
    format!("{}\n", lines.join("\n"))
}

/// Render one inspected run without changing the existing `report` output.
fn render_run_info_plain(info: &RunInfo) -> String {
    let mut lines = vec![
        format!("run_dir: {}", info.run_dir),
        format!("status: {}", info.status_text().unwrap_or("unknown")),
        format!("skill_slug: {}", info.skill_slug),
        format!("timestamp: {}", info.timestamp),
        format!(
            "artifacts: baseline_skill.md={} evolved_skill.md={} skill.diff={}",
            yes_no(info.artifacts.baseline_skill_md),
            yes_no(info.artifacts.evolved_skill_md),
            yes_no(info.artifacts.skill_diff)
        ),
    ];
    if let Some(candidate) = info.artifacts.evolved_candidate_md {
        lines.push(format!("evolved_candidate.md: {}", yes_no(candidate)));
    }
    if info.findings.is_empty() {
        lines.push("findings: none".to_owned());
    } else {
        for finding in &info.findings {
            lines.push(format!("finding: {finding}"));
        }
    }
    if let Some(live) = &info.live {
        lines.push(format!("live: {live}"));
    }
    format!("{}\n", lines.join("\n"))
}

/// Render a snapshot diff summary.
fn render_snapshot_diff_plain(diff: &SnapshotDiff) -> String {
    let mut lines = vec![
        format!("added: {}", diff.added.len()),
        format!("removed: {}", diff.removed.len()),
        format!("changed: {}", diff.changed.len()),
        format!("moved: {}", diff.moved.len()),
        format!(
            "dataset_readiness_lost: {}",
            diff.dataset_readiness_lost.len()
        ),
    ];
    for item in &diff.added {
        lines.push(format!("added_path: {item}"));
    }
    for item in &diff.removed {
        lines.push(format!("removed_path: {item}"));
    }
    for item in &diff.changed {
        lines.push(format!("changed_path: {item}"));
    }
    for item in &diff.moved {
        lines.push(format!("moved_path: {} -> {}", item.from, item.to));
    }
    for item in &diff.dataset_readiness_lost {
        lines.push(format!("readiness_lost: {item}"));
    }
    format!("{}\n", lines.join("\n"))
}

/// Build a portable summary from one inventory and duplicate report.
fn build_portable_report(
    inventory: &Inventory,
    duplicates: &DuplicateReport,
    title: &str,
) -> SummaryReport {
    let mut report = SummaryReport::empty();
    title.clone_into(&mut report.title);
    report.subtitle = Some("Read-only skill library summary".to_owned());
    report.metadata = vec![
        ReportField {
            label: "Roots".to_owned(),
            value: inventory.roots.join(", "),
        },
        ReportField {
            label: "Skills".to_owned(),
            value: inventory.skills.len().to_string(),
        },
        ReportField {
            label: "Skipped paths".to_owned(),
            value: inventory.skipped.len().to_string(),
        },
    ];
    let rows: Vec<Vec<ReportValue>> = inventory
        .skills
        .iter()
        .map(|skill| {
            vec![
                ReportValue::Text(skill.name.clone()),
                ReportValue::Text(skill.description.clone()),
                ReportValue::Integer(i64::try_from(skill.size).unwrap_or(i64::MAX)),
                ReportValue::Text(skill.issues.join(", ")),
            ]
        })
        .collect();
    report.sections.push(SummarySection {
        heading: "Skills".to_owned(),
        blocks: vec![SummaryBlock::Table(ReportTable {
            columns: vec![
                "Name".to_owned(),
                "Description".to_owned(),
                "Size".to_owned(),
                "Issues".to_owned(),
            ],
            rows,
        })],
    });
    report.sections.push(SummarySection {
        heading: "Duplicates".to_owned(),
        blocks: vec![SummaryBlock::Bullets {
            items: vec![
                format!("Exact body groups: {}", duplicates.exact_body.len()),
                format!("Same-name groups: {}", duplicates.same_name.len()),
                format!("Near body pairs: {}", duplicates.near_body.len()),
            ],
        }],
    });
    report.footer = vec!["Generated from a bounded read-only inventory.".to_owned()];
    report
}

/// Execute a dataset operation.
fn run_dataset(args: &DatasetArgs, json: bool) -> Result<CommandOutput, CliError> {
    match &args.command {
        DatasetCommand::Audit(audit_args) => run_dataset_audit(audit_args, json),
        DatasetCommand::Split(split_args) => run_dataset_split(split_args, json),
    }
}

/// Audit a dataset loaded through bounded JSONL helpers.
fn run_dataset_audit(args: &DatasetAuditArgs, json: bool) -> Result<CommandOutput, CliError> {
    let input = args
        .input_path()
        .ok_or_else(|| CliError::Usage("dataset audit needs an INPUT path".to_owned()))?;
    let previous_path = args.previous.as_deref();
    let dataset = load_dataset_input(input, args.seed, previous_path.is_some())?;
    let mut report = audit_dataset(&dataset);
    if let Some(previous_path) = previous_path {
        validate_directory(previous_path, "previous dataset directory")?;
        for split in [Split::Train, Split::Val] {
            validate_file(
                &previous_path.join(split.file_name()),
                "previous dataset split",
            )?;
        }
        let previous = hermes_evolve_dataset::io::load_previous_development(previous_path, None)?;
        let exposure = hermes_evolve_dataset::audit::previous_exposure(&dataset, &previous)?;
        report.ok &= exposure.is_empty();
        report.previous_exposure = Some(exposure);
    }
    let stdout = if json {
        json_output(&report)?
    } else {
        render_audit_plain(&report)
    };
    Ok(CommandOutput {
        code: if report.ok {
            ExitCode::Success
        } else {
            ExitCode::Error
        },
        stdout,
        stderr: String::new(),
    })
}

/// Split a bounded JSONL dataset and write deterministic split files.
fn run_dataset_split(args: &DatasetSplitArgs, json: bool) -> Result<CommandOutput, CliError> {
    let input = args
        .input_path()
        .ok_or_else(|| CliError::Usage("dataset split needs an INPUT path".to_owned()))?;
    validate_ratios(args.train_ratio, args.val_ratio)?;
    validate_file(input, "dataset file")?;
    let examples = load_jsonl(input)?;
    let linked = link_related(&examples, Some(NEAR_DUPLICATE_THRESHOLD))?;
    let dataset = split_examples(&linked, args.train_ratio, args.val_ratio, args.seed);
    hermes_evolve_dataset::audit::validate_dataset(&dataset)?;
    prepare_dataset_output(&args.out)?;
    save_dataset(&args.out, &dataset)?;
    let counts = dataset.counts();
    let value = json!({
        "out": args.out.to_string_lossy(),
        "seed": args.seed,
        "splits": counts,
        "linked_groups": dataset.linked_groups(),
        "linked_examples": linked.len(),
    });
    let stdout = if json {
        json_output(&value)?
    } else {
        format!(
            "out: {}\nseed: {}\ntrain: {}\nval: {}\nholdout: {}\nlinked_groups: {}\n",
            args.out.display(),
            args.seed,
            counts.train,
            counts.val,
            counts.holdout,
            dataset.linked_groups()
        )
    };
    Ok(success_output(stdout))
}

/// Load a pre-split directory, a golden file, or one JSONL file.
///
/// With `require_complete_splits`, any saved split file in a current dataset
/// directory makes all three required. An incomplete set is refused rather than
/// rebuilt from `golden.jsonl`; a directory with no saved split still falls back
/// to the golden source.
fn load_dataset_input(
    path: &Path,
    seed: i64,
    require_complete_splits: bool,
) -> Result<DatasetSplit, CliError> {
    if path.is_dir() {
        validate_directory(path, "dataset directory")?;
        let use_splits = if require_complete_splits {
            hermes_evolve_dataset::io::require_complete_splits(path)?
        } else {
            Split::ALL
                .iter()
                .any(|split| path.join(split.file_name()).exists())
        };
        if use_splits {
            for split in Split::ALL {
                let file = path.join(split.file_name());
                if require_complete_splits || file.exists() {
                    validate_file(&file, "dataset split")?;
                }
            }
            return Ok(load_dataset_dir(path)?);
        }
        let golden = path.join("golden.jsonl");
        validate_file(&golden, "dataset file")?;
        return load_single_dataset(&golden, seed);
    }
    validate_file(path, "dataset file")?;
    load_single_dataset(path, seed)
}

/// Load one JSONL file, link related cases, and apply the default split.
fn load_single_dataset(path: &Path, seed: i64) -> Result<DatasetSplit, CliError> {
    let examples = load_jsonl(path)?;
    let linked = link_related(&examples, Some(NEAR_DUPLICATE_THRESHOLD))?;
    Ok(hermes_evolve_dataset::split::split_examples_default(
        &linked, seed,
    ))
}

/// Validate the three-way split fractions accepted by `dataset split`.
fn validate_ratios(train_ratio: f64, val_ratio: f64) -> Result<(), CliError> {
    let valid = train_ratio.is_finite()
        && val_ratio.is_finite()
        && train_ratio > 0.0
        && train_ratio < 1.0
        && val_ratio > 0.0
        && val_ratio < 1.0 - train_ratio;
    if valid {
        Ok(())
    } else {
        Err(CliError::Usage(
            "--train-ratio and --val-ratio must describe a nonempty three-way split".to_owned(),
        ))
    }
}

/// Prepare a fresh split directory without following symbolic links.
fn prepare_dataset_output(out: &Path) -> Result<(), CliError> {
    if out.as_os_str().is_empty() {
        return Err(CliError::Usage("dataset output path is empty".to_owned()));
    }
    refuse_symlink(out)?;
    match std::fs::symlink_metadata(out) {
        Ok(metadata) if metadata.file_type().is_dir() => {}
        Ok(_) => {
            let display = out.display();
            return Err(CliError::message(format!(
                "dataset output is not a directory: {display}"
            )));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            std::fs::create_dir_all(out)?;
        }
        Err(error) => return Err(CliError::from(error)),
    }
    for split in Split::ALL {
        let file = out.join(split.file_name());
        refuse_symlink(&file)?;
        if file.exists() {
            let metadata = std::fs::symlink_metadata(&file)?;
            if !metadata.file_type().is_file() {
                let display = file.display();
                return Err(CliError::message(format!(
                    "dataset split is not a regular file: {display}"
                )));
            }
        }
    }
    Ok(())
}

/// Render a dataset audit summary.
fn render_audit_plain(report: &hermes_evolve_dataset::types::AuditReport) -> String {
    let mut lines = vec![
        format!("ok: {}", report.ok),
        format!("train: {}", report.splits.train),
        format!("val: {}", report.splits.val),
        format!("holdout: {}", report.splits.holdout),
        format!("linked_groups: {}", report.linked_groups),
        format!("repeated_tasks: {}", report.repeated_tasks.len()),
        format!("leakage_findings: {}", report.leakage.len()),
        format!("categories: {}", report.diversity.categories),
        format!(
            "mean_pairwise_distance: {}",
            report.diversity.mean_pairwise_distance
        ),
    ];
    for finding in &report.leakage {
        lines.push(format!(
            "leakage: {} {} [{}]",
            finding.kind,
            finding.key,
            finding.splits.join(", ")
        ));
    }
    for repeat in &report.repeated_tasks {
        lines.push(format!(
            "repeated_task: {}:{} / {}:{}",
            repeat.first_split, repeat.first, repeat.split, repeat.repeat
        ));
    }
    if let Some(exposure) = &report.previous_exposure {
        lines.push(format!("previous_exposure: {}", exposure.len()));
        for finding in exposure {
            lines.push(format!(
                "previous_exposure: {} holdout:{} {}",
                finding.kind, finding.holdout, finding.previous
            ));
        }
    }
    format!("{}\n", lines.join("\n"))
}

/// Require an existing regular file without symbolic link components.
fn validate_file(path: &Path, label: &str) -> Result<(), CliError> {
    if path.as_os_str().is_empty() {
        return Err(CliError::message(format!("{label} path is empty")));
    }
    refuse_symlink(path)?;
    match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_file() => Ok(()),
        Ok(_) => {
            let display = path.display();
            Err(CliError::message(format!(
                "{label} is not a regular file: {display}"
            )))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let display = path.display();
            Err(CliError::message(format!("{label} not found: {display}")))
        }
        Err(error) => Err(CliError::from(error)),
    }
}

/// Compile-time version of one workspace dependency.
#[derive(Debug, Clone, Copy, Serialize)]
struct CrateVersion {
    name: &'static str,
    version: &'static str,
}

/// Linked workspace crates and their compile-time versions.
const LINKED_CRATES: [CrateVersion; 8] = [
    CrateVersion {
        name: "hermes-evolve-core",
        version: hermes_evolve_core::CRATE_VERSION,
    },
    CrateVersion {
        name: "hermes-evolve-pipeline",
        version: hermes_evolve_pipeline::CRATE_VERSION,
    },
    CrateVersion {
        name: "hermes-evolve-report",
        version: hermes_evolve_report::CRATE_VERSION,
    },
    CrateVersion {
        name: "hermes-evolve-gates",
        version: hermes_evolve_gates::CRATE_VERSION,
    },
    CrateVersion {
        name: "hermes-evolve-targets",
        version: hermes_evolve_targets::CRATE_VERSION,
    },
    CrateVersion {
        name: "hermes-evolve-verification",
        version: hermes_evolve_verification::CRATE_VERSION,
    },
    CrateVersion {
        name: "hermes-evolve-continuation",
        version: hermes_evolve_continuation::CRATE_VERSION,
    },
    CrateVersion {
        name: "hermes-evolve-factory",
        version: hermes_evolve_factory::CRATE_VERSION,
    },
];

/// Workspace version and crate status report.
#[derive(Debug, Serialize)]
struct VersionReport {
    binary: &'static str,
    version: &'static str,
    crate_count: usize,
    linked_crates: usize,
    status: &'static str,
    crates: Vec<CrateVersion>,
}

/// Print the binary version and workspace crate status.
fn run_version(json: bool) -> Result<CommandOutput, CliError> {
    let all_match = LINKED_CRATES
        .iter()
        .all(|entry| entry.version == crate::CRATE_VERSION);
    let status = if all_match { "ok" } else { "version_mismatch" };
    let report = VersionReport {
        binary: "evolve",
        version: crate::CRATE_VERSION,
        crate_count: WORKSPACE_CRATE_COUNT,
        linked_crates: LINKED_CRATES.len(),
        status,
        crates: LINKED_CRATES.to_vec(),
    };
    let stdout = if json {
        format!("{}\n", serde_json::to_string_pretty(&report)?)
    } else {
        let version = report.version;
        let crate_count = report.crate_count;
        let linked_crates = report.linked_crates;
        let status = report.status;
        format!(
            "evolve {version}\ncrate_count: {crate_count}\nlinked_crates: {linked_crates}\nstatus: {status}\n"
        )
    };
    Ok(CommandOutput {
        code: ExitCode::Success,
        stdout,
        stderr: String::new(),
    })
}

/// Refuse a path when the path or any existing ancestor is a symbolic link.
fn refuse_symlink(path: &Path) -> Result<(), CliError> {
    if fsutil::has_symlink_component(path) {
        let display = path.display();
        return Err(CliError::message(format!("refusing symlink: {display}")));
    }
    Ok(())
}

/// Require an existing real directory without symbolic link components.
fn validate_directory(path: &Path, label: &str) -> Result<(), CliError> {
    if path.as_os_str().is_empty() {
        return Err(CliError::message(format!("{label} path is empty")));
    }
    refuse_symlink(path)?;
    match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_dir() => Ok(()),
        Ok(_) => {
            let display = path.display();
            Err(CliError::message(format!(
                "{label} is not a directory: {display}"
            )))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let display = path.display();
            Err(CliError::message(format!("{label} not found: {display}")))
        }
        Err(error) => Err(CliError::from(error)),
    }
}

/// Render a boolean fixture flag as `yes` or `no`.
const fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}
