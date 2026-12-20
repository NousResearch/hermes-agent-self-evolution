//! Subcommand implementations backed by workspace crates.

use std::path::Path;

use hermes_evolve_continuation::tasks;
use hermes_evolve_core::config::EvolutionConfig;
use hermes_evolve_dataset::types::DatasetSplit;
use hermes_evolve_gates::ConstraintValidator;
use hermes_evolve_pipeline::fsutil;
use hermes_evolve_pipeline::mock::{ScriptedPredictor, StaticDatasetProvider, StaticOptimizer};
use hermes_evolve_pipeline::{PipelineDependencies, evolve};
use hermes_evolve_report::library::inspect_run;
use hermes_evolve_targets::contract::parse_suite;
use hermes_evolve_verification::cli as verification_cli;
use hermes_evolve_verification::cli::CliTransport;
use hermes_evolve_verification::error::VerificationError;
use hermes_evolve_verification::util::{MAX_DOCUMENT_BYTES, read_bounded, write_bytes};
use serde::Serialize;
use serde_json::Value;

use crate::args::{ReportArgs, SkillArgs, ValidateArgs, VerifyArgs};
use crate::{Cli, CliError, Command, ExitCode};

/// Hard byte cap applied to validation file reads.
const MAX_VALIDATE_BYTES: usize = 16 * 1024 * 1024;
/// Total number of crates in the hermes-evolve workspace.
const WORKSPACE_CRATE_COUNT: usize = 19;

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
pub(crate) fn execute(cli: &Cli) -> Result<CommandOutput, CliError> {
    match &cli.command {
        Command::Skill(args) => run_skill(args.as_ref(), cli.json),
        Command::Report(args) => run_report(args, cli.json),
        Command::Validate(args) => run_validate(args, cli.json),
        Command::Verify(args) => Ok(run_verify(args)),
        Command::Continuation => run_continuation(cli.json),
        Command::Version => run_version(cli.json),
    }
}

/// Run the offline skill preflight without touching models or subprocesses.
fn run_skill(args: &SkillArgs, json: bool) -> Result<CommandOutput, CliError> {
    validate_skill_paths(args)?;
    if args.test_cmd.is_some() {
        return Err(CliError::message(
            "--test-cmd is refused: the offline CLI never executes subprocesses",
        ));
    }
    if !args.dry_run {
        return Err(CliError::message(
            "live skill evolution is disabled in the offline CLI; pass --dry-run to validate preflight",
        ));
    }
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
    let options = args.pipeline_options();
    let predictor = ScriptedPredictor::new();
    let dataset = StaticDatasetProvider::new(DatasetSplit::default());
    let mut optimizer = StaticOptimizer::unchanged();
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .map_err(CliError::from)?;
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
    Ok(CommandOutput {
        code,
        stdout,
        stderr: String::new(),
    })
}

/// Refuse symbolic links in every user-supplied skill path.
fn validate_skill_paths(args: &SkillArgs) -> Result<(), CliError> {
    refuse_symlink(Path::new(args.skill.as_str()))?;
    for path in [
        args.hermes_path.as_deref(),
        args.dataset.as_deref(),
        args.output_dir.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        refuse_symlink(path)?;
    }
    Ok(())
}

/// Inspect one run directory with bounded, symlink-aware report reads.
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

/// Verify and summarize the embedded continuation manifest.
fn run_continuation(json: bool) -> Result<CommandOutput, CliError> {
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
