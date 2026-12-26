//! End-to-end execution for one skill evolution run.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use hermes_evolve_core::config::EvolutionConfig;
use hermes_evolve_core::digest::{sha256_str, slugify};
use hermes_evolve_dataset::types::{DatasetSplit, Split};
use hermes_evolve_gates::{
    ConstraintResult, ConstraintValidator, Fraction, GatesError, JudgeRequest, JudgeResult,
    LLMJudge, RubricJudge, SkillMetric, exact_target, make_skill_metric,
};
use hermes_evolve_lm::LmError;
use hermes_evolve_lm::budget::CallBudget;
use hermes_evolve_lm::roles::{Endpoint, EvolutionSpec, FactoryOptions, ModelFactory, Role};
use hermes_evolve_optimize::gepa_budget::{GepaBudget, GepaBudgetReport};
use hermes_evolve_optimize::lesson_probes::{
    PredictorResponder, ProbeReport, ProbeRunError, ProbeSet, Responder, gate as lesson_gate,
    gate_with_responder_id as lesson_gate_with_responder, load_probes, sidecar_for,
    task_responder_id,
};
use hermes_evolve_optimize::proposer::SkillEditProposer;
use hermes_evolve_optimize::skill_module::{
    MAX_SKILL_FILE_BYTES, SkillDocument, SkillPredictor, find_skill, load_skill, reassemble_skill,
    skill_search_dirs,
};
use hermes_evolve_stats::permutation::{PairedPermutationOptions, paired_permutation_pvalue_exact};
use hermes_evolve_text::constraints::char_count;
use num_rational::BigRational;
use serde_json::{Map, Value};

use crate::artifacts::RunDirectory;
use crate::dataset::{
    DatasetProvenance, DatasetProvider, DatasetRequest, HoldoutUnit, audit_dataset,
    exact_unit_means, holdout_units, split_overlap_counts, validate_dataset_limits,
};
use crate::diff::unified_diff;
use crate::error::{PipelineError, Result};
use crate::fsutil;
use crate::holdout_evidence::{EvidenceMetadata, HoldoutRecorder, ProtectedEvidenceHeader};
use crate::keyword_tail::keyword_tail;
use crate::optimizer::{OptimizeRequest, SkillOptimizer, body_char_budget};
use crate::options::{EvalSource, MetricKind, PipelineOptions};
use crate::protected_holdout::{ProtectedReport, ProtectedRule, ProtectedVerdict, dataset_digest};
use crate::scoring::{ScoreFailure, ScoredHoldout, score_pairs};
use crate::util::{elapsed_seconds, ensure_finite, json_count, json_f64, seed_i64};
use crate::{
    EXIT_BUDGET, EXIT_ERROR, EXIT_NO_IMPROVEMENT, EXIT_OK, EXIT_SKIPPED, MAX_CANDIDATE_BYTES,
    MAX_DATASET_EXAMPLES, MAX_FROZEN_SKILL_SIZE, MIN_HOLDOUT_EXAMPLES, MIN_TRAIN_EXAMPLES,
};

/// Fatal message reported when the baseline skill cannot be parsed or validated.
const INVALID_BASELINE_SKILL: &str = "Invalid baseline skill; repair it before optimization";

/// Refusal for an apply run whose evaluation data was generated from the skill itself.
///
/// A holdout built from the skill's own text can only confirm the skill as
/// written, so a win on it says nothing about real tasks and cannot authorize
/// overwriting the skill.
const SELF_GENERATED_APPLY: &str = "--apply needs evaluation data that does not come from the skill itself; self-generated synthetic examples cannot authorize overwriting a skill, use --eval-source golden or sessiondb";

/// Largest mixed keyword vote count the bounded tail histogram handles.
const KEYWORD_TAIL_MAX_N: usize = 512;
/// State bound for the bounded keyword tail histogram.
const KEYWORD_TAIL_MAX_STATES: usize = 20_000;
/// Exact enumeration cutoff the paired test uses for keyword holdout scores.
const HEURISTIC_EXACT_MAX_N: usize = 24;

/// Final status of one evolution run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RunStatus {
    /// A significant holdout improvement was verified.
    Improved,
    /// Setup validation completed without running optimization.
    DryRun,
    /// The optimizer returned the baseline body unchanged.
    NoChange,
    /// The evolved skill failed one or more guardrail checks.
    ConstraintsFailed,
    /// No significant holdout gain was observed.
    NotImproved,
    /// A significant keyword-overlap gain was observed, not a quality verdict.
    ProxyGain,
    /// A significant gain broke a protected row or lacked protected coverage.
    ProtectedVeto,
    /// Too few training or holdout examples were available.
    TooFewExamples,
    /// The shared call or wall-clock budget was exhausted.
    BudgetExhausted,
    /// Optimization or holdout evaluation failed without a verdict.
    EvaluationFailed,
    /// The source skill changed during optimization before an apply.
    SourceChanged,
}

impl RunStatus {
    /// Return the lowercase reference name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Improved => "improved",
            Self::DryRun => "dry_run",
            Self::NoChange => "no_change",
            Self::ConstraintsFailed => "constraints_failed",
            Self::NotImproved => "not_improved",
            Self::ProxyGain => "proxy_gain",
            Self::ProtectedVeto => "protected_veto",
            Self::TooFewExamples => "too_few_examples",
            Self::BudgetExhausted => "budget_exhausted",
            Self::EvaluationFailed => "evaluation_failed",
            Self::SourceChanged => "source_changed",
        }
    }

    /// Return the process exit status associated with this run status.
    pub const fn exit_code(self) -> u8 {
        match self {
            Self::Improved | Self::DryRun => EXIT_OK,
            Self::NoChange
            | Self::ConstraintsFailed
            | Self::NotImproved
            | Self::ProxyGain
            | Self::ProtectedVeto => EXIT_NO_IMPROVEMENT,
            Self::TooFewExamples => EXIT_SKIPPED,
            Self::BudgetExhausted => EXIT_BUDGET,
            Self::EvaluationFailed | Self::SourceChanged => EXIT_ERROR,
        }
    }
}

impl fmt::Display for RunStatus {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Map a reference status string to its process exit status.
///
/// Unknown statuses map to [`EXIT_ERROR`].
pub fn status_exit_code(status: &str) -> u8 {
    match status {
        "improved" | "dry_run" => EXIT_OK,
        "no_change" | "constraints_failed" | "not_improved" | "proxy_gain" | "protected_veto" => {
            EXIT_NO_IMPROVEMENT
        }
        "too_few_examples" => EXIT_SKIPPED,
        "budget_exhausted" => EXIT_BUDGET,
        _ => EXIT_ERROR,
    }
}

/// Result of one pipeline invocation.
#[derive(Debug, Clone, PartialEq)]
pub struct EvolveResult {
    /// Final run status.
    pub status: RunStatus,
    /// Resolved path of the skill document.
    pub skill_path: PathBuf,
    /// Run directory holding saved artifacts, when one was created.
    pub output_dir: Option<PathBuf>,
    /// Metrics document written to `metrics.json`, when a run directory exists.
    pub metrics: Map<String, Value>,
}

impl EvolveResult {
    /// Return the lowercase status name.
    pub fn status_str(&self) -> &'static str {
        self.status.as_str()
    }

    /// Return the process exit status for this result.
    pub const fn exit_code(&self) -> u8 {
        self.status.exit_code()
    }

    /// Return one metrics field by key.
    pub fn metric(&self, key: &str) -> Option<&Value> {
        self.metrics.get(key)
    }

    /// Render the result as one JSON object, including `output_dir` when present.
    pub fn to_value(&self) -> Value {
        let mut map = self.metrics.clone();
        if let Some(output_dir) = &self.output_dir {
            map.insert(
                "output_dir".to_owned(),
                Value::String(path_string(output_dir)),
            );
        }
        Value::Object(map)
    }
}

/// Optional test-suite gate applied after structural constraints pass.
pub trait CandidateTestGate {
    /// Exercise the candidate skill and return the resulting constraint.
    fn test_candidate(
        &mut self,
        validator: &ConstraintValidator,
        skill_path: &Path,
        baseline_full: &str,
        evolved_full: &str,
    ) -> ConstraintResult;
}

/// Injected effects and instrumentation for one run.
pub struct PipelineDependencies<'a> {
    /// Task predictor shared by holdout scoring and default probe responses.
    pub predictor: &'a dyn SkillPredictor,
    /// Provider returning the evaluation dataset.
    pub dataset: &'a dyn DatasetProvider,
    /// Optimizer producing a candidate skill body.
    pub optimizer: &'a mut dyn SkillOptimizer,
    /// Optional rubric judge required for judge-metric runs.
    pub judge: Option<Arc<dyn RubricJudge>>,
    /// Optional responder used by the lesson-probe gate.
    pub probe_responder: Option<&'a mut dyn Responder>,
    /// Pre-loaded probe set that bypasses sidecar discovery and validation.
    pub probe_set: Option<ProbeSet>,
    /// Optional test-suite gate used when tests are enabled.
    pub test_gate: Option<&'a mut dyn CandidateTestGate>,
    /// Pre-built model factory. When absent, one is built from options.
    pub model_factory: Option<ModelFactory>,
    /// Fixed run timestamp, overriding the system clock for deterministic runs.
    pub timestamp: Option<String>,
}

impl<'a> PipelineDependencies<'a> {
    /// Create dependencies with no optional hooks.
    pub fn new(
        predictor: &'a dyn SkillPredictor,
        dataset: &'a dyn DatasetProvider,
        optimizer: &'a mut dyn SkillOptimizer,
    ) -> Self {
        Self {
            predictor,
            dataset,
            optimizer,
            judge: None,
            probe_responder: None,
            probe_set: None,
            test_gate: None,
            model_factory: None,
            timestamp: None,
        }
    }

    /// Attach a rubric judge.
    pub fn with_judge(mut self, judge: Arc<dyn RubricJudge>) -> Self {
        self.judge = Some(judge);
        self
    }

    /// Attach a pre-built model factory.
    pub fn with_model_factory(mut self, factory: ModelFactory) -> Self {
        self.model_factory = Some(factory);
        self
    }

    /// Attach a fixed run timestamp.
    pub fn with_timestamp(mut self, timestamp: impl Into<String>) -> Self {
        self.timestamp = Some(timestamp.into());
        self
    }

    /// Attach a custom lesson-probe responder.
    pub fn with_probe_responder(mut self, responder: &'a mut dyn Responder) -> Self {
        self.probe_responder = Some(responder);
        self
    }

    /// Attach an already-loaded probe set instead of reading a sidecar.
    pub fn with_probe_set(mut self, probes: ProbeSet) -> Self {
        self.probe_set = Some(probes);
        self
    }

    /// Attach a candidate test-suite gate.
    pub fn with_test_gate(mut self, test_gate: &'a mut dyn CandidateTestGate) -> Self {
        self.test_gate = Some(test_gate);
        self
    }
}

/// Run the full skill evolution pipeline.
///
/// Validates the skill, probes, options, and model configuration before any
/// dataset or model work. Dry runs return after preflight. Live runs build the
/// dataset, optimize under guardrails, write run artifacts, score the holdout
/// with paired unit-level statistics, and optionally apply a verified result.
pub fn evolve(
    options: &PipelineOptions,
    dependencies: PipelineDependencies<'_>,
) -> Result<EvolveResult> {
    let prepared = prepare_run(options, &dependencies)?;
    if options.dry_run {
        return Ok(status_only_result(RunStatus::DryRun, &prepared.skill_path));
    }
    execute_run(&prepared, dependencies)
}

/// Validated inputs shared by all live pipeline stages.
struct PreparedRun {
    options: PipelineOptions,
    config: EvolutionConfig,
    factory: ModelFactory,
    skill: SkillDocument,
    skill_path: PathBuf,
    /// Identity of the skill file, confirmed unchanged across the baseline read.
    skill_identity: fsutil::FileIdentity,
    skill_slug: String,
    baseline_full: String,
    baseline_body: String,
    dataset_path: Option<PathBuf>,
    probes: Option<ProbeSet>,
    protected: Option<ProtectedRule>,
    validator: ConstraintValidator,
    gepa_budget_report: RefCell<Option<GepaBudgetReport>>,
}

/// Perform every preflight check that must happen before dataset or model work.
fn prepare_run(
    options: &PipelineOptions,
    dependencies: &PipelineDependencies<'_>,
) -> Result<PreparedRun> {
    if options.cap_task_starts && options.optimizer != crate::options::OptimizerKind::Gepa {
        return Err(PipelineError::Value(
            "--cap-task-starts requires --optimizer gepa".to_owned(),
        ));
    }
    let protected = ProtectedRule::build(
        &options.protected_categories,
        options.protected_pass_threshold,
        options.protected_min_units,
    )?;
    let hermes_path = resolve_hermes_path(options);
    let skill_path = find_skill_path(options, hermes_path.as_deref())?;
    // The recorded identity must belong to the file that was parsed, so the
    // file is pinned on both sides of the read. A replacement landing inside
    // the read is refused here instead of being blamed on a later apply.
    let identity_before_read = fsutil::file_identity(&skill_path)?;
    let skill = load_skill(&skill_path).map_err(|error| {
        let message = error.to_string();
        if message.contains("frontmatter") || message.contains("delimiter") {
            PipelineError::Value(INVALID_BASELINE_SKILL.to_owned())
        } else {
            PipelineError::Value(format!("cannot load skill: {message}"))
        }
    })?;
    let skill_identity = fsutil::file_identity(&skill_path)?;
    if !skill_identity.same_as(identity_before_read) {
        return Err(PipelineError::Value(
            "The skill file was replaced while it was being loaded; run again".to_owned(),
        ));
    }
    let skill_slug = safe_skill_slug(&skill);
    let probes = if options.lesson_probes {
        match dependencies.probe_set.clone() {
            Some(probes) => Some(probes),
            None => load_probe_sidecar(options, &skill)?,
        }
    } else {
        None
    };
    validate_pre_baseline(options, hermes_path.is_none())?;
    let mut config = effective_config(options, hermes_path)?;
    let frozen = char_count(&skill.raw).min(MAX_FROZEN_SKILL_SIZE);
    config.max_skill_size = config.max_skill_size.max(frozen);
    let validator = ConstraintValidator::new(config.clone());
    let baseline_results = validator.validate_all_named(&skill.raw, "skill", None);
    if baseline_results.iter().any(|result| !result.passed) {
        return Err(PipelineError::Value(INVALID_BASELINE_SKILL.to_owned()));
    }
    validate_after_baseline(options, dependencies)?;
    let factory = resolve_factory(options, dependencies.model_factory.as_ref())?;
    // Disclose the generator role before any dataset call: an injected factory
    // whose dataset role disagrees with the request is rejected, never ignored.
    if options.eval_source == EvalSource::Synthetic
        && let Some(requested) = options
            .dataset_model
            .as_deref()
            .filter(|model| !model.is_empty())
    {
        let served = factory
            .roles()
            .get(&Role::Dataset)
            .map_or_else(String::new, |spec| spec.model.clone());
        if served != requested {
            return Err(PipelineError::Value(
                "--dataset-model conflicts with the injected model factory's dataset role"
                    .to_owned(),
            ));
        }
    }
    let baseline_full = skill.raw.clone();
    let baseline_body = skill.body.clone();
    let resolved_skill_path = skill.path.clone();
    let dataset_path = options
        .dataset_path
        .as_deref()
        .filter(|path| !path.as_os_str().is_empty())
        .map(fsutil::expand_tilde);
    Ok(PreparedRun {
        options: options.clone(),
        config,
        factory,
        skill,
        skill_path: resolved_skill_path,
        skill_identity,
        skill_slug,
        baseline_full,
        baseline_body,
        dataset_path,
        probes,
        protected,
        validator,
        gepa_budget_report: RefCell::new(None),
    })
}

/// Resolve the target repository override or use the configured location.
fn resolve_hermes_path(options: &PipelineOptions) -> Option<PathBuf> {
    if let Some(repo) = &options.hermes_repo
        && !repo.as_os_str().is_empty()
    {
        return Some(fsutil::expand_tilde(repo));
    }
    options.config.hermes_agent_path.clone()
}

/// Find the skill path or report the directories that were searched.
fn find_skill_path(options: &PipelineOptions, hermes_path: Option<&Path>) -> Result<PathBuf> {
    if let Some(path) = find_skill(&options.skill_name, hermes_path, None) {
        return Ok(path);
    }
    let explicit = fsutil::expand_tilde(Path::new(&options.skill_name));
    if std::fs::symlink_metadata(&explicit)
        .is_ok_and(|metadata| metadata.file_type().is_file() || metadata.file_type().is_symlink())
    {
        return Ok(explicit);
    }
    let searched = skill_search_dirs(hermes_path)
        .iter()
        .map(|directory| directory.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    Err(PipelineError::SkillNotFound(format!(
        "Skill '{}' not found (searched: {searched})",
        options.skill_name
    )))
}

/// Derive a filesystem-safe slug from the skill name or parent directory.
fn safe_skill_slug(skill: &SkillDocument) -> String {
    let raw = if skill.name.is_empty() {
        skill.path.parent().and_then(Path::file_name).map_or_else(
            || "skill".to_owned(),
            |name| name.to_string_lossy().into_owned(),
        )
    } else {
        skill.name.clone()
    };
    let slug = slugify(&raw);
    if slug == "." || slug == ".." {
        "skill".to_owned()
    } else {
        slug
    }
}

/// Load and validate the lesson-probe sidecar when probes are enabled.
fn load_probe_sidecar(
    options: &PipelineOptions,
    skill: &SkillDocument,
) -> Result<Option<ProbeSet>> {
    if !options.lesson_probes {
        return Ok(None);
    }
    load_probes(&sidecar_for(&skill.path), Some(skill.body.as_str()))
        .map_err(|error| PipelineError::InvalidLessonProbes(error.to_string()))
}

/// Validate repository, metric, and apply flags before baseline checks.
fn validate_pre_baseline(options: &PipelineOptions, missing_repo: bool) -> Result<()> {
    if options.run_tests && missing_repo {
        return Err(PipelineError::Value(
            "--run-tests needs a hermes-agent repo (--hermes-repo or HERMES_AGENT_REPO)".to_owned(),
        ));
    }
    if options.apply && options.metric != MetricKind::Judge {
        return Err(PipelineError::Value(
            "Choose judge, heuristic or exact; --apply requires judge".to_owned(),
        ));
    }
    if options.metric == MetricKind::Exact && options.eval_source != EvalSource::Golden {
        return Err(PipelineError::Value(
            "--metric exact requires --eval-source golden".to_owned(),
        ));
    }
    if let Some(model) = options.dataset_model.as_deref() {
        if options.eval_source != EvalSource::Synthetic {
            return Err(PipelineError::Value(
                "--dataset-model applies only to --eval-source synthetic".to_owned(),
            ));
        }
        if model.trim().is_empty() {
            return Err(PipelineError::Value(
                "--dataset-model must be a non-empty model ID".to_owned(),
            ));
        }
    }
    for (flag, model) in [
        ("--served-task-model", options.served_task_model.as_deref()),
        (
            "--served-judge-model",
            options.served_judge_model.as_deref(),
        ),
        (
            "--served-dataset-model",
            options.served_dataset_model.as_deref(),
        ),
        (
            "--served-relevance-model",
            options.served_relevance_model.as_deref(),
        ),
        (
            "--served-reflection-model",
            options.served_reflection_model.as_deref(),
        ),
    ] {
        if model.is_some_and(|value| value.trim().is_empty()) {
            return Err(PipelineError::Value(format!(
                "{flag} must be a non-empty model ID"
            )));
        }
    }
    if options
        .trial_id
        .as_deref()
        .is_some_and(|value| value.trim().is_empty())
    {
        return Err(PipelineError::Value(
            "--trial-id must be a non-empty identifier".to_owned(),
        ));
    }
    Ok(())
}

/// Build the effective configuration and validate its numeric fields.
fn effective_config(
    options: &PipelineOptions,
    hermes_path: Option<PathBuf>,
) -> Result<EvolutionConfig> {
    let mut config = options.config.clone();
    config.hermes_agent_path = hermes_path;
    config.iterations = options.iterations;
    config.optimizer_model.clone_from(&options.optimizer_model);
    config.eval_model.clone_from(&options.eval_model);
    config.judge_model = options
        .judge_model
        .clone()
        .filter(|model| !model.is_empty())
        .unwrap_or_else(|| options.eval_model.clone());
    config.run_pytest = options.run_tests;
    if let Some(output_dir) = &options.output_dir
        && !output_dir.as_os_str().is_empty()
    {
        config.output_dir = fsutil::expand_tilde(output_dir);
    }
    validate_config(&config)?;
    Ok(config)
}

/// Reject non-finite configuration floats and out-of-range thresholds.
fn validate_config(config: &EvolutionConfig) -> Result<()> {
    for (label, value) in [
        ("max_prompt_growth", config.max_prompt_growth),
        ("min_content_retention", config.min_content_retention),
        ("train_ratio", config.train_ratio),
        ("val_ratio", config.val_ratio),
        ("holdout_ratio", config.holdout_ratio),
        ("significance_alpha", config.significance_alpha),
        (
            "tblite_regression_threshold",
            config.tblite_regression_threshold,
        ),
    ] {
        ensure_finite(value, label)?;
    }
    if config.significance_alpha <= 0.0 || config.significance_alpha >= 1.0 {
        return Err(PipelineError::Value(
            "significance_alpha must be strictly between 0 and 1".to_owned(),
        ));
    }
    if !(0.0..=1.0).contains(&config.min_content_retention) {
        return Err(PipelineError::Value(
            "min_content_retention must be in [0, 1]".to_owned(),
        ));
    }
    if config.max_prompt_growth < 0.0 {
        return Err(PipelineError::Value(
            "max_prompt_growth must be non-negative".to_owned(),
        ));
    }
    for (label, ratio) in [
        ("train_ratio", config.train_ratio),
        ("val_ratio", config.val_ratio),
        ("holdout_ratio", config.holdout_ratio),
    ] {
        if !(0.0..=1.0).contains(&ratio) {
            return Err(PipelineError::Value(format!("{label} must be in [0, 1]")));
        }
    }
    if !(0.0..=1.0).contains(&config.tblite_regression_threshold) {
        return Err(PipelineError::Value(
            "tblite_regression_threshold must be in [0, 1]".to_owned(),
        ));
    }
    if config.eval_dataset_size > MAX_DATASET_EXAMPLES {
        return Err(PipelineError::Value(format!(
            "eval_dataset_size exceeds maximum of {MAX_DATASET_EXAMPLES} examples"
        )));
    }
    seed_i64(config.seed)?;
    Ok(())
}

/// Validate iteration, session-consent, and test-gate flags after baseline checks.
fn validate_after_baseline(
    options: &PipelineOptions,
    dependencies: &PipelineDependencies<'_>,
) -> Result<()> {
    if options.iterations < 1 {
        return Err(PipelineError::Value(
            "Iterations must be positive".to_owned(),
        ));
    }
    if options.score_saved_task
        && (options.eval_source != EvalSource::SessionDb || !options.allow_session_data)
    {
        return Err(PipelineError::Value(
            "--score-saved-task requires --eval-source sessiondb and --allow-session-data"
                .to_owned(),
        ));
    }
    if options.claude_projects
        && (options.eval_source != EvalSource::SessionDb || !options.allow_session_data)
    {
        return Err(PipelineError::Value(
            "--claude-projects requires --eval-source sessiondb and --allow-session-data"
                .to_owned(),
        ));
    }
    if !options.dry_run
        && options.eval_source == EvalSource::SessionDb
        && !options.allow_session_data
    {
        return Err(PipelineError::Value(
            "Session scoring sends history to model providers. Pass --allow-session-data to proceed."
                .to_owned(),
        ));
    }
    if options.run_tests && dependencies.test_gate.is_none() {
        return Err(PipelineError::Value(
            "run_tests requires an injected candidate test gate".to_owned(),
        ));
    }
    validate_apply_provenance(options, dependencies.dataset)
}

/// Refuse an apply run before any work when its provider generates examples from the skill.
///
/// The check reads the provider's declared provenance, never the requested
/// `--eval-source`: callers inject their own evaluation data under any source,
/// and only a provider that generates its examples from the skill text is
/// refused.
fn validate_apply_provenance(
    options: &PipelineOptions,
    dataset: &dyn DatasetProvider,
) -> Result<()> {
    if options.apply && dataset.provenance() == DatasetProvenance::SelfGenerated {
        return Err(PipelineError::Value(SELF_GENERATED_APPLY.to_owned()));
    }
    Ok(())
}

/// Build and preflight the role factory used by live injected clients.
pub fn preflight_model_factory(options: &PipelineOptions) -> Result<ModelFactory> {
    resolve_factory(options, None)
}

/// Resolve the model factory and verify credentials for every active role.
fn resolve_factory(
    options: &PipelineOptions,
    provided: Option<&ModelFactory>,
) -> Result<ModelFactory> {
    let reflection_key = options
        .reflection_api_key_env
        .as_deref()
        .filter(|value| !value.is_empty());
    let reflection_base = options
        .reflection_api_base
        .as_deref()
        .filter(|value| !value.is_empty());
    if reflection_key.is_some() && reflection_base.is_none() {
        return Err(PipelineError::Value(
            "--reflection-api-key-env needs --reflection-api-base".to_owned(),
        ));
    }
    let api_key = options
        .api_key_env
        .as_deref()
        .filter(|value| !value.is_empty());
    let api_base = options
        .api_base
        .as_deref()
        .filter(|value| !value.is_empty());
    if api_key.is_some() && api_base.is_none() {
        return Err(PipelineError::Value(
            "--api-key-env needs --api-base".to_owned(),
        ));
    }
    let factory = match provided {
        Some(factory) => factory.clone(),
        None => build_factory(options)?,
    };
    let factory = configure_identity_pins(factory, options, provided.is_none())?;
    // Resolve keys for every active role now: fail before any work.
    let mut preflight = vec![Role::Task, Role::Judge, Role::Reflection];
    if options.eval_source == EvalSource::Synthetic {
        preflight.push(Role::Dataset);
    }
    for role in preflight {
        factory
            .kwargs_for(role)
            .map_err(|error| map_lm_config(&error))?;
    }
    Ok(factory)
}

/// Build a role factory from explicit endpoint, timeout, retry, and budget options.
fn build_factory(options: &PipelineOptions) -> Result<ModelFactory> {
    if !options.dry_run
        && (options.optimizer_model.trim().is_empty() || options.eval_model.trim().is_empty())
    {
        return Err(PipelineError::Value(
            "Choose --eval-model and --optimizer-model explicitly for live evolution.".to_owned(),
        ));
    }
    let mut spec = EvolutionSpec::new(
        non_empty_or(&options.optimizer_model, "offline/reflection"),
        non_empty_or(&options.eval_model, "offline/task"),
    );
    if let Some(judge_model) = options
        .judge_model
        .as_deref()
        .filter(|model| !model.is_empty())
    {
        spec = spec.with_judge_model(judge_model);
    }
    if let Some(dataset_model) = options
        .dataset_model
        .as_deref()
        .filter(|model| !model.is_empty())
    {
        spec = spec.with_dataset_model(dataset_model);
    }
    let budget = CallBudget::new(options.max_lm_calls, options.max_wall_seconds)
        .map_err(|error| map_lm_config(&error))?;
    let mut factory_options = FactoryOptions::new()
        .with_timeout_seconds(options.request_timeout)
        .with_num_retries(options.lm_retries)
        .with_budget(budget)
        .with_cache(options.response_cache);
    if let Some(trial_id) = options
        .trial_id
        .as_deref()
        .filter(|value| !value.trim().is_empty())
    {
        factory_options = factory_options.with_trial_id(trial_id);
    }
    if let Some(api_base) = options
        .api_base
        .as_deref()
        .filter(|value| !value.is_empty())
    {
        let api_key_env = options
            .api_key_env
            .as_deref()
            .filter(|value| !value.is_empty());
        let endpoint = Endpoint::with_private_hosts(
            api_base,
            api_key_env,
            options.allow_remote_endpoint,
            &options.allow_private_hosts,
        )
        .map_err(|error| map_lm_config(&error))?;
        factory_options = factory_options.with_endpoint(endpoint);
    }
    if let Some(reflection_api_base) = options
        .reflection_api_base
        .as_deref()
        .filter(|value| !value.is_empty())
    {
        let api_key_env = options
            .reflection_api_key_env
            .as_deref()
            .filter(|value| !value.is_empty());
        let endpoint = Endpoint::with_private_hosts(
            reflection_api_base,
            api_key_env,
            options.allow_remote_endpoint,
            &options.allow_private_hosts,
        )
        .map_err(|error| map_lm_config(&error))?;
        spec = spec.with_reflection_endpoint(endpoint);
    }
    ModelFactory::new(spec.role_specs(), factory_options).map_err(|error| map_lm_config(&error))
}

/// Apply pipeline identity pins and configure the dedicated-run stop policy.
fn configure_identity_pins(
    mut factory: ModelFactory,
    options: &PipelineOptions,
    pipeline_owned: bool,
) -> Result<ModelFactory> {
    let mut pipeline_pin_configured = false;
    for (role, pin) in [
        (Role::Task, options.served_task_model.as_deref()),
        (Role::Judge, options.served_judge_model.as_deref()),
        (Role::Dataset, options.served_dataset_model.as_deref()),
        (Role::Relevance, options.served_relevance_model.as_deref()),
        (Role::Reflection, options.served_reflection_model.as_deref()),
    ] {
        if let Some(pin) = pin.filter(|value| !value.trim().is_empty()) {
            pipeline_pin_configured = true;
            let current = factory.roles().get(&role).cloned().ok_or_else(|| {
                PipelineError::Value(format!("no model configured for role '{role}'"))
            })?;
            factory = factory
                .with_role(role, current.with_expected_served_model(pin))
                .map_err(|error| map_lm_config(&error))?;
        }
    }
    if pipeline_owned || pipeline_pin_configured {
        factory.budget().set_stop_on_identity_error(true);
    }
    Ok(factory)
}

/// Return `value` when non-empty, otherwise `fallback`.
fn non_empty_or(value: &str, fallback: &str) -> String {
    if value.is_empty() {
        fallback.to_owned()
    } else {
        value.to_owned()
    }
}

/// Map model configuration failures to fatal pipeline errors.
fn map_lm_config(error: &LmError) -> PipelineError {
    PipelineError::Value(error.to_string())
}

type EvaluationData = (DatasetSplit, Vec<HoldoutUnit>, Option<ProtectedReport>);

/// Load evaluation data and stop before optimization when coverage is insufficient.
fn prepare_evaluation_data(
    prepared: &PreparedRun,
    dataset_provider: &dyn DatasetProvider,
    timestamp: Option<&str>,
    run_start: Instant,
    stages: &StageRecorder,
) -> Result<ControlFlow<EvolveResult, EvaluationData>> {
    let dataset = match dataset_provider.load(&dataset_request(prepared)) {
        Ok(dataset) => dataset,
        Err(error) => {
            let failure_type = match error {
                PipelineError::BudgetExhausted(_) => None,
                PipelineError::DatasetModel { kind, .. } => Some(kind),
                error => return Err(error),
            };
            let run = open_run(prepared, timestamp)?;
            return Ok(ControlFlow::Break(early_stop_result(
                prepared,
                &run,
                stages,
                "dataset",
                elapsed_seconds(run_start)?,
                failure_type,
                None,
            )?));
        }
    };
    let units = match validate_dataset(prepared, &dataset)? {
        DatasetSelection::Ready(units) => units,
        DatasetSelection::TooFew => {
            return Ok(ControlFlow::Break(status_only_result(
                RunStatus::TooFewExamples,
                &prepared.skill_path,
            )));
        }
    };
    let protected_plan = prepared
        .protected
        .as_ref()
        .map(|rule| rule.plan(&dataset, &units))
        .transpose()?;
    if protected_plan
        .as_ref()
        .is_some_and(|plan| plan.verdict == ProtectedVerdict::InsufficientCoverage)
    {
        let mut result = status_only_result(RunStatus::TooFewExamples, &prepared.skill_path);
        if let Some(plan) = &protected_plan {
            result
                .metrics
                .insert("protected_holdout".to_owned(), plan.to_value());
        }
        return Ok(ControlFlow::Break(result));
    }
    Ok(ControlFlow::Continue((dataset, units, protected_plan)))
}

/// Execute a live run after preflight validation has completed.
fn execute_run(
    prepared: &PreparedRun,
    dependencies: PipelineDependencies<'_>,
) -> Result<EvolveResult> {
    let PipelineDependencies {
        predictor,
        dataset: dataset_provider,
        optimizer,
        judge,
        probe_responder,
        probe_set: _,
        test_gate,
        model_factory: _,
        timestamp,
    } = dependencies;
    let run_start = Instant::now();
    let stages = StageRecorder::new();
    stages.start("dataset", prepared.factory.budget());
    let (dataset, units, protected_plan) = match prepare_evaluation_data(
        prepared,
        dataset_provider,
        timestamp.as_deref(),
        run_start,
        &stages,
    )? {
        ControlFlow::Continue(evaluation) => evaluation,
        ControlFlow::Break(result) => return Ok(result),
    };
    // Externally loaded rows can still be self-generated: a saved synthetic
    // dataset renamed to a golden directory keeps its row labels.
    if prepared.options.apply && dataset_provider.is_self_generated(&dataset) {
        return Err(PipelineError::Value(SELF_GENERATED_APPLY.to_owned()));
    }
    if let Some(result) = resolution_gate(prepared, &units) {
        return Ok(result);
    }
    let gepa_budget = declare_gepa_budget(prepared, &dataset)?;
    let mut metric = build_metric(prepared, judge.as_ref())?;
    let run = open_run(prepared, timestamp.as_deref())?;
    stages.start("optimization", prepared.factory.budget());
    let optimize_start = Instant::now();
    let (evolved_body, starts_reconciled) = match optimize_candidate(
        prepared,
        optimizer,
        &dataset,
        predictor,
        &metric,
        gepa_budget,
    )? {
        OptimizeOutcome::Completed {
            body,
            starts_reconciled,
        } => {
            validate_candidate_body(prepared, &body)?;
            (body.trim().to_owned(), starts_reconciled)
        }
        OptimizeOutcome::BudgetExhausted => {
            return early_stop_result(
                prepared,
                &run,
                &stages,
                "optimization",
                elapsed_seconds(run_start)?,
                None,
                protected_plan.as_ref(),
            );
        }
        OptimizeOutcome::Failed(type_name) => {
            return early_stop_result(
                prepared,
                &run,
                &stages,
                "optimization",
                elapsed_seconds(run_start)?,
                Some(type_name.as_str()),
                protected_plan.as_ref(),
            );
        }
    };
    let optimization_seconds = elapsed_seconds(optimize_start)?;
    let evolved_full = reassemble_skill(&prepared.skill.frontmatter, &evolved_body);
    run.write_evolved(&evolved_full)?;
    let diff = unified_diff(
        &prepared.baseline_full,
        &evolved_full,
        "baseline/SKILL.md",
        "evolved/SKILL.md",
    );
    run.write_diff(&diff)?;
    let base = base_metrics(
        prepared,
        &run,
        &dataset,
        optimization_seconds,
        &evolved_body,
        &evolved_full,
        protected_plan.as_ref(),
    )?;
    let state = RunState {
        prepared,
        run: &run,
        base_metrics: base,
        run_start,
        stages: &stages,
        holdout_evidence: RefCell::new(None),
    };
    if let Some(result) = state.early_after_optimization(&evolved_full, &metric)? {
        return Ok(result);
    }
    if !starts_reconciled {
        return state.task_starts_failed(&evolved_full);
    }
    if evolved_body == prepared.baseline_body.trim() {
        return state.finish(
            RunStatus::NoChange,
            value_map([("constraints_passed", Value::Null)]),
        );
    }
    if matches!(
        prepared.options.metric,
        MetricKind::Judge | MetricKind::Heuristic
    ) {
        // Holdout scoring keeps judge composites and keyword ratios exact;
        // literal exact labels score as ordinary floats like the reference.
        metric = metric.with_holdout(true);
    }
    let context = FinishContext {
        prepared,
        run: &run,
        dataset: &dataset,
        units: &units,
        metric: &metric,
        evolved_body: &evolved_body,
        evolved_full: &evolved_full,
    };
    verify_and_finish(&context, &state, predictor, test_gate, probe_responder)
}

/// Refuse apply runs whose holdout cannot reach the significance level.
///
/// Even a clean sweep has one equally extreme sign assignment. Count the same
/// independent votes as the final test, not individual turns: with `votes`
/// units the best possible p-value is `2^-votes`.
fn resolution_gate(prepared: &PreparedRun, units: &[HoldoutUnit]) -> Option<EvolveResult> {
    let votes: BTreeSet<&HoldoutUnit> = units.iter().collect();
    let best_p = match i32::try_from(votes.len()) {
        Ok(exponent) => 2.0_f64.powi(-exponent),
        Err(_) => 0.0,
    };
    if best_p < prepared.config.significance_alpha {
        return None;
    }
    if prepared.options.apply {
        return Some(status_only_result(
            RunStatus::TooFewExamples,
            &prepared.skill_path,
        ));
    }
    None
}

/// Per-stage LM call deltas derived from budget snapshots.
///
/// The first recorded stage doubles as the `before_run` baseline, so calls a
/// reused factory already spent before the run are attributed to
/// `before_run` instead of the first stage.
#[derive(Debug, Default)]
struct StageRecorder {
    starts: RefCell<Vec<(&'static str, BTreeMap<String, u64>)>>,
}

impl StageRecorder {
    /// Create a recorder with no stages yet.
    fn new() -> Self {
        Self::default()
    }

    /// Record the start of one stage with the current per-role call counts.
    fn start(&self, name: &'static str, budget: &CallBudget) {
        self.starts
            .borrow_mut()
            .push((name, budget.snapshot().calls));
    }

    /// Compute the per-role call deltas of every stage against `current`.
    fn calls_by_stage(&self, current: &BTreeMap<String, u64>) -> Map<String, Value> {
        let starts = self.starts.borrow();
        let mut names: Vec<&str> = Vec::with_capacity(starts.len() + 1);
        names.push("before_run");
        names.extend(starts.iter().map(|(name, _)| *name));
        let mut snapshots: Vec<&BTreeMap<String, u64>> =
            starts.iter().map(|(_, calls)| calls).collect();
        snapshots.push(current);
        let empty = BTreeMap::new();
        let mut by_stage = Map::new();
        for (index, name) in names.iter().enumerate() {
            let snapshot = snapshots[index];
            let previous = if index == 0 {
                &empty
            } else {
                snapshots[index - 1]
            };
            let mut delta = Map::new();
            for (role, count) in snapshot {
                let before = previous.get(role).copied().unwrap_or(0);
                if *count != before {
                    delta.insert(role.clone(), Value::from(count.saturating_sub(before)));
                }
            }
            by_stage.insert((*name).to_owned(), Value::Object(delta));
        }
        by_stage
    }
}

/// Bound the optimizer-returned body before reassembly, artifacts, or diffing.
fn validate_candidate_body(prepared: &PreparedRun, body: &str) -> Result<()> {
    if body.len() > MAX_CANDIDATE_BYTES {
        return Err(PipelineError::Value(format!(
            "candidate body exceeds maximum size of {MAX_CANDIDATE_BYTES} bytes"
        )));
    }
    let max_chars = body_char_budget(&prepared.skill, &prepared.config)?;
    if char_count(body) > max_chars {
        return Err(PipelineError::Value(format!(
            "candidate body exceeds maximum size of {max_chars} characters"
        )));
    }
    Ok(())
}

/// Context for constraint validation, holdout scoring, and final artifacts.
struct FinishContext<'a> {
    prepared: &'a PreparedRun,
    run: &'a RunDirectory,
    dataset: &'a DatasetSplit,
    units: &'a [HoldoutUnit],
    metric: &'a SkillMetric,
    evolved_body: &'a str,
    evolved_full: &'a str,
}

/// Report whether task failures or the sticky judge flag refuse promotion.
fn has_recorded_evaluation_failures(prepared: &PreparedRun, metric: &SkillMetric) -> bool {
    !prepared.factory.budget().snapshot().failures.is_empty() || metric.judge_failed()
}

/// Run constraints, paired holdout scoring, and the optional source apply.
fn verify_and_finish(
    context: &FinishContext<'_>,
    state: &RunState<'_>,
    predictor: &dyn SkillPredictor,
    test_gate: Option<&mut dyn CandidateTestGate>,
    probe_responder: Option<&mut dyn Responder>,
) -> Result<EvolveResult> {
    let prepared = context.prepared;
    if has_recorded_evaluation_failures(prepared, context.metric) {
        return state.optimization_failed(context.evolved_full);
    }
    let constraints = match collect_constraints(
        prepared,
        context.evolved_body,
        context.evolved_full,
        context.run,
        predictor,
        test_gate,
        probe_responder,
        state.stages,
    )? {
        ConstraintOutcome::ProbeBudgetExhausted => {
            return state.budget_stop("lesson_probes", context.evolved_full);
        }
        ConstraintOutcome::ProbeUnavailable(verdict) => {
            return state.lesson_probe_failed(context.evolved_full, verdict);
        }
        ConstraintOutcome::Ready(results) => results,
    };
    if has_recorded_evaluation_failures(prepared, context.metric) {
        return state.optimization_failed(context.evolved_full);
    }
    if !constraints.iter().all(|result| result.passed) {
        let extras = value_map([
            ("constraints_passed", Value::Bool(false)),
            ("constraints", constraint_report(&constraints)),
        ]);
        return state.finish(RunStatus::ConstraintsFailed, extras);
    }
    state.stages.start("holdout", prepared.factory.budget());
    if prepared.options.record_holdout {
        let metadata = evidence_metadata(prepared, context, state)?;
        let recorder = HoldoutRecorder::open(context.run.path(), metadata)?;
        *state.holdout_evidence.borrow_mut() = Some(recorder);
    }
    let mut evidence = state.holdout_evidence.borrow_mut().take();
    let scored = match score_pairs(
        &prepared.baseline_body,
        context.evolved_body,
        &context.dataset.holdout,
        context.metric,
        context.units,
        prepared.config.seed,
        predictor,
        evidence.as_mut(),
    ) {
        Ok(scored) => scored,
        Err(failure) if failure.is_budget() => {
            *state.holdout_evidence.borrow_mut() = evidence;
            return state.holdout_budget_stop(context.evolved_full, &failure);
        }
        Err(failure) => {
            *state.holdout_evidence.borrow_mut() = evidence;
            return state.holdout_failed(context.evolved_full, &failure);
        }
    };
    *state.holdout_evidence.borrow_mut() = evidence;
    if has_recorded_evaluation_failures(prepared, context.metric) {
        return state.optimization_failed(context.evolved_full);
    }
    let (baseline_exact, evolved_exact) = exact_row_scores(&scored)?;
    let protected_audit = prepared
        .protected
        .as_ref()
        .map(|rule| {
            rule.evaluate(
                context.dataset,
                context.units,
                &baseline_exact,
                &evolved_exact,
            )
        })
        .transpose()?;
    let vetoed = protected_audit
        .as_ref()
        .is_some_and(|audit| audit.verdict != ProtectedVerdict::Passed);
    let eval_stats = compute_stats(
        prepared,
        context.units,
        &scored,
        &baseline_exact,
        &evolved_exact,
    )?;
    let status = verdict_status(prepared.options.metric, eval_stats.significant, vetoed);
    // An apply writes the skill before any verdict is recorded, so a recorded
    // `improved` status on an apply run always describes an applied skill.
    if prepared.options.apply
        && eval_stats.significant
        && !vetoed
        && !apply_if_unchanged(prepared, context.evolved_full)?
    {
        let mut extras = Map::new();
        if let Some(audit) = &protected_audit {
            extras.insert("protected_holdout".to_owned(), audit.to_value());
        }
        state.finish(RunStatus::SourceChanged, extras)?;
        return Err(PipelineError::SourceChanged);
    }
    let mut extras = success_extras(&constraints, &eval_stats)?;
    if let Some(audit) = protected_audit {
        extras.insert("protected_holdout".to_owned(), audit.into_value());
    }
    state.finish(status, extras)
}

/// Build the fixed evidence metadata for one holdout recording.
fn evidence_metadata(
    prepared: &PreparedRun,
    context: &FinishContext<'_>,
    state: &RunState<'_>,
) -> Result<EvidenceMetadata> {
    let seed = i64::try_from(prepared.config.seed)
        .map_err(|_| PipelineError::Value("seed must fit in a signed 64-bit integer".to_owned()))?;
    let protected = prepared
        .protected
        .as_ref()
        .map(|rule| ProtectedEvidenceHeader {
            categories: rule.categories().to_vec(),
            pass_threshold: rule.pass_threshold(),
            min_units: rule.min_units(),
        });
    let protected_dataset_digest = if prepared.protected.is_some() {
        Some(dataset_digest(context.dataset)?)
    } else {
        None
    };
    Ok(EvidenceMetadata {
        metric: prepared.options.metric,
        models: serde_json::to_value(prepared.factory.describe())?,
        seed,
        alpha: prepared.config.significance_alpha,
        trial_id: prepared.options.trial_id.clone().unwrap_or_default(),
        timestamp: state.run.timestamp().to_owned(),
        skill_name: prepared.skill.name.clone(),
        baseline_sha256: sha256_str(prepared.baseline_body.trim()),
        evolved_sha256: sha256_str(context.evolved_body),
        examples: context.dataset.holdout.len(),
        holdout_rows: context.dataset.holdout.clone(),
        task_model: role_model(&prepared.factory, Role::Task),
        judge_model: (prepared.options.metric == MetricKind::Judge)
            .then(|| role_model(&prepared.factory, Role::Judge)),
        protected,
        protected_dataset_digest,
    })
}

/// Build the dataset request view for the current run.
fn dataset_request(prepared: &PreparedRun) -> DatasetRequest<'_> {
    DatasetRequest {
        skill: &prepared.skill,
        skill_slug: &prepared.skill_slug,
        config: &prepared.config,
        eval_source: prepared.options.eval_source,
        dataset_path: prepared.dataset_path.as_deref(),
        claude_projects: prepared.options.claude_projects,
        score_saved_task: prepared.options.score_saved_task,
        allow_session_data: prepared.options.allow_session_data,
    }
}

/// Dataset validation outcome before the run directory is created.
enum DatasetSelection {
    Ready(Vec<HoldoutUnit>),
    TooFew,
}

/// Validate labels, unit independence, leakage, and minimum split sizes.
fn validate_dataset(prepared: &PreparedRun, dataset: &DatasetSplit) -> Result<DatasetSelection> {
    validate_dataset_limits(dataset)?;
    if prepared.options.eval_source == EvalSource::Golden
        && prepared.options.metric == MetricKind::Judge
        && has_literal_label(dataset)
    {
        return Err(PipelineError::Value(
            "Golden exact: or json: labels require --metric exact, not a model judge. Separate prose rubrics from exact labels and omit --apply."
                .to_owned(),
        ));
    }
    let units = holdout_units(dataset)?;
    audit_dataset(dataset)?;
    if prepared.options.metric == MetricKind::Exact {
        validate_exact_labels(dataset)?;
    }
    if dataset.train.len() < MIN_TRAIN_EXAMPLES || dataset.holdout.len() < MIN_HOLDOUT_EXAMPLES {
        return Ok(DatasetSelection::TooFew);
    }
    Ok(DatasetSelection::Ready(units))
}

/// Report whether any example uses a literal label rejected by a model judge.
fn has_literal_label(dataset: &DatasetSplit) -> bool {
    for split in Split::ALL {
        for row in dataset.split(split) {
            if row.expected_behavior.starts_with("exact:")
                || row.expected_behavior.starts_with("json:")
            {
                return true;
            }
        }
    }
    false
}

/// Reject malformed or missing literal labels in exact mode.
fn validate_exact_labels(dataset: &DatasetSplit) -> Result<()> {
    for split in Split::ALL {
        for row in dataset.split(split) {
            exact_target(&row.expected_behavior).map_err(|_| {
                PipelineError::Value(
                    "Expected exact:<nonblank answer> or json:<valid object>".to_owned(),
                )
            })?;
        }
    }
    Ok(())
}

/// Adapter that lets a shared judge object back an owned rubric evaluator.
struct SharedJudge(Arc<dyn RubricJudge>);

impl RubricJudge for SharedJudge {
    fn evaluate(&self, request: &JudgeRequest<'_>) -> std::result::Result<JudgeResult, GatesError> {
        self.0.evaluate(request)
    }
}

/// Build the fitness metric and require an injected judge for judge runs.
fn build_metric(
    prepared: &PreparedRun,
    judge: Option<&Arc<dyn RubricJudge>>,
) -> Result<SkillMetric> {
    let exact = prepared.options.metric == MetricKind::Exact;
    let judge_object = if prepared.options.metric == MetricKind::Judge {
        let Some(judge) = judge else {
            return Err(PipelineError::Value(
                "judge metric requires an injected rubric judge".to_owned(),
            ));
        };
        Some(LLMJudge::from_boxed(
            prepared.config.clone(),
            Box::new(SharedJudge(Arc::clone(judge))),
        ))
    } else {
        None
    };
    Ok(make_skill_metric(judge_object, None, None, exact))
}

/// Declare and validate the GEPA allowance before optimizer setup starts.
fn declare_gepa_budget(
    prepared: &PreparedRun,
    dataset: &DatasetSplit,
) -> Result<Option<GepaBudget>> {
    if prepared.options.optimizer == crate::options::OptimizerKind::Mipro {
        return Ok(None);
    }
    let iterations = prepared.config.iterations;
    let budget = GepaBudget::new(iterations, dataset.train.len(), dataset.val.len())
        .map_err(|error| PipelineError::Value(error.to_string()))?;
    if budget.limit() < budget.minimum() {
        return Err(PipelineError::Value(format!(
            "--iterations {iterations} allows {} logical GEPA slots, but GEPA needs {} on this split to validate the baseline and test one edit. Use --iterations {} or more.",
            budget.limit(),
            budget.minimum(),
            budget.min_iterations()
        )));
    }
    if prepared.options.cap_task_starts {
        budget.cap_starts();
    }
    Ok(Some(budget))
}

/// Optimizer outcome before the candidate body is trimmed and assembled.
enum OptimizeOutcome {
    Completed {
        body: String,
        starts_reconciled: bool,
    },
    BudgetExhausted,
    /// The optimizer failed with a model-class error; the run is recorded.
    Failed(String),
}

/// Construct the constrained proposer and run the injected optimizer.
fn optimize_candidate(
    prepared: &PreparedRun,
    optimizer: &mut dyn SkillOptimizer,
    dataset: &DatasetSplit,
    predictor: &dyn SkillPredictor,
    metric: &SkillMetric,
    mut gepa_budget: Option<GepaBudget>,
) -> Result<OptimizeOutcome> {
    let budget = body_char_budget(&prepared.skill, &prepared.config)?;
    let mut proposer = SkillEditProposer::new(
        prepared.baseline_body.as_str(),
        budget,
        prepared.config.min_content_retention,
    )?;
    let task_model = role_model(&prepared.factory, Role::Task);
    let reflection_model = role_model(&prepared.factory, Role::Reflection);
    let mut request = OptimizeRequest {
        optimizer: prepared.options.optimizer,
        iterations: prepared.config.iterations,
        baseline_body: &prepared.baseline_body,
        frontmatter: &prepared.skill.frontmatter,
        proposer: &mut proposer,
        config: &prepared.config,
        task_model: &task_model,
        reflection_model: &reflection_model,
        train: &dataset.train,
        val: &dataset.val,
        predictor,
        metric,
        seed: prepared.config.seed,
        gepa_budget: gepa_budget.as_mut(),
    };
    let result = optimizer.optimize(&mut request);
    let starts_reconciled = request
        .gepa_budget
        .as_deref()
        .is_none_or(GepaBudget::starts_reconciled);
    let report = request.gepa_budget.as_deref().map(GepaBudget::report);
    prepared.gepa_budget_report.replace(report);
    match result {
        Ok(body) => Ok(OptimizeOutcome::Completed {
            body,
            starts_reconciled,
        }),
        Err(PipelineError::BudgetExhausted(_)) => Ok(OptimizeOutcome::BudgetExhausted),
        Err(PipelineError::Optimizer(_)) => {
            Ok(OptimizeOutcome::Failed("OptimizerError".to_owned()))
        }
        Err(PipelineError::Judge(_)) => Ok(OptimizeOutcome::Failed("JudgeError".to_owned())),
        Err(error) => Err(error),
    }
}

/// Return the configured model identifier for one role.
fn role_model(factory: &ModelFactory, role: Role) -> String {
    factory
        .roles()
        .get(&role)
        .map_or_else(String::new, |spec| spec.model.clone())
}

/// Create the run directory and persist the baseline skill artifact.
fn open_run(prepared: &PreparedRun, timestamp: Option<&str>) -> Result<RunDirectory> {
    let timestamp = match timestamp {
        Some(value) => value.to_owned(),
        None => fsutil::current_timestamp()?,
    };
    let run = RunDirectory::open(
        &prepared.config.output_dir,
        &prepared.skill_slug,
        &timestamp,
    )?;
    run.write_baseline(&prepared.baseline_full)?;
    Ok(run)
}

/// Metrics and artifact context shared by post-optimization finish paths.
struct RunState<'a> {
    prepared: &'a PreparedRun,
    run: &'a RunDirectory,
    base_metrics: Map<String, Value>,
    run_start: Instant,
    stages: &'a StageRecorder,
    holdout_evidence: RefCell<Option<HoldoutRecorder>>,
}

impl RunState<'_> {
    /// Write the final metrics document and return the result.
    fn finish(&self, status: RunStatus, extra: Map<String, Value>) -> Result<EvolveResult> {
        let mut metrics = self.base_metrics.clone();
        for (key, value) in extra {
            metrics.insert(key, value);
        }
        metrics.insert(
            "lm_budget".to_owned(),
            budget_value(self.prepared, self.stages)?,
        );
        // Only reporting needs floats: measure the whole run, not one stage.
        metrics.insert(
            "elapsed_seconds".to_owned(),
            json_f64(elapsed_seconds(self.run_start)?, "elapsed_seconds")?,
        );
        metrics.insert(
            "status".to_owned(),
            Value::String(status.as_str().to_owned()),
        );
        if let Some(recorder) = self.holdout_evidence.borrow_mut().take() {
            metrics.insert("holdout_evidence".to_owned(), recorder.finalize()?);
        }
        let document = Value::Object(metrics.clone());
        validate_metric_numbers(&document, 0)?;
        let text = serde_json::to_string_pretty(&document)?;
        self.run.write_metrics(&text)?;
        Ok(EvolveResult {
            status,
            skill_path: self.prepared.skill_path.clone(),
            output_dir: Some(self.run.path().to_path_buf()),
            metrics,
        })
    }

    /// Preserve an unverified proposal without exposing it as the review output.
    ///
    /// The stopped run keeps the baseline in `evolved_skill.md` and an empty
    /// `skill.diff`; the proposal is retained in `evolved_candidate.md` and
    /// `candidate.diff`.
    fn preserve_candidate(&self, evolved_full: &str) -> Result<()> {
        let diff = unified_diff(
            &self.prepared.baseline_full,
            evolved_full,
            "baseline/SKILL.md",
            "evolved/SKILL.md",
        );
        self.run.write_candidate(evolved_full)?;
        self.run.write_candidate_diff(&diff)?;
        self.run.write_evolved(&self.prepared.baseline_full)?;
        self.run.write_diff("")?;
        Ok(())
    }

    /// Stop on budget exhaustion, preserving the candidate for inspection.
    fn budget_stop(&self, stage: &str, evolved_full: &str) -> Result<EvolveResult> {
        self.preserve_candidate(evolved_full)?;
        let mut extra = value_map([
            ("budget_stage", Value::String(stage.to_owned())),
            ("candidate_preserved", Value::Bool(true)),
        ]);
        insert_null_scores(&mut extra);
        self.finish(RunStatus::BudgetExhausted, extra)
    }

    /// Stop after recorded model failures, preserving the candidate artifact.
    fn optimization_failed(&self, evolved_full: &str) -> Result<EvolveResult> {
        self.preserve_candidate(evolved_full)?;
        let mut extra = value_map([
            ("failure_stage", Value::String("optimization".to_owned())),
            ("candidate_preserved", Value::Bool(true)),
        ]);
        insert_null_scores(&mut extra);
        self.finish(RunStatus::EvaluationFailed, extra)
    }

    /// Refuse a holdout verdict when physical starts do not match logical charges.
    fn task_starts_failed(&self, evolved_full: &str) -> Result<EvolveResult> {
        self.preserve_candidate(evolved_full)?;
        let mut extra = value_map([
            ("failure_stage", Value::String("optimization".to_owned())),
            (
                "message",
                Value::String(
                    "Task starts do not match the GEPA cases charged. No holdout verdict."
                        .to_owned(),
                ),
            ),
            ("candidate_preserved", Value::Bool(true)),
        ]);
        insert_null_scores(&mut extra);
        self.finish(RunStatus::EvaluationFailed, extra)
    }

    /// Record where a budget-stopped holdout stopped and preserve the candidate.
    fn holdout_budget_stop(
        &self,
        evolved_full: &str,
        failure: &ScoreFailure,
    ) -> Result<EvolveResult> {
        self.preserve_candidate(evolved_full)?;
        let mut extra = value_map([
            ("budget_stage", Value::String("holdout".to_owned())),
            ("holdout_failure", failure.failure_value()),
            ("candidate_preserved", Value::Bool(true)),
        ]);
        insert_null_scores(&mut extra);
        self.finish(RunStatus::BudgetExhausted, extra)
    }

    /// Record a failed holdout evaluation and return the fatal error.
    fn holdout_failed(&self, evolved_full: &str, failure: &ScoreFailure) -> Result<EvolveResult> {
        self.preserve_candidate(evolved_full)?;
        let mut extra = value_map([
            ("failure_stage", Value::String("holdout".to_owned())),
            (
                "failure_type",
                Value::String(failure.type_name().to_owned()),
            ),
            ("holdout_failure", failure.failure_value()),
            ("candidate_preserved", Value::Bool(true)),
        ]);
        insert_null_scores(&mut extra);
        self.finish(RunStatus::EvaluationFailed, extra)?;
        Err(PipelineError::IncompleteHoldout {
            type_name: failure.type_name().to_owned(),
            location: failure.describe_location(),
        })
    }

    /// Record an unavailable lesson-probe measurement without claiming a regression.
    fn lesson_probe_failed(&self, evolved_full: &str, verdict: &str) -> Result<EvolveResult> {
        self.preserve_candidate(evolved_full)?;
        let mut extra = value_map([
            ("failure_stage", Value::String("lesson_probes".to_owned())),
            (
                "failure_type",
                Value::String(format!("lesson_probe_{verdict}")),
            ),
            ("constraints_passed", Value::Null),
            ("candidate_preserved", Value::Bool(true)),
        ]);
        insert_null_scores(&mut extra);
        self.finish(RunStatus::EvaluationFailed, extra)
    }

    /// Return an early result when the factory recorded exhaustion or failures.
    fn early_after_optimization(
        &self,
        evolved_full: &str,
        metric: &SkillMetric,
    ) -> Result<Option<EvolveResult>> {
        if self.prepared.factory.budget().exhausted() {
            return self.budget_stop("optimization", evolved_full).map(Some);
        }
        if has_recorded_evaluation_failures(self.prepared, metric) {
            return self.optimization_failed(evolved_full).map(Some);
        }
        Ok(None)
    }
}

/// Serialize the budget snapshot with the per-stage call deltas attached.
fn budget_value(prepared: &PreparedRun, stages: &StageRecorder) -> Result<Value> {
    let snapshot = prepared.factory.budget().snapshot();
    let mut value = serde_json::to_value(&snapshot)?;
    if let Some(map) = value.as_object_mut() {
        map.insert(
            "calls_by_stage".to_owned(),
            Value::Object(stages.calls_by_stage(&snapshot.calls)),
        );
    }
    Ok(value)
}

/// Attach the latest logical evaluation ledger, when GEPA has started.
fn attach_gepa_budget(prepared: &PreparedRun, metrics: &mut Map<String, Value>) {
    let report = prepared
        .gepa_budget_report
        .borrow()
        .as_ref()
        .map(|report| report.to_value());
    if let Some(report) = report {
        metrics.insert("gepa_budget".to_owned(), report);
    }
}

/// Write metrics for an early stop that occurred before base metrics existed.
///
/// `failure_type` records a model-failure class; without one the stop is a
/// budget exhaustion at `stage`.
fn early_stop_result(
    prepared: &PreparedRun,
    run: &RunDirectory,
    stages: &StageRecorder,
    stage: &str,
    elapsed: f64,
    failure_type: Option<&str>,
    protected_plan: Option<&ProtectedReport>,
) -> Result<EvolveResult> {
    let mut metrics = Map::new();
    if let Some(plan) = protected_plan {
        metrics.insert("protected_holdout".to_owned(), plan.to_value());
    }
    attach_gepa_budget(prepared, &mut metrics);
    metrics.insert(
        "skill_name".to_owned(),
        Value::String(prepared.skill.name.clone()),
    );
    metrics.insert(
        "skill_path".to_owned(),
        Value::String(path_string(&prepared.skill_path)),
    );
    metrics.insert(
        "timestamp".to_owned(),
        Value::String(run.timestamp().to_owned()),
    );
    metrics.insert(
        "optimizer".to_owned(),
        Value::String(prepared.options.optimizer.as_str().to_owned()),
    );
    metrics.insert(
        "fitness".to_owned(),
        Value::String(prepared.options.metric.as_str().to_owned()),
    );
    metrics.insert(
        "iterations".to_owned(),
        json_count(prepared.config.iterations)?,
    );
    metrics.insert(
        "models".to_owned(),
        serde_json::to_value(prepared.factory.describe())?,
    );
    metrics.insert(
        "trial_id".to_owned(),
        Value::String(prepared.options.trial_id.clone().unwrap_or_default()),
    );
    metrics.insert("seed".to_owned(), Value::from(prepared.config.seed));
    metrics.insert("lm_budget".to_owned(), budget_value(prepared, stages)?);
    metrics.insert(
        "elapsed_seconds".to_owned(),
        json_f64(elapsed, "elapsed_seconds")?,
    );
    let status = if failure_type.is_some() {
        RunStatus::EvaluationFailed
    } else {
        RunStatus::BudgetExhausted
    };
    metrics.insert(
        "status".to_owned(),
        Value::String(status.as_str().to_owned()),
    );
    if let Some(type_name) = failure_type {
        metrics.insert("failure_stage".to_owned(), Value::String(stage.to_owned()));
        metrics.insert(
            "failure_type".to_owned(),
            Value::String(type_name.to_owned()),
        );
    } else {
        metrics.insert("budget_stage".to_owned(), Value::String(stage.to_owned()));
    }
    metrics.insert("candidate_preserved".to_owned(), Value::Bool(false));
    insert_null_scores(&mut metrics);
    let document = Value::Object(metrics.clone());
    validate_metric_numbers(&document, 0)?;
    let text = serde_json::to_string_pretty(&document)?;
    run.write_metrics(&text)?;
    Ok(EvolveResult {
        status,
        skill_path: prepared.skill_path.clone(),
        output_dir: Some(run.path().to_path_buf()),
        metrics,
    })
}

/// Build the common metrics fields recorded after optimization completes.
fn base_metrics(
    prepared: &PreparedRun,
    run: &RunDirectory,
    dataset: &DatasetSplit,
    optimization_seconds: f64,
    evolved_body: &str,
    evolved_full: &str,
    protected_plan: Option<&ProtectedReport>,
) -> Result<Map<String, Value>> {
    let mut metrics = Map::new();
    if let Some(plan) = protected_plan {
        metrics.insert("protected_holdout".to_owned(), plan.to_value());
    }
    attach_gepa_budget(prepared, &mut metrics);
    metrics.insert(
        "skill_name".to_owned(),
        Value::String(prepared.skill.name.clone()),
    );
    metrics.insert(
        "skill_path".to_owned(),
        Value::String(path_string(&prepared.skill_path)),
    );
    metrics.insert(
        "timestamp".to_owned(),
        Value::String(run.timestamp().to_owned()),
    );
    metrics.insert(
        "optimizer".to_owned(),
        Value::String(prepared.options.optimizer.as_str().to_owned()),
    );
    metrics.insert(
        "fitness".to_owned(),
        Value::String(prepared.options.metric.as_str().to_owned()),
    );
    metrics.insert(
        "iterations".to_owned(),
        json_count(prepared.config.iterations)?,
    );
    metrics.insert(
        "optimizer_model".to_owned(),
        Value::String(role_model(&prepared.factory, Role::Reflection)),
    );
    metrics.insert(
        "eval_model".to_owned(),
        Value::String(role_model(&prepared.factory, Role::Task)),
    );
    metrics.insert(
        "models".to_owned(),
        serde_json::to_value(prepared.factory.describe())?,
    );
    metrics.insert(
        "trial_id".to_owned(),
        Value::String(prepared.options.trial_id.clone().unwrap_or_default()),
    );
    metrics.insert("seed".to_owned(), Value::from(prepared.config.seed));
    metrics.insert(
        "train_examples".to_owned(),
        json_count(dataset.train.len())?,
    );
    metrics.insert("val_examples".to_owned(), json_count(dataset.val.len())?);
    metrics.insert(
        "holdout_examples".to_owned(),
        json_count(dataset.holdout.len())?,
    );
    metrics.insert(
        "optimization_seconds".to_owned(),
        json_f64(optimization_seconds, "optimization_seconds")?,
    );
    metrics.insert(
        "near_duplicate_pairs_by_split".to_owned(),
        serde_json::to_value(split_overlap_counts(dataset)?)?,
    );
    metrics.insert(
        "baseline_sha256".to_owned(),
        Value::String(sha256_str(prepared.baseline_body.trim())),
    );
    metrics.insert(
        "evolved_sha256".to_owned(),
        Value::String(sha256_str(evolved_body)),
    );
    metrics.insert(
        "baseline_size".to_owned(),
        json_count(char_count(&prepared.baseline_full))?,
    );
    metrics.insert(
        "evolved_size".to_owned(),
        json_count(char_count(evolved_full))?,
    );
    Ok(metrics)
}

/// Outcome of structural, test-suite, and lesson-probe constraints.
enum ConstraintOutcome {
    Ready(Vec<ConstraintResult>),
    ProbeBudgetExhausted,
    ProbeUnavailable(&'static str),
}

/// Run every constraint gate in reference order.
fn collect_constraints(
    prepared: &PreparedRun,
    evolved_body: &str,
    evolved_full: &str,
    run: &RunDirectory,
    predictor: &dyn SkillPredictor,
    test_gate: Option<&mut dyn CandidateTestGate>,
    probe_responder: Option<&mut dyn Responder>,
    stages: &StageRecorder,
) -> Result<ConstraintOutcome> {
    let mut results = prepared.validator.validate_all_named(
        evolved_full,
        "skill",
        Some(prepared.baseline_full.as_str()),
    );
    let mut all_pass = results.iter().all(|result| result.passed);
    if prepared.options.run_tests && all_pass {
        let Some(gate) = test_gate else {
            return Err(PipelineError::Value(
                "run_tests requires an injected candidate test gate".to_owned(),
            ));
        };
        results.push(gate.test_candidate(
            &prepared.validator,
            &prepared.skill_path,
            &prepared.baseline_full,
            evolved_full,
        ));
        all_pass = results.iter().all(|result| result.passed);
    }
    if prepared.probes.is_some() && all_pass {
        stages.start("lesson_probes", prepared.factory.budget());
        // Only the default predictor responder stands in for the configured
        // task route. An injected responder is arbitrary, so it stays
        // unlabelled and its report is refused by offline pooling.
        let responder_id = probe_responder
            .is_none()
            .then(|| probe_responder_id(&prepared.factory));
        match run_probe_gate(
            prepared.probes.as_ref(),
            &prepared.baseline_body,
            evolved_body,
            predictor,
            probe_responder,
            responder_id.as_deref(),
        )? {
            ProbeGateOutcome::BudgetExhausted => {
                return Ok(ConstraintOutcome::ProbeBudgetExhausted);
            }
            ProbeGateOutcome::Done(Some(boxed)) => {
                let (result, report) = *boxed;
                run.write_lesson_probes(&report.to_json_pretty())?;
                let verdict = report.verdict();
                if matches!(verdict, "error" | "invalid") {
                    return Ok(ConstraintOutcome::ProbeUnavailable(verdict));
                }
                results.push(result);
            }
            ProbeGateOutcome::Done(None) => {}
        }
    }
    Ok(ConstraintOutcome::Ready(results))
}

/// Outcome of the lesson-probe gate call.
enum ProbeGateOutcome {
    Done(Option<Box<(ConstraintResult, ProbeReport)>>),
    BudgetExhausted,
}

/// Bind offline probe repeats to the configured task route.
///
/// The route is the task model, the expected served model, the sampling
/// settings, and the resolved endpoint base URL, hashed through the shared
/// responder identity helper. It labels evidence for pooling only when the
/// predictor-backed default responder runs; an injected custom responder is
/// never stamped with it. It is not a verified service receipt.
fn probe_responder_id(factory: &ModelFactory) -> String {
    let spec = factory.roles().get(&Role::Task);
    let model = spec.map_or_else(String::new, |spec| spec.model.clone());
    let expected_served_model = spec.and_then(|spec| spec.expected_served_model.clone());
    let temperature = spec.and_then(|spec| spec.temperature);
    let max_tokens = spec.and_then(|spec| spec.max_tokens);
    let endpoint = spec
        .and_then(|spec| spec.endpoint.as_ref())
        .or_else(|| factory.options().endpoint());
    let api_base = endpoint.map(|endpoint| endpoint.api_base().to_owned());
    task_responder_id(
        &model,
        expected_served_model.as_deref(),
        temperature,
        max_tokens,
        api_base.as_deref(),
    )
}

/// Run lesion-validated probes with an injected or predictor-backed responder.
///
/// `responder_id` labels only the predictor-backed default responder. A
/// custom responder is never stamped with the configured task-route identity:
/// the report stays unlabelled, exactly like a reference `run_probes` call
/// without `responder_id`, so offline pooling refuses it.
fn run_probe_gate(
    probes: Option<&ProbeSet>,
    baseline: &str,
    candidate: &str,
    predictor: &dyn SkillPredictor,
    custom: Option<&mut dyn Responder>,
    responder_id: Option<&str>,
) -> Result<ProbeGateOutcome> {
    let Some(probes) = probes else {
        return Ok(ProbeGateOutcome::Done(None));
    };
    let mut default_responder = PredictorResponder::new(predictor);
    let outcome = match custom {
        Some(responder) => lesson_gate(Some(probes), baseline, candidate, responder),
        None => match responder_id {
            Some(responder_id) => lesson_gate_with_responder(
                Some(probes),
                baseline,
                candidate,
                &mut default_responder,
                responder_id,
            ),
            None => lesson_gate(Some(probes), baseline, candidate, &mut default_responder),
        },
    };
    match outcome {
        Ok(result) => Ok(ProbeGateOutcome::Done(result.map(Box::new))),
        Err(ProbeRunError::BudgetExhausted(_)) => Ok(ProbeGateOutcome::BudgetExhausted),
        Err(error) => Err(PipelineError::InvalidLessonProbes(error.to_string())),
    }
}

/// Render constraint results into the metrics list shape.
fn constraint_report(results: &[ConstraintResult]) -> Value {
    let entries = results
        .iter()
        .map(|result| {
            let mut entry = Map::new();
            entry.insert(
                "name".to_owned(),
                Value::String(result.constraint_name.to_owned()),
            );
            entry.insert("passed".to_owned(), Value::Bool(result.passed));
            entry.insert("message".to_owned(), Value::String(result.message.clone()));
            Value::Object(entry)
        })
        .collect();
    Value::Array(entries)
}

/// Paired holdout statistics computed from per-unit means.
struct HoldoutStats {
    baseline_scores: Vec<f64>,
    evolved_scores: Vec<f64>,
    first_arm: Vec<u8>,
    baseline_units: Vec<f64>,
    evolved_units: Vec<f64>,
    avg_baseline: f64,
    avg_evolved: f64,
    improvement: f64,
    p_value: f64,
    significant: bool,
    judge_unit_ratios: Option<(Vec<String>, Vec<String>)>,
    heuristic_unit_ratios: Option<(Vec<String>, Vec<String>)>,
    heuristic_exact_max_n: Option<usize>,
    heuristic_histogram: Option<HeuristicHistogram>,
}

/// Bounds and usage of the bounded keyword tail count.
struct HeuristicHistogram {
    max_n: usize,
    max_states: usize,
    used: bool,
}

/// Compute unit means, paired p-value, and significance verdict.
///
/// Every metric keeps exact unit means: judge composites and keyword ratios
/// arrive as exact rationals, and literal float scores convert exactly like
/// the reference means.
fn compute_stats(
    prepared: &PreparedRun,
    units: &[HoldoutUnit],
    scored: &ScoredHoldout,
    baseline: &[Fraction],
    evolved: &[Fraction],
) -> Result<HoldoutStats> {
    if units.len() > MAX_DATASET_EXAMPLES {
        return Err(PipelineError::Value(format!(
            "dataset exceeds maximum of {MAX_DATASET_EXAMPLES} examples"
        )));
    }
    compute_exact_stats(prepared, units, scored, baseline, evolved)
}

/// Resolve the exact per-row scores shared by protection and paired statistics.
fn exact_row_scores(scored: &ScoredHoldout) -> Result<(Vec<Fraction>, Vec<Fraction>)> {
    match (&scored.baseline_exact_scores, &scored.evolved_exact_scores) {
        (Some(baseline), Some(evolved)) => Ok((baseline.clone(), evolved.clone())),
        (None, None) => Ok((
            float_fractions(&scored.baseline_scores)?,
            float_fractions(&scored.evolved_scores)?,
        )),
        _ => Err(PipelineError::Value(
            "holdout score representations must match".to_owned(),
        )),
    }
}

/// Convert holdout float scores to their exact rational values.
///
/// Every score reaching this point is finite, so the conversion mirrors the
/// reference `Fraction(float)` exactly.
fn float_fractions(scores: &[f64]) -> Result<Vec<Fraction>> {
    scores
        .iter()
        .map(|score| {
            BigRational::from_float(*score)
                .map(Fraction::from_ratio)
                .ok_or_else(|| PipelineError::Value("holdout scores must be finite".to_owned()))
        })
        .collect()
}

/// Compute holdout statistics without converting exact scores to floats.
fn compute_exact_stats(
    prepared: &PreparedRun,
    units: &[HoldoutUnit],
    scored: &ScoredHoldout,
    baseline: &[Fraction],
    evolved: &[Fraction],
) -> Result<HoldoutStats> {
    let baseline_exact = exact_unit_means(units, baseline)?;
    let evolved_exact = exact_unit_means(units, evolved)?;
    let avg_baseline_exact = Fraction::mean(&baseline_exact)
        .ok_or_else(|| PipelineError::Value("cannot average an empty score list".to_owned()))?;
    let avg_evolved_exact = Fraction::mean(&evolved_exact)
        .ok_or_else(|| PipelineError::Value("cannot average an empty score list".to_owned()))?;
    let improvement_exact = avg_evolved_exact.subtract(&avg_baseline_exact);
    let baseline_ratios: Vec<_> = baseline_exact
        .iter()
        .map(Fraction::ratio)
        .cloned()
        .collect();
    let evolved_ratios: Vec<_> = evolved_exact.iter().map(Fraction::ratio).cloned().collect();
    let heuristic = prepared.options.metric == MetricKind::Heuristic;
    let (p_value, heuristic_histogram) = if heuristic {
        // Use the full bounded meet-in-the-middle range for keyword scores.
        // Above 24, requesting enumeration would trigger an exponential walk.
        let tail = keyword_tail(
            &baseline_exact,
            &evolved_exact,
            KEYWORD_TAIL_MAX_N,
            KEYWORD_TAIL_MAX_STATES,
        );
        let histogram = HeuristicHistogram {
            max_n: KEYWORD_TAIL_MAX_N,
            max_states: KEYWORD_TAIL_MAX_STATES,
            used: tail.is_some(),
        };
        let options = PairedPermutationOptions {
            exact_max_n: HEURISTIC_EXACT_MAX_N,
            ..permutation_options(prepared)?
        };
        let p_value = match tail {
            Some(tail) => tail,
            None => paired_permutation_pvalue_exact(&baseline_ratios, &evolved_ratios, options)?,
        };
        (p_value, Some(histogram))
    } else {
        (
            paired_permutation_pvalue_exact(
                &baseline_ratios,
                &evolved_ratios,
                permutation_options(prepared)?,
            )?,
            None,
        )
    };
    let p_value = ensure_finite(p_value, "p_value")?;
    let significant =
        improvement_exact > Fraction::zero() && p_value < prepared.config.significance_alpha;
    let baseline_units = exact_float_slice(&baseline_exact, "baseline_unit_scores")?;
    let evolved_units = exact_float_slice(&evolved_exact, "evolved_unit_scores")?;
    let judge_unit_ratios = (prepared.options.metric == MetricKind::Judge).then(|| {
        (
            baseline_exact.iter().map(ToString::to_string).collect(),
            evolved_exact.iter().map(ToString::to_string).collect(),
        )
    });
    let heuristic_unit_ratios = heuristic.then(|| {
        (
            baseline_exact.iter().map(ToString::to_string).collect(),
            evolved_exact.iter().map(ToString::to_string).collect(),
        )
    });
    Ok(HoldoutStats {
        baseline_scores: scored.baseline_scores.clone(),
        evolved_scores: scored.evolved_scores.clone(),
        first_arm: scored.first_arm.clone(),
        baseline_units,
        evolved_units,
        avg_baseline: exact_float(&avg_baseline_exact, "baseline_score")?,
        avg_evolved: exact_float(&avg_evolved_exact, "evolved_score")?,
        improvement: exact_float(&improvement_exact, "improvement")?,
        p_value,
        significant,
        judge_unit_ratios,
        heuristic_unit_ratios,
        heuristic_exact_max_n: heuristic.then_some(HEURISTIC_EXACT_MAX_N),
        heuristic_histogram,
    })
}

/// Convert an exact score only after all comparisons and paired testing.
fn exact_float(value: &Fraction, label: &str) -> Result<f64> {
    let rendered = value
        .to_f64()
        .ok_or_else(|| PipelineError::Value(format!("{label} must be finite")))?;
    ensure_finite(rendered, label)
}

/// Convert exact unit scores to their reporting representation.
fn exact_float_slice(values: &[Fraction], label: &str) -> Result<Vec<f64>> {
    values
        .iter()
        .map(|value| exact_float(value, label))
        .collect()
}

/// Resolve the paired-test options for one run.
fn permutation_options(prepared: &PreparedRun) -> Result<PairedPermutationOptions> {
    Ok(PairedPermutationOptions {
        seed: seed_i64(prepared.config.seed)?,
        ..PairedPermutationOptions::default()
    })
}

/// Map a significant gain to a quality, proxy, or protected-veto verdict.
fn verdict_status(metric: MetricKind, significant: bool, vetoed: bool) -> RunStatus {
    if !significant {
        return RunStatus::NotImproved;
    }
    if vetoed {
        return RunStatus::ProtectedVeto;
    }
    if metric == MetricKind::Heuristic {
        RunStatus::ProxyGain
    } else {
        RunStatus::Improved
    }
}

/// Write `evolved_full` over the source skill while it still is the baseline.
///
/// The source check and the atomic write are adjacent, so no pipeline work runs
/// between them. Returns `false` without writing when the source changed.
fn apply_if_unchanged(prepared: &PreparedRun, evolved_full: &str) -> Result<bool> {
    if source_changed(prepared)? {
        return Ok(false);
    }
    fsutil::write_atomic(&prepared.skill_path, evolved_full.as_bytes())?;
    Ok(true)
}

/// Report whether the skill file still holds the baseline this run loaded.
///
/// Both the text and the file identity must match: an in-place edit changes
/// the text, and a replacement changes the identity.
fn source_changed(prepared: &PreparedRun) -> Result<bool> {
    let (current, identity) =
        fsutil::read_bounded_utf8_with_identity(&prepared.skill_path, MAX_SKILL_FILE_BYTES)?;
    Ok(current != prepared.baseline_full || !identity.same_as(prepared.skill_identity))
}

/// Build the metrics fields recorded for a verified holdout comparison.
fn success_extras(
    constraints: &[ConstraintResult],
    stats: &HoldoutStats,
) -> Result<Map<String, Value>> {
    let mut extras = Map::new();
    extras.insert("constraints_passed".to_owned(), Value::Bool(true));
    extras.insert("constraints".to_owned(), constraint_report(constraints));
    extras.insert(
        "baseline_score".to_owned(),
        json_f64(stats.avg_baseline, "baseline_score")?,
    );
    extras.insert(
        "evolved_score".to_owned(),
        json_f64(stats.avg_evolved, "evolved_score")?,
    );
    extras.insert(
        "improvement".to_owned(),
        json_f64(stats.improvement, "improvement")?,
    );
    extras.insert("p_value".to_owned(), json_f64(stats.p_value, "p_value")?);
    extras.insert(
        "holdout_units".to_owned(),
        json_count(stats.baseline_units.len())?,
    );
    extras.insert(
        "holdout_first_arm".to_owned(),
        Value::Array(
            stats
                .first_arm
                .iter()
                .map(|arm| Value::from(u64::from(*arm)))
                .collect(),
        ),
    );
    extras.insert(
        "baseline_unit_scores".to_owned(),
        float_array(&stats.baseline_units, "baseline_unit_scores")?,
    );
    extras.insert(
        "evolved_unit_scores".to_owned(),
        float_array(&stats.evolved_units, "evolved_unit_scores")?,
    );
    extras.insert(
        "baseline_scores".to_owned(),
        float_array(&stats.baseline_scores, "baseline_scores")?,
    );
    extras.insert(
        "evolved_scores".to_owned(),
        float_array(&stats.evolved_scores, "evolved_scores")?,
    );
    if let Some((baseline, evolved)) = &stats.judge_unit_ratios {
        extras.insert(
            "judge_unit_ratios".to_owned(),
            Value::Object(value_map([
                (
                    "baseline",
                    Value::Array(baseline.iter().cloned().map(Value::String).collect()),
                ),
                (
                    "evolved",
                    Value::Array(evolved.iter().cloned().map(Value::String).collect()),
                ),
            ])),
        );
    }
    if let Some(max_n) = stats.heuristic_exact_max_n {
        extras.insert("heuristic_exact_max_n".to_owned(), json_count(max_n)?);
    }
    if let Some(histogram) = &stats.heuristic_histogram {
        extras.insert(
            "heuristic_histogram".to_owned(),
            Value::Object(value_map([
                ("max_n", Value::from(histogram.max_n)),
                ("max_states", Value::from(histogram.max_states)),
                ("used", Value::Bool(histogram.used)),
            ])),
        );
    }
    if let Some((baseline, evolved)) = &stats.heuristic_unit_ratios {
        extras.insert(
            "heuristic_unit_ratios".to_owned(),
            Value::Object(value_map([
                (
                    "baseline",
                    Value::Array(baseline.iter().cloned().map(Value::String).collect()),
                ),
                (
                    "evolved",
                    Value::Array(evolved.iter().cloned().map(Value::String).collect()),
                ),
            ])),
        );
    }
    Ok(extras)
}

/// Convert a finite float slice into a JSON array.
fn float_array(values: &[f64], label: &str) -> Result<Value> {
    let mut items = Vec::with_capacity(values.len());
    for value in values {
        items.push(json_f64(*value, label)?);
    }
    Ok(Value::Array(items))
}

/// Build a metrics map from a fixed list of entries.
fn value_map<const N: usize>(entries: [(&str, Value); N]) -> Map<String, Value> {
    let mut map = Map::new();
    for (key, value) in entries {
        map.insert(key.to_owned(), value);
    }
    map
}

/// Insert the null score fields used when no holdout verdict exists.
fn insert_null_scores(map: &mut Map<String, Value>) {
    for key in ["baseline_score", "evolved_score", "improvement", "p_value"] {
        map.insert(key.to_owned(), Value::Null);
    }
}

/// Build the minimal result used for dry runs and skipped datasets.
fn status_only_result(status: RunStatus, skill_path: &Path) -> EvolveResult {
    let mut metrics = Map::new();
    metrics.insert(
        "status".to_owned(),
        Value::String(status.as_str().to_owned()),
    );
    metrics.insert(
        "skill_path".to_owned(),
        Value::String(path_string(skill_path)),
    );
    EvolveResult {
        status,
        skill_path: skill_path.to_path_buf(),
        output_dir: None,
        metrics,
    }
}

/// Render a path lossily for metrics documents.
fn path_string(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// Reject non-finite numbers and excessive nesting before writing metrics.
fn validate_metric_numbers(value: &Value, depth: usize) -> Result<()> {
    if depth > 128 {
        return Err(PipelineError::Value(
            "metrics nesting exceeds limit".to_owned(),
        ));
    }
    match value {
        Value::Number(number) => {
            if let Some(parsed) = number.as_f64()
                && !parsed.is_finite()
            {
                return Err(PipelineError::Value(
                    "non-finite number in metrics".to_owned(),
                ));
            }
        }
        Value::Array(items) => {
            let next = depth
                .checked_add(1)
                .ok_or_else(|| PipelineError::Value("metrics depth overflow".to_owned()))?;
            for item in items {
                validate_metric_numbers(item, next)?;
            }
        }
        Value::Object(map) => {
            let next = depth
                .checked_add(1)
                .ok_or_else(|| PipelineError::Value("metrics depth overflow".to_owned()))?;
            for item in map.values() {
                validate_metric_numbers(item, next)?;
            }
        }
        Value::Null | Value::Bool(_) | Value::String(_) => {}
    }
    Ok(())
}
