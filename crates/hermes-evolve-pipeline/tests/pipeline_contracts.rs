//! Integration tests for the end-to-end evolution pipeline contracts.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::items_after_statements,
    clippy::unreadable_literal
)]

use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

#[cfg(unix)]
use std::os::unix::fs::symlink;

use hermes_evolve_core::config::EvolutionConfig;
use hermes_evolve_core::digest::sha256_str;
use hermes_evolve_core::pyrand::PyRandom;
use hermes_evolve_dataset::types::{DatasetSplit, EvalExample};
use hermes_evolve_gates::{
    Fraction, GatesError, GoldExample, JudgeRequest, JudgeResult, Prediction, RubricJudge,
    make_skill_metric_holdout,
};
use hermes_evolve_ingest::external_importers::{
    ClaudeCodeImporter, CopilotImporter, HermesSessionImporter, Importers, RelevanceJudge,
    ScoringRequest,
};
use hermes_evolve_lm::LmError;
use hermes_evolve_lm::budget::CallBudget;
use hermes_evolve_lm::roles::{EvolutionSpec, FactoryOptions, ModelFactory, Role, RoleSpec};
use hermes_evolve_optimize::lesson_probes::{
    ResponderError, SIDECAR_NAME, load_probes, pool_repeats, run_probes_with_identity,
    task_responder_id,
};
use hermes_evolve_optimize::skill_module::{SkillPredictor, split_frontmatter};
use hermes_evolve_pipeline::dataset::{
    DatasetProvenance, DatasetProvider, DatasetRequest, GoldenDatasetProvider, HoldoutUnit,
    RawDatasetProvider, SessionDatasetProvider, SyntheticDatasetProvider, exact_unit_means,
};
use hermes_evolve_pipeline::diff::unified_diff;
use hermes_evolve_pipeline::fsutil;
use hermes_evolve_pipeline::keyword_tail::keyword_tail;
use hermes_evolve_pipeline::mock::{
    OptimizeSummary, ScriptedJudge, ScriptedPredictor, StaticDatasetProvider, StaticOptimizer,
    StaticSyntheticGenerator, StaticTestGate, judge_result,
};
use hermes_evolve_pipeline::optimizer::{OptimizeRequest, SkillOptimizer};
use hermes_evolve_pipeline::options::{EvalSource, MetricKind, PipelineOptions};
use hermes_evolve_pipeline::pipeline::{PipelineDependencies, RunStatus, evolve, status_exit_code};
use hermes_evolve_pipeline::protected_holdout::{dataset_digest, row_ref};
use hermes_evolve_pipeline::{
    EXIT_BUDGET, EXIT_ERROR, EXIT_NO_IMPROVEMENT, EXIT_OK, EXIT_SKIPPED, MAX_FIELD_CHARS,
    PipelineError,
};
use hermes_evolve_report::library::inspect_run;
use hermes_evolve_stats::permutation::{PairedPermutationOptions, paired_permutation_pvalue_exact};
use num_bigint::BigInt;
use num_rational::BigRational;
use serde_json::{Value, json};
use tempfile::tempdir;

const TIMESTAMP: &str = "20260101_000000_000000";
const RUBRIC: &str = "state final answer checklist ready";
const GOOD_OUTPUT: &str = "state final answer checklist ready";
const BASELINE_BODY: &str =
    "# Checklist\n\nFollow the checklist and report the final value.\n\n```bash\necho ready\n```";
const EVOLVED_BODY: &str =
    "# Checklist\n\nFollow the checklist and state the final answer.\n\n```bash\necho ready\n```";
const LESSON_BASELINE_BODY: &str = "# Operations\n\nRun the command `echo check` and confirm the exit code before continuing.\n\nAlways take a backup before running migrations in production.\n\nReview the output carefully and record what changed.";
const LESSON_CANDIDATE_BODY: &str = "# Operations\n\nRun the command `echo check` and confirm the exit code before continuing.\n\nReview the output carefully and record what changed.";
const LESSON_EDITED_BODY: &str = "# Operations\n\nRun the command `echo check` and confirm the exit code before continuing.\n\nAlways take a backup before running migrations in production.\n\nReview the output carefully and record every change.";

/// Render a minimal valid skill document.
fn skill_doc(name: &str, body: &str) -> String {
    format!("---\nname: {name}\ndescription: A small test skill\n---\n\n{body}\n")
}

/// Write a skill under `<root>/skills/<name>/SKILL.md`.
fn write_skill(root: &Path, name: &str, body: &str) -> PathBuf {
    let directory = root.join("skills").join(name);
    fs::create_dir_all(&directory).unwrap();
    let path = directory.join("SKILL.md");
    fs::write(&path, skill_doc(name, body)).unwrap();
    path
}

/// Build options for a live heuristic run against a temporary tree.
fn base_options(skill_path: &Path, root: &Path) -> PipelineOptions {
    let mut options = PipelineOptions::new(skill_path.to_string_lossy().into_owned());
    options.eval_source = EvalSource::Synthetic;
    options.metric = MetricKind::Heuristic;
    "openai/reflection".clone_into(&mut options.optimizer_model);
    "openai/task".clone_into(&mut options.eval_model);
    options.output_dir = Some(root.join("out"));
    options.hermes_repo = Some(root.to_path_buf());
    options.lesson_probes = false;
    options.config = EvolutionConfig {
        hermes_agent_path: Some(root.to_path_buf()),
        ..Default::default()
    };
    options
}

/// Build one heuristic evaluation row with a unique task.
fn heuristic_row(index: usize) -> EvalExample {
    EvalExample::new(format!("heuristic{index}"), RUBRIC)
}

/// Build heuristic rows over an index range.
fn heuristic_rows(range: Range<usize>) -> Vec<EvalExample> {
    range.map(heuristic_row).collect()
}

/// Build one exact-answer evaluation row with a unique task.
fn exact_row(index: usize) -> EvalExample {
    EvalExample::new(format!("tasktoken{index}"), format!("exact:{index}"))
}

/// Build a pre-split dataset with two train rows, one val row, and eight holdout rows.
fn heuristic_split(holdout: Vec<EvalExample>) -> DatasetSplit {
    DatasetSplit {
        train: heuristic_rows(0..2),
        val: heuristic_rows(2..3),
        holdout,
    }
}

/// Build a predictor that answers exact rows only for the evolved body.
fn exact_predictor() -> ScriptedPredictor {
    let mut predictor = ScriptedPredictor::new().with_fallback("unknown");
    for index in 3..11 {
        predictor =
            predictor.with_response(EVOLVED_BODY, format!("tasktoken{index}"), index.to_string());
    }
    predictor
}

/// Build a predictor that improves heuristic outputs only for the evolved body.
fn heuristic_predictor(holdout: &[EvalExample]) -> ScriptedPredictor {
    let mut predictor = ScriptedPredictor::new().with_fallback("nothing relevant");
    for row in holdout {
        predictor = predictor.with_response(EVOLVED_BODY, row.task_input.as_str(), GOOD_OUTPUT);
    }
    predictor
}

/// Build an exact whole-number fraction.
fn whole_fraction(value: i64) -> Fraction {
    Fraction::from_ratio(BigRational::from_integer(BigInt::from(value)))
}

/// Convert exact fractions to the rational inputs of the paired test.
fn test_ratios(values: &[Fraction]) -> Vec<BigRational> {
    values.iter().map(|value| value.ratio().clone()).collect()
}

/// Render a JSON array holding one repeated ratio string.
fn ratio_array(value: &str, count: usize) -> Value {
    Value::Array(vec![Value::String(value.to_owned()); count])
}

/// Render the keyword output covering `hits` rubric words.
fn keyword_hits(words: &[&str], hits: i64) -> String {
    let hits = usize::try_from(hits.max(0)).unwrap();
    if hits == 0 {
        "none".to_owned()
    } else {
        words[..hits].join(" ")
    }
}

/// Encode examples as JSONL rows.
fn write_jsonl_file(path: &Path, examples: &[EvalExample]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let mut text = String::new();
    for example in examples {
        let row = json!({
            "task_input": example.task_input.as_str(),
            "expected_behavior": example.expected_behavior.as_str(),
        });
        text.push_str(&row.to_string());
        text.push('\n');
    }
    fs::write(path, text).unwrap();
}

/// Write a pre-split golden dataset directory.
fn write_golden_dir(root: &Path) -> (PathBuf, DatasetSplit) {
    let directory = root.join("golden-data");
    let train: Vec<EvalExample> = (0..2).map(exact_row).collect();
    let val: Vec<EvalExample> = (2..3).map(exact_row).collect();
    let holdout: Vec<EvalExample> = (3..11).map(exact_row).collect();
    write_jsonl_file(&directory.join("train.jsonl"), &train);
    write_jsonl_file(&directory.join("val.jsonl"), &val);
    write_jsonl_file(&directory.join("holdout.jsonl"), &holdout);
    let dataset = DatasetSplit {
        train,
        val,
        holdout,
    };
    (directory, dataset)
}

/// Build a model factory with a shared call budget.
fn budgeted_factory(max_calls: u64) -> ModelFactory {
    let spec = EvolutionSpec::new("openai/reflection", "openai/task");
    let options =
        FactoryOptions::new().with_budget(CallBudget::new(Some(max_calls), None).unwrap());
    ModelFactory::evolution(&spec, options).unwrap()
}

/// Build an unbounded model factory.
fn unbounded_factory() -> ModelFactory {
    let spec = EvolutionSpec::new("openai/reflection", "openai/task");
    ModelFactory::evolution(&spec, FactoryOptions::new()).unwrap()
}

/// Find parsed metrics JSON in one skill run directory.
fn read_metrics(output_dir: &Path, slug: &str, timestamp: &str) -> Value {
    let text =
        fs::read_to_string(output_dir.join(slug).join(timestamp).join("metrics.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

/// Check that a directory contains no temporary artifact files.
fn assert_no_temp_files(directory: &Path) {
    for entry in fs::read_dir(directory).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(!name.starts_with('.'), "leftover temp file: {name}");
    }
}

/// Dataset provider that always reports budget exhaustion.
struct BudgetDatasetProvider;

impl DatasetProvider for BudgetDatasetProvider {
    fn load(&self, _request: &DatasetRequest<'_>) -> hermes_evolve_pipeline::Result<DatasetSplit> {
        Err(PipelineError::BudgetExhausted("spent".to_owned()))
    }
}

/// Dataset provider that records and returns a generic endpoint failure.
struct EndpointErrorDatasetProvider {
    budget: CallBudget,
}

impl DatasetProvider for EndpointErrorDatasetProvider {
    fn load(&self, _request: &DatasetRequest<'_>) -> hermes_evolve_pipeline::Result<DatasetSplit> {
        let error = LmError::HttpStatus {
            provider: "endpoint".to_owned(),
            status: 401,
        };
        self.budget.record_error("dataset", &error);
        Err(error.into())
    }
}

/// Dataset provider that records and returns a relevance-scoring failure.
struct RelevanceFailureDatasetProvider {
    budget: CallBudget,
}

impl DatasetProvider for RelevanceFailureDatasetProvider {
    fn load(&self, _request: &DatasetRequest<'_>) -> hermes_evolve_pipeline::Result<DatasetSplit> {
        self.budget
            .record_failure("relevance", "RelevanceScoreError");
        Err(PipelineError::dataset_model(
            "RelevanceScoreError",
            "Could not parse relevance scoring JSON",
        ))
    }
}

/// Check the common artifacts and null verdict fields for dataset failures.
fn assert_dataset_failure_artifacts(
    result: &hermes_evolve_pipeline::EvolveResult,
    original: &str,
    failure_type: &str,
) {
    assert_eq!(result.status, RunStatus::EvaluationFailed);
    assert_eq!(result.exit_code(), EXIT_ERROR);
    assert_eq!(result.metrics["failure_stage"], json!("dataset"));
    assert_eq!(result.metrics["failure_type"], json!(failure_type));
    assert_eq!(result.metrics["candidate_preserved"], json!(false));
    for key in ["baseline_score", "evolved_score", "improvement", "p_value"] {
        assert_eq!(result.metrics[key], Value::Null);
    }
    assert!(result.metrics["lm_budget"].is_object());
    let run_dir = result.output_dir.as_ref().unwrap();
    assert_eq!(
        fs::read_to_string(run_dir.join("baseline_skill.md")).unwrap(),
        original
    );
    assert!(!run_dir.join("evolved_skill.md").exists());
    let saved: Value =
        serde_json::from_str(&fs::read_to_string(run_dir.join("metrics.json")).unwrap()).unwrap();
    assert_eq!(saved, Value::Object(result.metrics.clone()));
}

/// Relevance judge that always declines every session candidate.
struct DecliningRelevanceJudge;

impl RelevanceJudge for DecliningRelevanceJudge {
    fn score(&self, _request: &ScoringRequest<'_>) -> std::result::Result<String, String> {
        Ok("{\"relevant\":false}".to_owned())
    }
}

/// Relevance judge that charges its budget when scoring JSON is unusable.
struct BudgetedRelevanceJudge {
    budget: CallBudget,
}

impl BudgetedRelevanceJudge {
    fn new() -> Self {
        Self {
            budget: CallBudget::unbounded(),
        }
    }
}

impl RelevanceJudge for BudgetedRelevanceJudge {
    fn score(&self, _request: &ScoringRequest<'_>) -> std::result::Result<String, String> {
        Ok("not a scoring object".to_owned())
    }

    fn records_budget_failures(&self) -> bool {
        true
    }

    fn record_budget_failure(&self, kind: &str, _message: &str) {
        self.budget.record_failure("judge", kind);
    }
}

/// Optimizer that charges the shared budget once before returning a body.
struct ChargingOptimizer {
    body: String,
    factory: ModelFactory,
}

impl SkillOptimizer for ChargingOptimizer {
    fn optimize(
        &mut self,
        _request: &mut OptimizeRequest<'_>,
    ) -> hermes_evolve_pipeline::Result<String> {
        self.factory
            .budget()
            .charge("reflection")
            .map_err(|error| PipelineError::Value(error.to_string()))?;
        Ok(self.body.clone())
    }
}

/// Optimizer that records a model failure and returns a candidate.
struct FailureRecordingOptimizer {
    body: String,
    factory: ModelFactory,
    role: &'static str,
    kind: &'static str,
}

impl SkillOptimizer for FailureRecordingOptimizer {
    fn optimize(
        &mut self,
        _request: &mut OptimizeRequest<'_>,
    ) -> hermes_evolve_pipeline::Result<String> {
        self.factory.budget().record_failure(self.role, self.kind);
        Ok(self.body.clone())
    }
}

/// Optimizer that discards a metric failure and returns an improved candidate.
struct SwallowedJudgeErrorOptimizer {
    body: String,
}

impl SkillOptimizer for SwallowedJudgeErrorOptimizer {
    fn optimize(
        &mut self,
        request: &mut OptimizeRequest<'_>,
    ) -> hermes_evolve_pipeline::Result<String> {
        let gold = hermes_evolve_gates::GoldExample::new("task", "rubric");
        let prediction = hermes_evolve_gates::Prediction::new("answer");
        assert!(request.metric.score(&gold, &prediction).is_err());
        Ok(self.body.clone())
    }
}

/// Optimizer that records an identity mismatch and tries a later role call.
struct IdentityFailureOptimizer {
    body: String,
    factory: ModelFactory,
    later_error: Option<LmError>,
}

impl SkillOptimizer for IdentityFailureOptimizer {
    fn optimize(
        &mut self,
        _request: &mut OptimizeRequest<'_>,
    ) -> hermes_evolve_pipeline::Result<String> {
        let mismatch = LmError::ModelIdentity {
            role: "relevance".to_owned(),
        };
        self.factory.budget().record_error("relevance", &mismatch);
        self.later_error = self.factory.budget().charge("reflection").err();
        Ok(self.body.clone())
    }
}

/// Optimizer that rewrites the source skill while running.
struct MutatingOptimizer {
    skill_path: PathBuf,
    replacement: String,
    body: String,
}

impl SkillOptimizer for MutatingOptimizer {
    fn optimize(
        &mut self,
        _request: &mut OptimizeRequest<'_>,
    ) -> hermes_evolve_pipeline::Result<String> {
        fs::write(&self.skill_path, &self.replacement).unwrap();
        Ok(self.body.clone())
    }
}

/// Predictor that charges the shared budget on every call.
struct BudgetPredictor {
    factory: ModelFactory,
    output: String,
}

impl SkillPredictor for BudgetPredictor {
    fn predict(
        &self,
        _skill_text: &str,
        _task_input: &str,
    ) -> std::result::Result<String, LmError> {
        self.factory.budget().charge("task")?;
        Ok(self.output.clone())
    }
}

/// Predictor that records a task failure during holdout scoring while answering well.
struct HoldoutFailurePredictor {
    factory: ModelFactory,
}

impl SkillPredictor for HoldoutFailurePredictor {
    fn predict(&self, skill_text: &str, _task_input: &str) -> std::result::Result<String, LmError> {
        if skill_text == EVOLVED_BODY {
            self.factory.budget().record_failure("task", "RuntimeError");
            Ok("final".to_owned())
        } else {
            Ok("draft".to_owned())
        }
    }
}

/// Predictor that fails the first holdout call with a scripted error class.
struct HoldoutErrorPredictor {
    error: LmError,
}

impl SkillPredictor for HoldoutErrorPredictor {
    fn predict(
        &self,
        _skill_text: &str,
        _task_input: &str,
    ) -> std::result::Result<String, LmError> {
        Err(self.error.clone())
    }
}

#[test]
fn dry_run_validates_without_dataset_or_optimizer_calls() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let options = PipelineOptions {
        dry_run: true,
        ..base_options(&skill, root)
    };
    let predictor = ScriptedPredictor::new();
    let dataset = BudgetDatasetProvider;
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::DryRun);
    assert_eq!(result.exit_code(), EXIT_OK);
    assert_eq!(result.output_dir, None);
    assert_eq!(optimizer.requests(), &[] as &[OptimizeSummary]);
    assert_eq!(predictor.calls(), [] as [(String, String); 0]);
    assert!(!root.join("out").exists());
    assert_eq!(
        result.metric("status"),
        Some(&Value::String("dry_run".to_owned()))
    );
    assert!(result.to_value().get("output_dir").is_none());
}

#[test]
fn skill_not_found_and_invalid_baseline_fail_preflight() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let predictor = ScriptedPredictor::new();
    let dataset = StaticDatasetProvider::new(DatasetSplit::default());
    let mut optimizer = StaticOptimizer::unchanged();

    let mut options = base_options(Path::new("missing-skill"), root);
    options.dry_run = true;
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(matches!(&error, PipelineError::SkillNotFound(_)));
    assert!(error.to_string().contains("not found"));

    let mut no_frontmatter = base_options(&root.join("plain.md"), root);
    no_frontmatter.dry_run = true;
    fs::write(root.join("plain.md"), "Just markdown body").unwrap();
    let error = evolve(
        &no_frontmatter,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(error.to_string().contains("Invalid baseline skill"));

    let header = "---\nname: manual\ndescription: docs\n---\n\n";
    let oversized = root.join("oversized.md");
    fs::write(&oversized, format!("{header}{}", "x".repeat(100_001))).unwrap();
    let mut options = base_options(&oversized, root);
    options.dry_run = true;
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(error.to_string().contains("Invalid baseline skill"));

    let nested = root.join("nested.md");
    fs::write(&nested, format!("{header}{header}copy")).unwrap();
    let mut options = base_options(&nested, root);
    options.dry_run = true;
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(error.to_string().contains("Invalid baseline skill"));
    assert_eq!(optimizer.requests(), &[] as &[OptimizeSummary]);
}

#[test]
fn flag_and_model_preflight_rejections() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let predictor = ScriptedPredictor::new();
    let dataset = StaticDatasetProvider::new(DatasetSplit::default());

    let mut options = base_options(&skill, root);
    options.iterations = 0;
    let mut optimizer = StaticOptimizer::unchanged();
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(error.to_string().contains("positive"));

    let mut options = base_options(&skill, root);
    options.dry_run = true;
    options.apply = true;
    options.metric = MetricKind::Heuristic;
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(error.to_string().contains("--apply requires judge"));

    let mut options = base_options(&skill, root);
    options.dry_run = true;
    options.metric = MetricKind::Exact;
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(error.to_string().contains("--eval-source golden"));

    let mut options = base_options(&skill, root);
    options.dry_run = true;
    options.score_saved_task = true;
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(error.to_string().contains("--score-saved-task requires"));

    let mut options = base_options(&skill, root);
    options.dry_run = true;
    options.claude_projects = true;
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(error.to_string().contains("--claude-projects requires"));

    let mut options = base_options(&skill, root);
    options.eval_source = EvalSource::SessionDb;
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(error.to_string().contains("--allow-session-data"));

    let mut options = base_options(&skill, root);
    options.run_tests = true;
    options.config.hermes_agent_path = None;
    options.hermes_repo = None;
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(error.to_string().contains("--run-tests needs"));

    let mut options = base_options(&skill, root);
    options.run_tests = true;
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(error.to_string().contains("candidate test gate"));
    assert!(!root.join("out").exists());
    assert_eq!(optimizer.requests(), &[] as &[OptimizeSummary]);
}

#[test]
fn model_preflight_rejections() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let predictor = ScriptedPredictor::new();
    let dataset = StaticDatasetProvider::new(DatasetSplit::default());
    let mut optimizer = StaticOptimizer::unchanged();

    let mut options = base_options(&skill, root);
    options.optimizer_model.clear();
    options.eval_model.clear();
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("--eval-model and --optimizer-model")
    );

    let mut options = base_options(&skill, root);
    options.dry_run = true;
    options.api_base = Some("http://api.example.com/v1".to_owned());
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(error.to_string().contains("loopback"));

    let mut options = base_options(&skill, root);
    options.dry_run = true;
    options.reflection_api_key_env = Some("UNSET".to_owned());
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(error.to_string().contains("needs --reflection-api-base"));

    let mut options = base_options(&skill, root);
    options.dry_run = true;
    options.api_key_env = Some("UNSET".to_owned());
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(error.to_string().contains("needs --api-base"));

    let mut options = base_options(&skill, root);
    options.dry_run = true;
    options.max_lm_calls = Some(0);
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(error.to_string().contains("positive"));
    assert_eq!(optimizer.requests(), &[] as &[OptimizeSummary]);
}

#[test]
fn invalid_lesson_sidecar_is_rejected_unless_disabled() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "operations", LESSON_BASELINE_BODY);
    let sidecar = skill.parent().unwrap().join(SIDECAR_NAME);
    fs::write(&sidecar, "{oops\n").unwrap();

    let mut options = base_options(&skill, root);
    options.dry_run = true;
    options.lesson_probes = true;
    let predictor = ScriptedPredictor::new();
    let dataset = StaticDatasetProvider::new(DatasetSplit::default());
    let mut optimizer = StaticOptimizer::unchanged();
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(error.to_string().contains("Invalid lesson probes"));
    assert!(matches!(&error, PipelineError::InvalidLessonProbes(_)));

    options.lesson_probes = false;
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::DryRun);
}

#[test]
fn golden_exact_run_improves_and_writes_artifacts() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let original = fs::read_to_string(&skill).unwrap();
    let (golden_dir, _) = write_golden_dir(root);
    let mut options = base_options(&skill, root);
    options.eval_source = EvalSource::Golden;
    options.metric = MetricKind::Exact;
    options.dataset_path = Some(golden_dir);
    let predictor = exact_predictor();
    let dataset = GoldenDatasetProvider;
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::Improved);
    assert_eq!(result.exit_code(), EXIT_OK);
    let run_dir = result.output_dir.clone().unwrap();
    assert_eq!(run_dir.file_name().unwrap().to_str(), Some(TIMESTAMP));
    let metrics = &result.metrics;
    assert_eq!(metrics["status"], Value::String("improved".to_owned()));
    assert!(
        metrics.get("holdout_failure").is_none(),
        "a complete holdout records no failure"
    );
    assert_eq!(metrics["baseline_score"], json!(0.0));
    assert_eq!(metrics["evolved_score"], json!(1.0));
    assert_eq!(metrics["improvement"], json!(1.0));
    assert_eq!(metrics["train_examples"], json!(2));
    assert_eq!(metrics["val_examples"], json!(1));
    assert_eq!(metrics["holdout_examples"], json!(8));
    assert_eq!(metrics["holdout_units"], json!(8));
    assert_eq!(
        metrics["baseline_scores"],
        Value::Array(vec![json!(0.0); 8])
    );
    assert_eq!(metrics["evolved_scores"], Value::Array(vec![json!(1.0); 8]));
    assert_eq!(
        metrics["baseline_sha256"],
        Value::String(sha256_str(BASELINE_BODY))
    );
    assert_eq!(
        metrics["evolved_sha256"],
        Value::String(sha256_str(EVOLVED_BODY))
    );
    let p_value = metrics["p_value"].as_f64().unwrap();
    assert!((p_value - 1.0 / 256.0).abs() < 1e-12);
    assert_eq!(metrics["constraints_passed"], Value::Bool(true));
    assert!(
        metrics["constraints"]
            .as_array()
            .unwrap()
            .iter()
            .all(|entry| { entry.get("passed") == Some(&Value::Bool(true)) })
    );

    let written = fs::read_to_string(run_dir.join("baseline_skill.md")).unwrap();
    assert_eq!(written, original);
    let evolved = fs::read_to_string(run_dir.join("evolved_skill.md")).unwrap();
    assert_eq!(evolved, skill_doc("addition", EVOLVED_BODY));
    let diff = fs::read_to_string(run_dir.join("skill.diff")).unwrap();
    assert!(diff.starts_with("--- baseline/SKILL.md\n+++ evolved/SKILL.md\n"));
    assert!(diff.contains("-Follow the checklist and report the final value."));
    assert!(diff.contains("+Follow the checklist and state the final answer."));
    let saved = read_metrics(&root.join("out"), "addition", TIMESTAMP);
    assert_eq!(saved, Value::Object(result.metrics.clone()));
    assert_no_temp_files(&run_dir);

    let info = inspect_run(&run_dir, false);
    assert_eq!(info.status, Value::String("improved".to_owned()));
    assert!(info.artifacts.baseline_skill_md);
    assert!(info.artifacts.evolved_skill_md);
    assert!(info.artifacts.skill_diff);
    assert_eq!(
        info.findings,
        [] as [String; 0],
        "findings: {:?}",
        info.findings
    );
    assert_eq!(optimizer.requests().len(), 1);
    assert_eq!(optimizer.requests()[0].baseline_body, BASELINE_BODY);
    assert_eq!(optimizer.requests()[0].iterations, 10);
    assert_eq!(optimizer.requests()[0].task_model, "openai/task");
    assert_eq!(
        optimizer.requests()[0].reflection_model,
        "openai/reflection"
    );
    assert_eq!(
        result.to_value().get("output_dir"),
        Some(&Value::String(run_dir.to_string_lossy().into_owned()))
    );
}

#[test]
fn holdout_first_arm_matches_seeded_unit_draws() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let holdout: Vec<EvalExample> = (0..8)
        .map(|index| {
            let mut row = EvalExample::new(format!("groupedtask{index}"), RUBRIC);
            row.group = format!("conversation-{}", index / 2);
            row
        })
        .collect();
    let dataset = DatasetSplit {
        train: heuristic_rows(0..2),
        val: heuristic_rows(2..3),
        holdout: holdout.clone(),
    };
    let mut options = base_options(&skill, root);
    options.metric = MetricKind::Heuristic;
    let predictor = heuristic_predictor(&holdout);
    let provider = StaticDatasetProvider::new(dataset);
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::NotImproved);
    assert_eq!(result.metrics["holdout_examples"], json!(8));
    assert_eq!(result.metrics["holdout_units"], json!(4));

    let mut rng = PyRandom::from_seed_str("holdout-order:0");
    let mut expected_bits = Vec::new();
    for _ in 0..4 {
        expected_bits.push(rng.getrandbits_u32(1).unwrap());
    }
    let expected_arm: Vec<u64> = (0..8)
        .map(|index| u64::from(expected_bits[index / 2]))
        .collect();
    assert_eq!(
        result.metrics["holdout_first_arm"],
        serde_json::to_value(&expected_arm).unwrap()
    );

    let calls = predictor.calls();
    assert_eq!(calls.len(), 16);
    for (index, row) in holdout.iter().enumerate() {
        let first = &calls[2 * index];
        let second = &calls[2 * index + 1];
        assert_eq!(first.1, row.task_input);
        assert_eq!(second.1, row.task_input);
        let expected_first = if expected_arm[index] == 0 {
            BASELINE_BODY
        } else {
            EVOLVED_BODY
        };
        let expected_second = if expected_arm[index] == 0 {
            EVOLVED_BODY
        } else {
            BASELINE_BODY
        };
        assert_eq!(first.0.as_str(), expected_first);
        assert_eq!(second.0.as_str(), expected_second);
    }
    assert!(result.metrics["p_value"].as_f64().unwrap() > 0.05);
}

#[test]
fn heuristic_gain_is_proxy_only() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let original = fs::read_to_string(&skill).unwrap();
    let holdout = heuristic_rows(3..11);
    let dataset = heuristic_split(holdout.clone());
    let mut options = base_options(&skill, root);
    options.metric = MetricKind::Heuristic;
    let predictor = heuristic_predictor(&holdout);
    let provider = StaticDatasetProvider::new(dataset);
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::ProxyGain);
    assert_eq!(result.exit_code(), EXIT_NO_IMPROVEMENT);
    assert_eq!(result.metrics["status"], json!("proxy_gain"));
    assert_eq!(
        result.metrics["baseline_scores"],
        Value::Array(vec![json!(0.3); 8])
    );
    let baseline_score = result.metrics["baseline_score"].as_f64().unwrap();
    assert!((baseline_score - 0.3).abs() < 1e-12);
    assert_eq!(result.metrics["evolved_score"], json!(1.0));
    assert_eq!(
        result.metrics["heuristic_unit_ratios"],
        json!({
            "baseline": ratio_array("3/10", 8),
            "evolved": ratio_array("1", 8),
        })
    );
    let p_value = result.metrics["p_value"].as_f64().unwrap();
    assert!((p_value - 1.0 / 256.0).abs() < 1e-12);
    assert_eq!(result.metrics["seed"], json!(0));
    let optimization_seconds = result.metrics["optimization_seconds"].as_f64().unwrap();
    let elapsed_seconds = result.metrics["elapsed_seconds"].as_f64().unwrap();
    assert!(optimization_seconds >= 0.0);
    assert!(elapsed_seconds >= optimization_seconds);
    assert_eq!(
        result.metrics["near_duplicate_pairs_by_split"],
        json!({"train/val": 0, "train/holdout": 0, "val/holdout": 0})
    );
    assert_eq!(fs::read_to_string(&skill).unwrap(), original);
}

#[test]
fn keyword_holdout_counts_equal_gains_as_ties() {
    let metric = make_skill_metric_holdout(None, None, None);
    let gold = GoldExample::new("task", "alpha bravo charlie");
    let scores: Vec<Fraction> = ["nothing", "alpha", "alpha bravo", "alpha bravo charlie"]
        .iter()
        .map(|text| {
            metric
                .holdout_score(&gold, &Prediction::new(*text))
                .unwrap()
        })
        .collect();
    assert_eq!(
        scores.iter().map(ToString::to_string).collect::<Vec<_>>(),
        ["3/10", "8/15", "23/30", "1"]
    );
    let ratios = test_ratios(&scores);
    for (last, expected_p) in [((2, 3), 4.0 / 64.0), ((0, 2), 3.0 / 64.0)] {
        let pairs = [(0, 1), (0, 2), (0, 2), (0, 2), (1, 0), last];
        let baseline: Vec<BigRational> = pairs.iter().map(|(a, _)| ratios[*a].clone()).collect();
        let candidate: Vec<BigRational> = pairs.iter().map(|(_, b)| ratios[*b].clone()).collect();
        let p_value = paired_permutation_pvalue_exact(
            &baseline,
            &candidate,
            PairedPermutationOptions::default(),
        )
        .unwrap();
        assert_eq!(p_value, expected_p);
    }
}

#[test]
fn grouped_binary_scores_keep_equal_thirds_tied() {
    // One loss and five gains. Any of three one-hit changes can be the loss
    // without changing the total; the all-positive pattern also qualifies.
    let pairs = [(0, 1), (0, 2), (0, 2), (0, 2), (1, 0), (2, 3)];
    let mut units = Vec::new();
    for unit in 0..pairs.len() {
        for _ in 0..3 {
            units.push(HoldoutUnit::Group(format!("unit-{unit}")));
        }
    }
    let arm_scores = |arm: usize| -> Vec<Fraction> {
        pairs
            .iter()
            .flat_map(|pair| {
                let value = if arm == 0 { pair.0 } else { pair.1 };
                (0..3).map(move |j| whole_fraction(i64::from(j < value)))
            })
            .collect()
    };
    let baseline = exact_unit_means(&units, &arm_scores(0)).unwrap();
    let evolved = exact_unit_means(&units, &arm_scores(1)).unwrap();
    assert_eq!(
        baseline.iter().map(ToString::to_string).collect::<Vec<_>>(),
        ["0", "0", "0", "0", "1/3", "2/3"]
    );
    assert_eq!(
        evolved.iter().map(ToString::to_string).collect::<Vec<_>>(),
        ["1/3", "2/3", "2/3", "2/3", "0", "1"]
    );
    let p_value = paired_permutation_pvalue_exact(
        &test_ratios(&baseline),
        &test_ratios(&evolved),
        PairedPermutationOptions::default(),
    )
    .unwrap();
    assert_eq!(p_value, 4.0 / 64.0);
}

#[test]
fn keyword_tail_respects_ties_complements_and_resource_bounds() {
    let count = |steps: &[i64], states: usize| {
        let baseline = vec![Fraction::zero(); steps.len()];
        let evolved: Vec<Fraction> = steps.iter().map(|step| whole_fraction(*step)).collect();
        keyword_tail(&baseline, &evolved, 512, states)
    };

    let mut ties = vec![1; 24];
    ties.push(-24);
    assert_eq!(count(&ties, 20_000), Some(16_777_217.0 / 33_554_432.0));
    let mut complement = vec![-1; 24];
    complement.push(25);
    assert_eq!(count(&complement, 20_000), Some(0.5));
    let mut bounded = vec![-1; 24];
    bounded.push(2);
    assert_eq!(count(&bounded, 20_000), Some(1.0 - 25.0 / 33_554_432.0));
    let mut states = vec![1; 24];
    states.push(-2);
    assert_eq!(count(&states, 2), None);
    let mut votes = vec![1; 512];
    votes.push(-2);
    assert_eq!(count(&votes, 20_000), None);
}

#[test]
fn mixed_keyword_holdout_counts_the_exact_tail() {
    let case_one: Vec<i64> = vec![
        -1, -1, -1, 1, 2, 3, 1, 2, 3, 2, -2, 2, -2, -1, 1, 1, -1, 1, 3, 1,
    ];
    let mut case_two: Vec<i64> = vec![-1; 8];
    case_two.extend([1; 16]);
    case_two.push(2);
    for (steps, expected, histogram) in [
        (case_one, 51_674.0 / 1_048_576.0, false),
        (case_two, 1_461_677.0 / 33_554_432.0, true),
    ] {
        let temp = tempdir().unwrap();
        let root = temp.path();
        let skill = write_skill(root, "labels", BASELINE_BODY);
        let rubric = "alpha bravo charlie";
        let words = ["alpha", "bravo", "charlie"];
        let mut rows: Vec<EvalExample> = (0..steps.len() + 4)
            .map(|index| EvalExample::new(format!("Case {index}"), rubric))
            .collect();
        let holdout: Vec<EvalExample> = rows.drain(0..steps.len()).collect();
        let train: Vec<EvalExample> = rows.drain(0..2).collect();
        let val = rows;
        let mut predictor = ScriptedPredictor::new().with_fallback("none");
        for (index, step) in steps.iter().enumerate() {
            let task = format!("Case {index}");
            predictor = predictor
                .with_response(BASELINE_BODY, task.clone(), keyword_hits(&words, -*step))
                .with_response(EVOLVED_BODY, task.clone(), keyword_hits(&words, *step));
        }
        let provider = StaticDatasetProvider::new(DatasetSplit {
            train,
            val,
            holdout,
        });
        let mut options = base_options(&skill, root);
        options.metric = MetricKind::Heuristic;
        let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
        let result = evolve(
            &options,
            PipelineDependencies::new(&predictor, &provider, &mut optimizer)
                .with_timestamp(TIMESTAMP),
        )
        .unwrap();
        assert_eq!(result.status, RunStatus::ProxyGain);
        assert_eq!(result.exit_code(), EXIT_NO_IMPROVEMENT);
        assert_eq!(result.metrics["status"], json!("proxy_gain"));
        let p_value = result.metrics["p_value"].as_f64().unwrap();
        assert_eq!(p_value, expected);
        assert_eq!(
            result.metrics["heuristic_histogram"]["used"],
            json!(histogram)
        );
        assert_eq!(result.metrics["heuristic_histogram"]["max_n"], json!(512));
        assert_eq!(
            result.metrics["heuristic_histogram"]["max_states"],
            json!(20_000)
        );
        assert_eq!(result.metrics["heuristic_exact_max_n"], json!(24));
    }
}

#[test]
fn not_improved_when_candidate_scores_do_not_beat_baseline() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let holdout = heuristic_rows(3..11);
    let dataset = heuristic_split(holdout);
    let mut options = base_options(&skill, root);
    options.metric = MetricKind::Heuristic;
    let predictor = ScriptedPredictor::new().with_fallback(GOOD_OUTPUT);
    let provider = StaticDatasetProvider::new(dataset);
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::NotImproved);
    assert_eq!(result.exit_code(), EXIT_NO_IMPROVEMENT);
    assert_eq!(result.metrics["improvement"], json!(0.0));
    assert_eq!(result.metrics["p_value"], json!(1.0));
    assert_eq!(result.metrics["constraints_passed"], Value::Bool(true));
}

#[test]
fn no_change_skips_constraints_and_holdout() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let holdout = heuristic_rows(3..11);
    let dataset = heuristic_split(holdout.clone());
    let options = base_options(&skill, root);
    let predictor = heuristic_predictor(&holdout);
    let provider = StaticDatasetProvider::new(dataset);
    let mut optimizer = StaticOptimizer::unchanged();
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::NoChange);
    assert_eq!(result.exit_code(), EXIT_NO_IMPROVEMENT);
    assert_eq!(result.metrics["constraints_passed"], Value::Null);
    assert!(result.metric("constraints").is_none());
    assert_eq!(result.metrics["status"], json!("no_change"));
    assert_eq!(predictor.calls(), [] as [(String, String); 0]);
    let run_dir = result.output_dir.unwrap();
    assert_eq!(fs::read_to_string(run_dir.join("skill.diff")).unwrap(), "");
    assert_eq!(
        fs::read_to_string(run_dir.join("evolved_skill.md")).unwrap(),
        skill_doc("addition", BASELINE_BODY)
    );
}

#[test]
fn constraints_failed_when_candidate_loses_code_spans() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let holdout = heuristic_rows(3..11);
    let dataset = heuristic_split(holdout.clone());
    let options = base_options(&skill, root);
    let predictor = heuristic_predictor(&holdout);
    let provider = StaticDatasetProvider::new(dataset);
    let mut optimizer =
        StaticOptimizer::new("# Checklist\n\nFollow the checklist and state the final answer.");
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::ConstraintsFailed);
    assert_eq!(result.exit_code(), EXIT_NO_IMPROVEMENT);
    assert_eq!(result.metrics["constraints_passed"], Value::Bool(false));
    let constraints = result.metrics["constraints"].as_array().unwrap();
    assert!(constraints.iter().any(|entry| {
        entry.get("name") == Some(&json!("content_retention"))
            && entry.get("passed") == Some(&Value::Bool(false))
    }));
    assert!(result.metric("baseline_score").is_none());
    assert_eq!(predictor.calls(), [] as [(String, String); 0]);
}

/// Write a valid probe sidecar anchoring the lesson paragraph in the baseline.
fn write_lesson_sidecar(skill: &Path) {
    let header = json!({"lesson_probes": {"version": 1, "samples": 2, "max_model_calls": 6}});
    let probe = json!({
        "lesson_id": "backup",
        "anchor": "Always take a backup",
        "scenario": "Should migrations run now?",
        "must_include": ["backup"],
    });
    let sidecar = skill.parent().unwrap().join(SIDECAR_NAME);
    fs::write(sidecar, format!("{header}\n{probe}\n")).unwrap();
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockedLesson {
    Regression,
    Inconclusive,
    Error,
    Invalid,
}

/// Run the lesson-deleting candidate through the probe gate for one verdict.
///
/// An `Invalid` verdict injects a probe set whose recorded prior body cannot be
/// recreated, mirroring a sidecar-level failure after preflight.
fn evolve_with_blocked_lesson(
    verdict: BlockedLesson,
) -> (
    tempfile::TempDir,
    hermes_evolve_pipeline::EvolveResult,
    Vec<(String, String)>,
) {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "operations", LESSON_BASELINE_BODY);
    write_lesson_sidecar(&skill);
    let holdout = heuristic_rows(3..11);
    let dataset = heuristic_split(holdout.clone());
    let mut options = base_options(&skill, root);
    options.lesson_probes = true;
    let predictor = heuristic_predictor(&holdout);
    let provider = StaticDatasetProvider::new(dataset);
    let mut optimizer = StaticOptimizer::new(LESSON_CANDIDATE_BODY);
    let mut responder = move |skill_text: &str, _scenario: &str| match verdict {
        BlockedLesson::Error => Err(ResponderError::with_message("ValueError", "no measurement")),
        BlockedLesson::Inconclusive => Ok(String::new()),
        BlockedLesson::Regression | BlockedLesson::Invalid => {
            if skill_text.contains("Always take a backup") {
                Ok("Keep a backup before migrations.".to_owned())
            } else {
                Ok("Proceed without extra steps.".to_owned())
            }
        }
    };
    let mut dependencies = PipelineDependencies::new(&predictor, &provider, &mut optimizer)
        .with_timestamp(TIMESTAMP)
        .with_probe_responder(&mut responder);
    if verdict == BlockedLesson::Invalid {
        let sidecar = skill.parent().unwrap().join(SIDECAR_NAME);
        let header = json!({"lesson_probes": {"version": 1, "samples": 2, "max_model_calls": 6}});
        let probe = json!({
            "lesson_id": "backup",
            "anchor": "Always take a backup",
            "scenario": "Should migrations run now?",
            "must_include": ["backup"],
            "prior_body_sha256": "0".repeat(64),
        });
        fs::write(&sidecar, format!("{header}\n{probe}\n")).unwrap();
        let probes = load_probes(&sidecar, None).unwrap().unwrap();
        dependencies = dependencies.with_probe_set(probes);
    }
    let result = evolve(&options, dependencies).unwrap();
    let calls = predictor.calls();
    (temp, result, calls)
}

#[test]
fn lesson_probe_regression_fails_constraints_and_writes_report() {
    let (_temp, result, calls) = evolve_with_blocked_lesson(BlockedLesson::Regression);
    assert_eq!(result.status, RunStatus::ConstraintsFailed);
    assert_eq!(result.exit_code(), EXIT_NO_IMPROVEMENT);
    let constraints = result.metrics["constraints"].as_array().unwrap();
    let probe_entry = constraints
        .iter()
        .find(|entry| entry.get("name") == Some(&json!("lesson_probes")))
        .unwrap();
    assert_eq!(probe_entry.get("passed"), Some(&Value::Bool(false)));
    assert!(
        probe_entry
            .get("message")
            .and_then(Value::as_str)
            .unwrap()
            .contains("backup")
    );
    let run_dir = result.output_dir.unwrap();
    let report: Value =
        serde_json::from_str(&fs::read_to_string(run_dir.join("lesson_probes.json")).unwrap())
            .unwrap();
    assert_eq!(report["passed"], Value::Bool(false));
    assert_eq!(report["verdict"], json!("regression"));
    assert_eq!(report["responder_calls"], json!(6));
    assert_ne!(fs::read_to_string(run_dir.join("skill.diff")).unwrap(), "");
    assert_eq!(calls, [] as [(String, String); 0]);
}

#[test]
fn custom_probe_responder_is_not_bound_to_the_task_route() {
    // The helper injects its responder with `with_probe_responder`.
    let (temp, result, calls) = evolve_with_blocked_lesson(BlockedLesson::Regression);
    assert_eq!(calls, [] as [(String, String); 0]);
    let run_dir = result.output_dir.unwrap();
    let custom_report: Value =
        serde_json::from_str(&fs::read_to_string(run_dir.join("lesson_probes.json")).unwrap())
            .unwrap();
    let mut custom_identity = custom_report["identity"].as_object().unwrap().clone();
    assert!(
        custom_identity.remove("responder").is_none(),
        "custom responder must not be stamped with a task-route identity"
    );

    let baseline_full = fs::read_to_string(run_dir.join("baseline_skill.md")).unwrap();
    let candidate_full = fs::read_to_string(run_dir.join("evolved_skill.md")).unwrap();
    let (_, baseline_body) = split_frontmatter(&baseline_full);
    let (_, candidate_body) = split_frontmatter(&candidate_full);
    let sidecar = temp
        .path()
        .join("skills")
        .join("operations")
        .join(SIDECAR_NAME);
    let probes = load_probes(&sidecar, Some(&baseline_body))
        .unwrap()
        .unwrap();
    let mut responder =
        |skill_text: &str, _scenario: &str| -> std::result::Result<String, ResponderError> {
            if skill_text.contains("Always take a backup") {
                Ok("Keep a backup before migrations.".to_owned())
            } else {
                Ok("Proceed without extra steps.".to_owned())
            }
        };
    let task_id = task_responder_id(
        "task-model",
        Some("served-model"),
        Some(0.0),
        Some(1024),
        Some("http://127.0.0.1:8080/v1"),
    );
    let task_report = run_probes_with_identity(
        &baseline_body,
        &candidate_body,
        &probes.probes,
        &mut responder,
        Some(probes.samples),
        Some(probes.max_model_calls),
        Some(probes.diagnose_dead),
        Some(task_id.as_str()),
    )
    .unwrap()
    .to_dict();
    let mut task_identity = task_report["identity"].as_object().unwrap().clone();
    assert_eq!(
        task_identity.remove("responder"),
        Some(Value::String(task_id))
    );
    assert_eq!(
        Value::Object(custom_identity),
        Value::Object(task_identity),
        "custom and task-route runs must share every identity field except responder"
    );
    for reports in [
        [custom_report.clone(), task_report.clone()],
        [task_report, custom_report.clone()],
    ] {
        let error = pool_repeats(&reports).unwrap_err();
        assert!(error.message.contains("responder"), "{}", error.message);
    }
    let error = pool_repeats(&[custom_report.clone(), custom_report]).unwrap_err();
    assert!(error.message.contains("responder"), "{}", error.message);
}

#[test]
fn lesson_probe_inconclusive_fails_constraints_and_writes_report() {
    let (_temp, result, calls) = evolve_with_blocked_lesson(BlockedLesson::Inconclusive);
    assert_eq!(result.status, RunStatus::ConstraintsFailed);
    assert_eq!(result.exit_code(), EXIT_NO_IMPROVEMENT);
    let constraints = result.metrics["constraints"].as_array().unwrap();
    let probe_entry = constraints
        .iter()
        .find(|entry| entry.get("name") == Some(&json!("lesson_probes")))
        .unwrap();
    assert_eq!(probe_entry.get("passed"), Some(&Value::Bool(false)));
    let run_dir = result.output_dir.unwrap();
    let report: Value =
        serde_json::from_str(&fs::read_to_string(run_dir.join("lesson_probes.json")).unwrap())
            .unwrap();
    assert_eq!(report["passed"], Value::Bool(false));
    assert_eq!(report["verdict"], json!("inconclusive"));
    assert_ne!(fs::read_to_string(run_dir.join("skill.diff")).unwrap(), "");
    assert_eq!(calls, [] as [(String, String); 0]);
}

#[test]
fn lesson_probe_unavailable_returns_evaluation_failed_without_a_regression() {
    let (temp, result, _calls) = evolve_with_blocked_lesson(BlockedLesson::Error);
    assert_eq!(result.status, RunStatus::EvaluationFailed);
    assert_eq!(result.exit_code(), EXIT_ERROR);
    assert_eq!(result.metrics["failure_stage"], json!("lesson_probes"));
    assert_eq!(result.metrics["failure_type"], json!("lesson_probe_error"));
    assert_eq!(result.metrics["constraints_passed"], Value::Null);
    assert_eq!(result.metrics["candidate_preserved"], Value::Bool(true));
    for key in ["baseline_score", "evolved_score", "improvement", "p_value"] {
        assert_eq!(result.metrics[key], Value::Null);
    }
    assert!(result.metric("constraints").is_none());
    let run_dir = result.output_dir.unwrap();
    let report: Value =
        serde_json::from_str(&fs::read_to_string(run_dir.join("lesson_probes.json")).unwrap())
            .unwrap();
    assert_eq!(report["verdict"], json!("error"));
    let saved: Value =
        serde_json::from_str(&fs::read_to_string(run_dir.join("metrics.json")).unwrap()).unwrap();
    assert_eq!(saved["failure_type"], json!("lesson_probe_error"));
    assert_eq!(saved["constraints_passed"], Value::Null);
    assert!(saved.get("constraints").is_none());
    let baseline = fs::read_to_string(temp.path().join("skills/operations/SKILL.md")).unwrap();
    assert_eq!(
        fs::read_to_string(run_dir.join("evolved_skill.md")).unwrap(),
        baseline
    );
    assert_eq!(fs::read_to_string(run_dir.join("skill.diff")).unwrap(), "");
    let candidate = fs::read_to_string(run_dir.join("evolved_candidate.md")).unwrap();
    assert_eq!(candidate, skill_doc("operations", LESSON_CANDIDATE_BODY));
    let candidate_diff = fs::read_to_string(run_dir.join("candidate.diff")).unwrap();
    assert!(candidate_diff.contains("Always take a backup"));
}

#[test]
fn lesson_probe_invalid_returns_evaluation_failed_without_a_regression() {
    let (temp, result, _calls) = evolve_with_blocked_lesson(BlockedLesson::Invalid);
    assert_eq!(result.status, RunStatus::EvaluationFailed);
    assert_eq!(result.exit_code(), EXIT_ERROR);
    assert_eq!(result.metrics["failure_stage"], json!("lesson_probes"));
    assert_eq!(
        result.metrics["failure_type"],
        json!("lesson_probe_invalid")
    );
    assert_eq!(result.metrics["constraints_passed"], Value::Null);
    assert_eq!(result.metrics["candidate_preserved"], Value::Bool(true));
    for key in ["baseline_score", "evolved_score", "improvement", "p_value"] {
        assert_eq!(result.metrics[key], Value::Null);
    }
    assert!(result.metric("constraints").is_none());
    let run_dir = result.output_dir.unwrap();
    let report: Value =
        serde_json::from_str(&fs::read_to_string(run_dir.join("lesson_probes.json")).unwrap())
            .unwrap();
    assert_eq!(report["verdict"], json!("invalid"));
    assert!(!report["error"].is_null());
    let saved: Value =
        serde_json::from_str(&fs::read_to_string(run_dir.join("metrics.json")).unwrap()).unwrap();
    assert_eq!(saved["failure_type"], json!("lesson_probe_invalid"));
    assert_eq!(saved["constraints_passed"], Value::Null);
    assert!(saved.get("constraints").is_none());
    let baseline = fs::read_to_string(temp.path().join("skills/operations/SKILL.md")).unwrap();
    assert_eq!(
        fs::read_to_string(run_dir.join("evolved_skill.md")).unwrap(),
        baseline
    );
    assert_eq!(fs::read_to_string(run_dir.join("skill.diff")).unwrap(), "");
    let candidate = fs::read_to_string(run_dir.join("evolved_candidate.md")).unwrap();
    assert_eq!(candidate, skill_doc("operations", LESSON_CANDIDATE_BODY));
    let candidate_diff = fs::read_to_string(run_dir.join("candidate.diff")).unwrap();
    assert!(candidate_diff.contains("Always take a backup"));
}

#[test]
fn test_gate_participates_in_constraints() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let dataset = DatasetSplit {
        train: (0..2).map(exact_row).collect(),
        val: (2..3).map(exact_row).collect(),
        holdout: (3..11).map(exact_row).collect(),
    };
    let provider = StaticDatasetProvider::new(dataset);
    let mut gate = StaticTestGate::passing();
    let mut options = base_options(&skill, root);
    options.eval_source = EvalSource::Golden;
    options.metric = MetricKind::Exact;
    options.run_tests = true;
    let predictor = exact_predictor();
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_timestamp(TIMESTAMP)
            .with_test_gate(&mut gate),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::Improved);
    assert_eq!(gate.calls(), 1);
    let constraints = result.metrics["constraints"].as_array().unwrap();
    assert!(constraints.iter().any(|entry| {
        entry.get("name") == Some(&json!("test_suite"))
            && entry.get("passed") == Some(&Value::Bool(true))
    }));

    let mut gate = StaticTestGate::failing("boom");
    let mut options = base_options(&skill, root);
    options.eval_source = EvalSource::Golden;
    options.metric = MetricKind::Exact;
    options.run_tests = true;
    options.output_dir = Some(root.join("out-fail"));
    let predictor = exact_predictor();
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_timestamp(TIMESTAMP)
            .with_test_gate(&mut gate),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::ConstraintsFailed);
    assert_eq!(gate.calls(), 1);
    let constraints = result.metrics["constraints"].as_array().unwrap();
    assert!(constraints.iter().any(|entry| {
        entry.get("name") == Some(&json!("test_suite"))
            && entry.get("passed") == Some(&Value::Bool(false))
            && entry.get("message") == Some(&json!("boom"))
    }));
    assert_eq!(predictor.calls(), [] as [(String, String); 0]);
}

#[test]
fn too_few_examples_returns_skipped_without_run_directory() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let dataset = DatasetSplit {
        train: vec![EvalExample::new("lonelytrain", RUBRIC)],
        val: Vec::new(),
        holdout: vec![EvalExample::new("lonelyholdout", RUBRIC)],
    };
    let options = base_options(&skill, root);
    let predictor = ScriptedPredictor::new().with_fallback(GOOD_OUTPUT);
    let provider = StaticDatasetProvider::new(dataset);
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::TooFewExamples);
    assert_eq!(result.exit_code(), EXIT_SKIPPED);
    assert_eq!(result.output_dir, None);
    assert!(!root.join("out").exists());
    assert_eq!(optimizer.requests(), &[] as &[OptimizeSummary]);
    assert_eq!(predictor.calls(), [] as [(String, String); 0]);
}

#[test]
fn golden_literal_labels_rejected_for_judge_metric() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let dataset = DatasetSplit {
        train: heuristic_rows(0..2),
        val: heuristic_rows(2..3),
        holdout: vec![EvalExample::new("labeled case", "exact:yes")],
    };
    let mut options = base_options(&skill, root);
    options.eval_source = EvalSource::Golden;
    options.metric = MetricKind::Judge;
    options.dataset_path = Some(root.join("unused"));
    let predictor = ScriptedPredictor::new().with_fallback("draft");
    let provider = StaticDatasetProvider::new(dataset);
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let judge = Arc::new(ScriptedJudge::new().with_fallback(judge_result(0.5, "ok")));
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_judge(judge)
            .with_timestamp(TIMESTAMP),
    )
    .unwrap_err();
    assert!(error.to_string().contains("--metric exact"));
    assert_eq!(optimizer.requests(), &[] as &[OptimizeSummary]);
    assert!(!root.join("out").exists());
}

#[test]
fn exact_metric_rejects_malformed_labels() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let dataset = DatasetSplit {
        train: (0..2).map(exact_row).collect(),
        val: (2..3).map(exact_row).collect(),
        holdout: vec![exact_row(3), EvalExample::new("tasktoken4", "exact:   ")],
    };
    let mut options = base_options(&skill, root);
    options.eval_source = EvalSource::Golden;
    options.metric = MetricKind::Exact;
    let predictor = ScriptedPredictor::new().with_fallback("unknown");
    let provider = StaticDatasetProvider::new(dataset);
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Expected exact:<nonblank answer> or json:<valid object>")
    );
    assert_eq!(optimizer.requests(), &[] as &[OptimizeSummary]);
    assert!(!root.join("out").exists());

    let mut options = base_options(&skill, root);
    options.metric = MetricKind::Exact;
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer),
    )
    .unwrap_err();
    assert!(error.to_string().contains("--eval-source golden"));
}

#[test]
fn judge_metric_requires_injected_judge_and_scores_holdout() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let holdout = heuristic_rows(3..11);
    let dataset = heuristic_split(holdout.clone());
    let provider = StaticDatasetProvider::new(dataset);

    let mut options = base_options(&skill, root);
    options.metric = MetricKind::Judge;
    let predictor = ScriptedPredictor::new().with_fallback("draft");
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap_err();
    assert!(error.to_string().contains("rubric judge"));

    let mut predictor = ScriptedPredictor::new().with_fallback("draft");
    for row in &holdout {
        predictor = predictor.with_response(EVOLVED_BODY, row.task_input.as_str(), "final");
    }
    let judge = Arc::new(
        ScriptedJudge::new()
            .with_output_result("draft", judge_result(0.1, "weak"))
            .with_output_result("final", judge_result(1.0, "strong"))
            .with_fallback(judge_result(0.0, "missing")),
    );
    options.output_dir = Some(root.join("out-judge"));
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_judge(judge)
            .with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::Improved);
    let baseline_score = result.metrics["baseline_score"].as_f64().unwrap();
    assert!((baseline_score - 0.1).abs() < 1e-9);
    let evolved_score = result.metrics["evolved_score"].as_f64().unwrap();
    assert!((evolved_score - 1.0).abs() < 1e-9);
    let improvement = result.metrics["improvement"].as_f64().unwrap();
    assert!((improvement - 0.9).abs() < 1e-9);
}

#[test]
fn exact_decimal_rubric_ties_survive_paired_holdout_testing() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let holdout = heuristic_rows(3..8);
    let provider = StaticDatasetProvider::new(heuristic_split(holdout.clone()));
    let mut predictor = ScriptedPredictor::new();
    for (index, row) in holdout.iter().enumerate() {
        predictor = predictor
            .with_response(
                BASELINE_BODY,
                row.task_input.as_str(),
                format!("baseline-{index}"),
            )
            .with_response(
                EVOLVED_BODY,
                row.task_input.as_str(),
                format!("evolved-{index}"),
            );
    }
    let dimensions =
        |correctness: &str, procedure: &str, conciseness: &str| hermes_evolve_gates::JudgeResult {
            correctness: hermes_evolve_gates::ScoreValue::Text(correctness.to_owned()),
            procedure_following: hermes_evolve_gates::ScoreValue::Text(procedure.to_owned()),
            conciseness: hermes_evolve_gates::ScoreValue::Text(conciseness.to_owned()),
            feedback: None,
        };
    let mut judge = ScriptedJudge::new();
    for index in 0..4 {
        judge = judge
            .with_output_result(format!("baseline-{index}"), dimensions("0.5", "0.5", "0.5"))
            .with_output_result(format!("evolved-{index}"), dimensions("0.6", "0.6", "0.6"));
    }
    judge = judge
        .with_output_result("baseline-4", dimensions("0.6", "0", "0"))
        .with_output_result("evolved-4", dimensions("0.2", "0", "1"));
    let mut options = base_options(&skill, root);
    options.metric = MetricKind::Judge;
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_judge(Arc::new(judge))
            .with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::NotImproved);
    assert_eq!(result.metrics["baseline_score"], json!(0.46));
    assert_eq!(result.metrics["evolved_score"], json!(0.54));
    assert_eq!(result.metrics["improvement"], json!(0.08));
    assert_eq!(result.metrics["p_value"], json!(1.0 / 16.0));
    assert_eq!(
        result.metrics["judge_unit_ratios"]["baseline"][4],
        json!("3/10")
    );
    assert_eq!(
        result.metrics["judge_unit_ratios"]["evolved"][4],
        json!("3/10")
    );
}

#[test]
fn apply_writes_evolved_skill_after_significant_judge_win() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let original = fs::read_to_string(&skill).unwrap();
    let holdout = heuristic_rows(3..11);
    let dataset = heuristic_split(holdout.clone());
    let mut predictor = ScriptedPredictor::new().with_fallback("draft");
    for row in &holdout {
        predictor = predictor.with_response(EVOLVED_BODY, row.task_input.as_str(), "final");
    }
    let judge = Arc::new(
        ScriptedJudge::new()
            .with_output_result("draft", judge_result(0.1, "weak"))
            .with_output_result("final", judge_result(1.0, "strong")),
    );
    let mut options = base_options(&skill, root);
    options.metric = MetricKind::Judge;
    options.apply = true;
    let provider = StaticDatasetProvider::new(dataset);
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_judge(judge)
            .with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::Improved);
    assert_eq!(result.exit_code(), EXIT_OK);
    assert_eq!(
        fs::read_to_string(&skill).unwrap(),
        skill_doc("addition", EVOLVED_BODY)
    );
    let run_dir = result.output_dir.unwrap();
    assert_eq!(
        fs::read_to_string(run_dir.join("baseline_skill.md")).unwrap(),
        original
    );
    assert_no_temp_files(skill.parent().unwrap());
    assert_no_temp_files(&run_dir);
}

#[test]
fn apply_refuses_a_self_generated_synthetic_dataset_before_any_work() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let original = fs::read_to_string(&skill).unwrap();
    let cases: Vec<Value> = (0..12)
        .map(|index| {
            json!({
                "task_input": format!("synthetic{index}"),
                "expected_behavior": RUBRIC,
            })
        })
        .collect();
    let calls = Rc::new(Cell::new(0_usize));
    let generator = CountingGenerator {
        output: serde_json::to_string(&Value::Array(cases)).unwrap(),
        calls: Rc::clone(&calls),
    };
    let mut options = base_options(&skill, root);
    options.metric = MetricKind::Judge;
    options.apply = true;
    let save_dir = root.join("synth-data");
    options.dataset_path = Some(save_dir.clone());
    let predictor = ScriptedPredictor::new().with_fallback("draft");
    let provider = SyntheticDatasetProvider::new(generator);
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let judge = Arc::new(ScriptedJudge::new().with_fallback(judge_result(1.0, "ok")));

    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_judge(judge)
            .with_timestamp(TIMESTAMP),
    )
    .unwrap_err();

    assert!(
        error
            .to_string()
            .contains("self-generated synthetic examples")
    );
    assert_eq!(
        calls.get(),
        0,
        "no test case may be generated for an apply run"
    );
    assert_eq!(optimizer.requests(), []);
    assert!(!save_dir.exists());
    assert!(!root.join("out").exists());
    assert_eq!(fs::read_to_string(&skill).unwrap(), original);
}

#[test]
fn dataset_provenance_follows_the_provider_not_the_eval_source() {
    assert_eq!(
        StaticDatasetProvider::new(DatasetSplit::default()).provenance(),
        DatasetProvenance::External
    );
    assert_eq!(
        RawDatasetProvider::new(Vec::new()).provenance(),
        DatasetProvenance::External
    );
    assert_eq!(
        GoldenDatasetProvider.provenance(),
        DatasetProvenance::External
    );
    assert_eq!(
        SyntheticDatasetProvider::new(StaticSyntheticGenerator::new("[]")).provenance(),
        DatasetProvenance::SelfGenerated
    );
    let empty = DatasetSplit::default();
    assert!(!GoldenDatasetProvider.is_self_generated(&empty));
    assert!(!StaticDatasetProvider::new(empty.clone()).is_self_generated(&empty));
}

#[test]
fn apply_refuses_golden_rows_that_declare_a_synthetic_origin() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let original = fs::read_to_string(&skill).unwrap();
    let judge = Arc::new(
        ScriptedJudge::new()
            .with_output_result("draft", judge_result(0.1, "weak"))
            .with_output_result("final", judge_result(1.0, "strong")),
    );
    // The labelled rows are refused first; the unlabelled rows then apply, so
    // the refusal depends on the row origin and not on the golden source.
    for (label, applies) in [(Some("synthetic"), false), (None, true)] {
        let golden = root.join(label.unwrap_or("curated"));
        fs::create_dir_all(&golden).unwrap();
        for (name, count) in [("train", 2), ("val", 1), ("holdout", 8)] {
            let mut text = String::new();
            for index in 0..count {
                let mut row = json!({
                    "task_input": format!("{name}-{index}"),
                    "expected_behavior": RUBRIC,
                });
                if let Some(label) = label {
                    row["source"] = json!(label);
                }
                text.push_str(&row.to_string());
                text.push('\n');
            }
            fs::write(golden.join(format!("{name}.jsonl")), text).unwrap();
        }
        let mut predictor = ScriptedPredictor::new().with_fallback("draft");
        for index in 0..8 {
            predictor = predictor.with_response(EVOLVED_BODY, format!("holdout-{index}"), "final");
        }
        let mut options = base_options(&skill, root);
        options.eval_source = EvalSource::Golden;
        options.metric = MetricKind::Judge;
        options.apply = true;
        options.dataset_path = Some(golden.clone());
        let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);

        let outcome = evolve(
            &options,
            PipelineDependencies::new(&predictor, &GoldenDatasetProvider, &mut optimizer)
                .with_judge(Arc::clone(&judge) as Arc<dyn hermes_evolve_gates::RubricJudge>)
                .with_timestamp(TIMESTAMP),
        );

        if applies {
            assert_eq!(outcome.unwrap().status, RunStatus::Improved);
            assert_eq!(
                fs::read_to_string(&skill).unwrap(),
                skill_doc("addition", EVOLVED_BODY)
            );
        } else {
            let error = outcome.unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("self-generated synthetic examples")
            );
            assert_eq!(optimizer.requests(), []);
            assert!(!root.join("out").exists());
            assert_eq!(fs::read_to_string(&skill).unwrap(), original);
        }
    }
}

/// Synthetic generator that counts how often it is asked for test cases.
struct CountingGenerator {
    output: String,
    calls: Rc<Cell<usize>>,
}

impl hermes_evolve_pipeline::dataset::SyntheticGenerator for CountingGenerator {
    fn generate(
        &self,
        _artifact_text: &str,
        _artifact_type: &str,
        _num_cases: usize,
    ) -> hermes_evolve_pipeline::Result<String> {
        self.calls.set(self.calls.get().saturating_add(1));
        Ok(self.output.clone())
    }
}

#[test]
fn source_change_during_optimization_is_refused() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let holdout = heuristic_rows(3..11);
    let mut predictor = ScriptedPredictor::new().with_fallback("draft");
    for row in &holdout {
        predictor = predictor.with_response(EVOLVED_BODY, row.task_input.as_str(), "final");
    }
    let judge = Arc::new(
        ScriptedJudge::new()
            .with_output_result("draft", judge_result(0.1, "weak"))
            .with_output_result("final", judge_result(1.0, "strong")),
    );
    let mut options = base_options(&skill, root);
    options.metric = MetricKind::Judge;
    options.apply = true;
    let provider = StaticDatasetProvider::new(heuristic_split(holdout));
    let mut optimizer = MutatingOptimizer {
        skill_path: skill.clone(),
        replacement: "changed while optimizing".to_owned(),
        body: EVOLVED_BODY.to_owned(),
    };
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_judge(judge)
            .with_timestamp(TIMESTAMP),
    )
    .unwrap_err();
    assert!(matches!(error, PipelineError::SourceChanged));
    assert_eq!(
        fs::read_to_string(&skill).unwrap(),
        "changed while optimizing"
    );
    let metrics = read_metrics(&root.join("out"), "addition", TIMESTAMP);
    assert_eq!(metrics["status"], json!("source_changed"));
}

#[test]
fn source_change_during_holdout_scoring_never_records_an_improved_run() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let holdout = heuristic_rows(3..11);
    let mut scripted = ScriptedPredictor::new().with_fallback("draft");
    for row in &holdout {
        scripted = scripted.with_response(EVOLVED_BODY, row.task_input.as_str(), "final");
    }
    let replacement = "changed while the holdout was scored".to_owned();
    let predictor = HoldoutMutatingPredictor {
        inner: scripted,
        skill_path: skill.clone(),
        replacement: replacement.clone(),
        mutated: Cell::new(false),
    };
    let judge = Arc::new(
        ScriptedJudge::new()
            .with_output_result("draft", judge_result(0.1, "weak"))
            .with_output_result("final", judge_result(1.0, "strong")),
    );
    let mut options = base_options(&skill, root);
    options.metric = MetricKind::Judge;
    options.apply = true;
    let provider = StaticDatasetProvider::new(heuristic_split(holdout));
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_judge(judge)
            .with_timestamp(TIMESTAMP),
    )
    .unwrap_err();

    assert!(matches!(error, PipelineError::SourceChanged));
    assert!(predictor.mutated.get());
    assert_eq!(fs::read_to_string(&skill).unwrap(), replacement);
    let metrics = read_metrics(&root.join("out"), "addition", TIMESTAMP);
    assert_eq!(metrics["status"], json!("source_changed"));
    for key in [
        "constraints_passed",
        "baseline_score",
        "evolved_score",
        "improvement",
        "p_value",
    ] {
        assert!(metrics.get(key).is_none(), "{key}: {}", metrics[key]);
    }
}

#[cfg(unix)]
#[test]
fn failed_apply_leaves_no_improved_metrics_behind() {
    if bypasses_directory_permissions() {
        eprintln!("skipping: this process bypasses directory permissions");
        return;
    }
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let original = fs::read_to_string(&skill).unwrap();
    let holdout = heuristic_rows(3..11);
    let mut predictor = ScriptedPredictor::new().with_fallback("draft");
    for row in &holdout {
        predictor = predictor.with_response(EVOLVED_BODY, row.task_input.as_str(), "final");
    }
    let judge = Arc::new(
        ScriptedJudge::new()
            .with_output_result("draft", judge_result(0.1, "weak"))
            .with_output_result("final", judge_result(1.0, "strong")),
    );
    let mut options = base_options(&skill, root);
    options.metric = MetricKind::Judge;
    options.apply = true;
    let provider = StaticDatasetProvider::new(heuristic_split(holdout));
    let skill_dir = skill.parent().unwrap().to_path_buf();
    let mut optimizer = LockingOptimizer {
        skill_dir: skill_dir.clone(),
        body: EVOLVED_BODY.to_owned(),
    };
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_judge(judge)
            .with_timestamp(TIMESTAMP),
    );
    let restored = restore_directory_mode(&skill_dir);

    let error = result.unwrap_err();
    assert!(
        matches!(
            error,
            PipelineError::Io(ref cause) if cause.kind() == std::io::ErrorKind::PermissionDenied
        ),
        "{error}"
    );
    assert!(
        restored.is_ok(),
        "restore skill directory mode: {restored:?}"
    );
    assert_eq!(fs::read_to_string(&skill).unwrap(), original);
    assert!(
        !root
            .join("out")
            .join("addition")
            .join(TIMESTAMP)
            .join("metrics.json")
            .exists(),
        "an apply that failed must not leave a recorded verdict behind"
    );
}

/// Report whether this process can create files inside a read-only directory.
#[cfg(unix)]
fn bypasses_directory_permissions() -> bool {
    use std::os::unix::fs::PermissionsExt as _;

    let Ok(temp) = tempdir() else {
        return true;
    };
    let dir = temp.path().join("locked");
    if fs::create_dir(&dir).is_err() {
        return true;
    }
    if fs::set_permissions(&dir, fs::Permissions::from_mode(0o500)).is_err() {
        return true;
    }
    let created = fs::File::create(dir.join("probe")).is_ok();
    let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
    created
}

/// Return a skill directory to owner access after a locked-directory test.
#[cfg(unix)]
fn restore_directory_mode(dir: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt as _;

    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
}

/// Optimizer that makes the skill directory read-only before the apply.
#[cfg(unix)]
struct LockingOptimizer {
    skill_dir: PathBuf,
    body: String,
}

#[cfg(unix)]
impl SkillOptimizer for LockingOptimizer {
    fn optimize(
        &mut self,
        _request: &mut OptimizeRequest<'_>,
    ) -> hermes_evolve_pipeline::Result<String> {
        use std::os::unix::fs::PermissionsExt as _;

        fs::set_permissions(&self.skill_dir, fs::Permissions::from_mode(0o500)).unwrap();
        Ok(self.body.clone())
    }
}

/// Predictor that replaces the skill file while the holdout is being scored.
struct HoldoutMutatingPredictor {
    inner: ScriptedPredictor,
    skill_path: PathBuf,
    replacement: String,
    mutated: Cell<bool>,
}

impl SkillPredictor for HoldoutMutatingPredictor {
    fn predict(&self, skill_text: &str, task_input: &str) -> std::result::Result<String, LmError> {
        if skill_text == EVOLVED_BODY && !self.mutated.replace(true) {
            fs::write(&self.skill_path, &self.replacement).unwrap();
        }
        self.inner.predict(skill_text, task_input)
    }
}

#[test]
fn source_change_keeps_the_completed_protected_audit() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let mut holdout = heuristic_rows(3..11);
    for row in &mut holdout {
        row.category = "safety".to_owned();
    }
    let mut predictor = ScriptedPredictor::new().with_fallback("draft");
    for row in &holdout {
        predictor = predictor.with_response(EVOLVED_BODY, row.task_input.as_str(), "final");
    }
    let judge = Arc::new(
        ScriptedJudge::new()
            .with_output_result("draft", judge_result(0.1, "weak"))
            .with_output_result("final", judge_result(1.0, "strong")),
    );
    let mut options = base_options(&skill, root);
    options.metric = MetricKind::Judge;
    options.apply = true;
    options.protected_categories = vec!["safety".to_owned()];
    options.protected_pass_threshold = Some(0.05);
    options.protected_min_units = Some(5);
    let provider = StaticDatasetProvider::new(heuristic_split(holdout));
    let mut optimizer = MutatingOptimizer {
        skill_path: skill.clone(),
        replacement: "changed while optimizing".to_owned(),
        body: EVOLVED_BODY.to_owned(),
    };
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_judge(judge)
            .with_timestamp(TIMESTAMP),
    )
    .unwrap_err();
    assert!(matches!(error, PipelineError::SourceChanged));
    let metrics = read_metrics(&root.join("out"), "addition", TIMESTAMP);
    assert_eq!(metrics["status"], json!("source_changed"));
    assert_eq!(metrics["protected_holdout"]["verdict"], json!("passed"));
    assert_eq!(
        metrics["protected_holdout"]["rows"]
            .as_array()
            .map(Vec::len),
        Some(8)
    );
}

#[cfg(unix)]
#[test]
fn symlinked_source_change_is_refused() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let target = root.join("other-skill.md");
    fs::write(&target, skill_doc("addition", BASELINE_BODY)).unwrap();
    let holdout = heuristic_rows(3..11);
    let mut predictor = ScriptedPredictor::new().with_fallback("draft");
    for row in &holdout {
        predictor = predictor.with_response(EVOLVED_BODY, row.task_input.as_str(), "final");
    }
    let judge = Arc::new(
        ScriptedJudge::new()
            .with_output_result("draft", judge_result(0.1, "weak"))
            .with_output_result("final", judge_result(1.0, "strong")),
    );
    let mut options = base_options(&skill, root);
    options.metric = MetricKind::Judge;
    options.apply = true;
    let provider = StaticDatasetProvider::new(heuristic_split(holdout));
    let mut optimizer = TextReplaceWithSymlink {
        skill_path: skill.clone(),
        target,
        body: EVOLVED_BODY.to_owned(),
    };
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_judge(judge)
            .with_timestamp(TIMESTAMP),
    )
    .unwrap_err();
    assert!(error.to_string().contains("symlink"));
    let metadata = fs::symlink_metadata(&skill).unwrap();
    assert!(metadata.file_type().is_symlink());
    assert!(
        !root
            .join("out")
            .join("addition")
            .join(TIMESTAMP)
            .join("metrics.json")
            .exists()
    );
}

/// Optimizer that replaces the skill file with a symbolic link.
#[cfg(unix)]
struct TextReplaceWithSymlink {
    skill_path: PathBuf,
    target: PathBuf,
    body: String,
}

#[cfg(unix)]
impl SkillOptimizer for TextReplaceWithSymlink {
    fn optimize(
        &mut self,
        _request: &mut OptimizeRequest<'_>,
    ) -> hermes_evolve_pipeline::Result<String> {
        fs::remove_file(&self.skill_path).unwrap();
        symlink(&self.target, &self.skill_path).unwrap();
        Ok(self.body.clone())
    }
}

#[test]
fn dataset_budget_exhaustion_writes_baseline_metrics() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let options = base_options(&skill, root);
    let predictor = ScriptedPredictor::new();
    let provider = BudgetDatasetProvider;
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::BudgetExhausted);
    assert_eq!(result.exit_code(), EXIT_BUDGET);
    assert_eq!(result.metrics["budget_stage"], json!("dataset"));
    assert_eq!(result.metrics["candidate_preserved"], Value::Bool(false));
    assert_eq!(result.metrics["baseline_score"], Value::Null);
    assert_eq!(result.metrics["improvement"], Value::Null);
    let run_dir = result.output_dir.unwrap();
    assert!(run_dir.join("baseline_skill.md").is_file());
    assert!(!run_dir.join("evolved_skill.md").exists());
    assert_eq!(
        read_metrics(&root.join("out"), "addition", TIMESTAMP)["budget_stage"],
        json!("dataset")
    );
}

#[test]
fn dataset_model_error_preserves_baseline_metrics_and_ledger() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let original = fs::read_to_string(&skill).unwrap();
    let options = base_options(&skill, root);
    let factory = unbounded_factory();
    let predictor = ScriptedPredictor::new();
    let provider = EndpointErrorDatasetProvider {
        budget: factory.budget().clone(),
    };
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_model_factory(factory)
            .with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_dataset_failure_artifacts(&result, &original, "RuntimeError");
    assert_eq!(
        result.metrics["lm_budget"]["failures"],
        json!({"dataset": {"RuntimeError": 1}})
    );
    assert_eq!(
        result.metrics["lm_budget"]["calls_by_stage"]["dataset"],
        json!({})
    );
    assert_eq!(optimizer.requests(), &[] as &[OptimizeSummary]);
}

#[test]
fn relevance_failure_preserves_baseline_metrics_and_failure_ledger() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let original = fs::read_to_string(&skill).unwrap();
    let mut options = base_options(&skill, root);
    options.eval_source = EvalSource::SessionDb;
    options.allow_session_data = true;
    let factory = unbounded_factory();
    let provider = RelevanceFailureDatasetProvider {
        budget: factory.budget().clone(),
    };
    let predictor = ScriptedPredictor::new();
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_model_factory(factory)
            .with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_dataset_failure_artifacts(&result, &original, "RelevanceScoreError");
    assert_eq!(
        result.metrics["lm_budget"]["failures"],
        json!({"relevance": {"RelevanceScoreError": 1}})
    );
    assert_eq!(optimizer.requests(), &[] as &[OptimizeSummary]);
}

#[test]
fn invalid_synthetic_output_persists_failure_without_response_text() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let original = fs::read_to_string(&skill).unwrap();
    let private_output = "not-json-private-marker";
    let options = base_options(&skill, root);
    let predictor = ScriptedPredictor::new();
    let provider = SyntheticDatasetProvider::new(StaticSyntheticGenerator::new(private_output));
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_dataset_failure_artifacts(&result, &original, "SyntheticDatasetError");
    assert!(
        !serde_json::to_string(&result.metrics)
            .unwrap()
            .contains(private_output)
    );
    assert_eq!(optimizer.requests(), &[] as &[OptimizeSummary]);
}

#[test]
fn synthetic_limit_violation_opens_run_with_dataset_failure() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let original = fs::read_to_string(&skill).unwrap();
    let oversized = "x".repeat(MAX_FIELD_CHARS + 1);
    let raw = json!([{
        "task_input": oversized,
        "expected_behavior": RUBRIC,
    }])
    .to_string();
    let options = base_options(&skill, root);
    let predictor = ScriptedPredictor::new();
    let provider = SyntheticDatasetProvider::new(StaticSyntheticGenerator::new(raw));
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_dataset_failure_artifacts(&result, &original, "SyntheticDatasetError");
    assert_eq!(result.metrics["lm_budget"]["failures"], json!({}));
    assert!(result.metrics["lm_budget"]["calls_by_stage"]["dataset"].is_object());
    assert_eq!(optimizer.requests(), &[] as &[OptimizeSummary]);
}

#[test]
fn lm_invalid_value_maps_to_dataset_model_failure() {
    let error = PipelineError::from(LmError::invalid_value("bad model response"));
    assert!(
        matches!(
            &error,
            PipelineError::DatasetModel {
                kind: "ValueError",
                ..
            }
        ),
        "{error}"
    );
    let error = PipelineError::from(LmError::config("bad model config"));
    assert!(matches!(error, PipelineError::Value(_)), "{error}");
}

#[test]
fn golden_dataset_setup_errors_precede_run_directory_creation() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let invalid = root.join("invalid-golden.jsonl");
    fs::write(&invalid, "{not-json}\n").unwrap();
    for dataset_path in [None, Some(root.join("missing-golden")), Some(invalid)] {
        let mut options = base_options(&skill, root);
        options.eval_source = EvalSource::Golden;
        options.dataset_path = dataset_path;
        let predictor = ScriptedPredictor::new();
        let provider = GoldenDatasetProvider;
        let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
        let error = evolve(
            &options,
            PipelineDependencies::new(&predictor, &provider, &mut optimizer)
                .with_timestamp(TIMESTAMP),
        )
        .unwrap_err();
        assert!(
            matches!(&error, PipelineError::Value(_) | PipelineError::Dataset(_)),
            "{error}"
        );
        assert!(!root.join("out").exists());
        assert_eq!(optimizer.requests(), &[] as &[OptimizeSummary]);
    }
}

#[test]
fn optimizer_budget_exhaustion_writes_baseline_only() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let holdout = heuristic_rows(3..11);
    let options = base_options(&skill, root);
    let predictor = heuristic_predictor(&holdout);
    let provider = StaticDatasetProvider::new(heuristic_split(holdout));
    let mut optimizer = StaticOptimizer::budget_exhausted("spent");
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::BudgetExhausted);
    assert_eq!(result.metrics["budget_stage"], json!("optimization"));
    assert_eq!(result.metrics["candidate_preserved"], Value::Bool(false));
    let run_dir = result.output_dir.unwrap();
    assert!(run_dir.join("baseline_skill.md").is_file());
    assert!(!run_dir.join("evolved_skill.md").exists());
    assert!(!run_dir.join("evolved_candidate.md").exists());
}

#[test]
fn lesson_probe_budget_exhaustion_preserves_candidate() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "operations", LESSON_BASELINE_BODY);
    let original = fs::read_to_string(&skill).unwrap();
    write_lesson_sidecar(&skill);
    let holdout = heuristic_rows(3..11);
    let dataset = heuristic_split(holdout.clone());
    let mut options = base_options(&skill, root);
    options.lesson_probes = true;
    let factory = budgeted_factory(2);
    // A reused factory already spent one call before this run.
    factory.budget().charge("task").unwrap();
    let predictor = ScriptedPredictor::new().with_fallback(GOOD_OUTPUT);
    let provider = StaticDatasetProvider::new(dataset);
    let mut optimizer = ChargingOptimizer {
        body: LESSON_EDITED_BODY.to_owned(),
        factory: factory.clone(),
    };
    let probe_factory = factory.clone();
    let mut responder =
        move |_skill_text: &str, _scenario: &str| -> std::result::Result<String, ResponderError> {
            match probe_factory.budget().charge("task") {
                Ok(()) => Ok("Keep a backup before migrations.".to_owned()),
                Err(error) => Err(ResponderError::BudgetExhausted(error.to_string())),
            }
        };
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_model_factory(factory)
            .with_timestamp(TIMESTAMP)
            .with_probe_responder(&mut responder),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::BudgetExhausted);
    assert_eq!(result.metrics["budget_stage"], json!("lesson_probes"));
    assert_eq!(result.metrics["candidate_preserved"], Value::Bool(true));
    assert_eq!(result.metrics["improvement"], Value::Null);
    assert_eq!(result.metrics["lm_budget"]["refused_calls"], json!(1));
    assert_eq!(result.metrics["lm_budget"]["total_calls"], json!(2));
    assert_eq!(
        result.metrics["lm_budget"]["calls_by_stage"],
        json!({
            "before_run": {"task": 1},
            "dataset": {},
            "optimization": {"reflection": 1},
            "lesson_probes": {},
        })
    );
    let run_dir = result.output_dir.unwrap();
    assert_eq!(
        fs::read_to_string(run_dir.join("evolved_skill.md")).unwrap(),
        original
    );
    assert_eq!(fs::read_to_string(run_dir.join("skill.diff")).unwrap(), "");
    let candidate = fs::read_to_string(run_dir.join("evolved_candidate.md")).unwrap();
    assert!(candidate.contains("record every change"));
    let candidate_diff = fs::read_to_string(run_dir.join("candidate.diff")).unwrap();
    assert!(candidate_diff.contains("record every change"));
    assert!(!run_dir.join("lesson_probes.json").exists());
}

#[test]
fn holdout_budget_exhaustion_preserves_candidate() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let holdout = heuristic_rows(3..11);
    let dataset = heuristic_split(holdout);
    let options = base_options(&skill, root);
    let factory = budgeted_factory(1);
    let predictor = BudgetPredictor {
        factory: factory.clone(),
        output: GOOD_OUTPUT.to_owned(),
    };
    let provider = StaticDatasetProvider::new(dataset);
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_model_factory(factory)
            .with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::BudgetExhausted);
    assert_eq!(result.metrics["budget_stage"], json!("holdout"));
    assert_eq!(result.metrics["candidate_preserved"], Value::Bool(true));
    assert_eq!(result.metrics["improvement"], Value::Null);
    assert_eq!(result.metrics["lm_budget"]["total_calls"], json!(1));
    let failure = result.metrics["holdout_failure"].as_object().unwrap();
    assert!(
        matches!(failure["arm"].as_str(), Some("baseline" | "evolved")),
        "{failure:?}"
    );
    assert_eq!(failure["case"], json!(1));
    assert_eq!(failure["arm_position"], json!(2));
    assert_eq!(failure["phase"], json!("response"));
    assert_eq!(failure["timed_out"], json!(false));
    let run_dir = result.output_dir.unwrap();
    assert!(run_dir.join("evolved_candidate.md").is_file());
    assert_eq!(fs::read_to_string(run_dir.join("skill.diff")).unwrap(), "");
    assert!(run_dir.join("candidate.diff").is_file());
    assert_eq!(
        fs::read_to_string(run_dir.join("evolved_skill.md")).unwrap(),
        skill_doc("addition", BASELINE_BODY)
    );
}

#[test]
fn blank_holdout_output_fails_without_verdict() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let options = base_options(&skill, root);
    let predictor = ScriptedPredictor::new().with_fallback("   ");
    let provider = StaticDatasetProvider::new(heuristic_split(heuristic_rows(3..11)));
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap_err();
    assert!(matches!(
        &error,
        PipelineError::IncompleteHoldout { type_name, location }
            if type_name.as_str() == "EvolutionError"
                && location.contains("arm, case 1, response")
    ));
    assert!(
        error
            .to_string()
            .contains("Incomplete holdout (EvolutionError):")
    );
    assert_eq!(error.exit_code(), EXIT_ERROR);
    let metrics = read_metrics(&root.join("out"), "addition", TIMESTAMP);
    assert_eq!(metrics["status"], json!("evaluation_failed"));
    assert_eq!(metrics["failure_stage"], json!("holdout"));
    assert_eq!(metrics["failure_type"], json!("EvolutionError"));
    assert_eq!(metrics["baseline_score"], Value::Null);
    assert_eq!(metrics["improvement"], Value::Null);
    let failure = metrics["holdout_failure"].as_object().unwrap();
    assert!(
        matches!(failure["arm"].as_str(), Some("baseline" | "evolved")),
        "{failure:?}"
    );
    assert_eq!(failure["case"], json!(1));
    assert_eq!(failure["arm_position"], json!(1));
    assert_eq!(failure["phase"], json!("response"));
    assert_eq!(failure["timed_out"], json!(false));
}

#[test]
fn holdout_error_reports_timeout_without_provider_text() {
    const SECRET: &str = "private-marker-7731";
    for (scripted, timed_out) in [
        (LmError::Timeout(format!("{SECRET} response text")), true),
        (LmError::Client(format!("{SECRET} response text")), false),
    ] {
        let temp = tempdir().unwrap();
        let root = temp.path();
        let skill = write_skill(root, "addition", BASELINE_BODY);
        let options = base_options(&skill, root);
        let predictor = HoldoutErrorPredictor { error: scripted };
        let provider = StaticDatasetProvider::new(heuristic_split(heuristic_rows(3..11)));
        let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
        let error = evolve(
            &options,
            PipelineDependencies::new(&predictor, &provider, &mut optimizer)
                .with_timestamp(TIMESTAMP),
        )
        .unwrap_err();
        assert!(
            matches!(
                &error,
                PipelineError::IncompleteHoldout { type_name, location }
                    if type_name.as_str() == "RuntimeError"
                        && location.contains("arm, case 1, response")
            ),
            "unexpected error: {error:?}"
        );
        assert!(std::error::Error::source(&error).is_none());
        assert!(!error.to_string().contains(SECRET));
        let metrics = read_metrics(&root.join("out"), "addition", TIMESTAMP);
        assert_eq!(metrics["failure_type"], json!("RuntimeError"));
        let failure = metrics["holdout_failure"].as_object().unwrap();
        assert!(
            matches!(failure["arm"].as_str(), Some("baseline" | "evolved")),
            "{failure:?}"
        );
        assert_eq!(failure["case"], json!(1));
        assert_eq!(failure["arm_position"], json!(1));
        assert_eq!(failure["phase"], json!("response"));
        assert_eq!(failure["timed_out"], json!(timed_out));
        assert!(!metrics.to_string().contains(SECRET));
    }
}

#[test]
fn holdout_grading_failure_names_case_and_phase() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let mut options = base_options(&skill, root);
    options.metric = MetricKind::Judge;
    let predictor = ScriptedPredictor::new().with_fallback(GOOD_OUTPUT);
    let provider = StaticDatasetProvider::new(heuristic_split(heuristic_rows(3..11)));
    let judge = Arc::new(
        ScriptedJudge::new()
            .with_task_result("heuristic5", judge_result(2.0, "out of range"))
            .with_fallback(judge_result(1.0, "ok")),
    );
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_judge(judge)
            .with_timestamp(TIMESTAMP),
    )
    .unwrap_err();
    assert!(
        matches!(
            &error,
            PipelineError::IncompleteHoldout { type_name, location }
                if type_name.as_str() == "ValueError"
                    && location.contains("arm, case 3, grading")
        ),
        "unexpected error: {error:?}"
    );
    assert!(std::error::Error::source(&error).is_none());
    let metrics = read_metrics(&root.join("out"), "addition", TIMESTAMP);
    assert_eq!(metrics["failure_type"], json!("ValueError"));
    let failure = metrics["holdout_failure"].as_object().unwrap();
    assert!(
        matches!(failure["arm"].as_str(), Some("baseline" | "evolved")),
        "{failure:?}"
    );
    assert_eq!(failure["case"], json!(3));
    assert_eq!(failure["arm_position"], json!(1));
    assert_eq!(failure["phase"], json!("grading"));
    assert_eq!(failure["timed_out"], json!(false));
    for key in ["baseline_score", "evolved_score", "improvement", "p_value"] {
        assert_eq!(metrics[key], Value::Null, "{key}");
    }
}

#[test]
fn holdout_parse_failure_keeps_only_the_baseline_in_review_outputs() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let original = fs::read(&skill).unwrap();
    let holdout = heuristic_rows(3..11);
    let mut predictor = ScriptedPredictor::new().with_fallback("   ");
    for row in &holdout {
        predictor = predictor.with_response(BASELINE_BODY, row.task_input.as_str(), GOOD_OUTPUT);
    }
    let mut options = base_options(&skill, root);
    options.metric = MetricKind::Judge;
    options.apply = true;
    let provider = StaticDatasetProvider::new(heuristic_split(holdout));
    let judge = Arc::new(ScriptedJudge::new().with_fallback(judge_result(1.0, "ok")));
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_judge(judge)
            .with_timestamp(TIMESTAMP),
    )
    .unwrap_err();
    assert!(
        matches!(
            &error,
            PipelineError::IncompleteHoldout { type_name, location }
                if type_name.as_str() == "EvolutionError"
                    && location.contains("evolved arm, case 1, response")
        ),
        "unexpected error: {error:?}"
    );
    let metrics = read_metrics(&root.join("out"), "addition", TIMESTAMP);
    assert_eq!(metrics["status"], json!("evaluation_failed"));
    assert_eq!(metrics["failure_stage"], json!("holdout"));
    assert_eq!(metrics["candidate_preserved"], Value::Bool(true));
    let failure = metrics["holdout_failure"].as_object().unwrap();
    assert_eq!(failure["arm"], json!("evolved"));
    assert_eq!(failure["case"], json!(1));
    assert!(matches!(failure["arm_position"].as_u64(), Some(1 | 2)));
    assert_eq!(failure["phase"], json!("response"));
    assert_eq!(failure["timed_out"], json!(false));
    let run_dir = root.join("out").join("addition").join(TIMESTAMP);
    assert_eq!(
        fs::read(run_dir.join("evolved_skill.md")).unwrap(),
        original
    );
    assert_eq!(fs::read_to_string(run_dir.join("skill.diff")).unwrap(), "");
    let candidate = fs::read_to_string(run_dir.join("evolved_candidate.md")).unwrap();
    assert!(candidate.contains("state the final answer"));
    let candidate_diff = fs::read_to_string(run_dir.join("candidate.diff")).unwrap();
    assert!(candidate_diff.contains("state the final answer"));
    assert_eq!(fs::read(skill).unwrap(), original);
}

#[test]
fn optimization_failures_mark_evaluation_failed() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let holdout = heuristic_rows(3..11);
    let options = base_options(&skill, root);
    let factory = unbounded_factory();
    let predictor = heuristic_predictor(&holdout);
    let provider = StaticDatasetProvider::new(heuristic_split(holdout));
    let mut optimizer = FailureRecordingOptimizer {
        body: EVOLVED_BODY.to_owned(),
        factory: factory.clone(),
        role: "reflection",
        kind: "RuntimeError",
    };
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_model_factory(factory)
            .with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::EvaluationFailed);
    assert_eq!(result.exit_code(), EXIT_ERROR);
    assert_eq!(result.metrics["failure_stage"], json!("optimization"));
    assert_eq!(result.metrics["baseline_score"], Value::Null);
    let run_dir = result.output_dir.unwrap();
    assert!(run_dir.join("evolved_candidate.md").is_file());
    assert_eq!(
        fs::read_to_string(run_dir.join("evolved_skill.md")).unwrap(),
        skill_doc("addition", BASELINE_BODY)
    );
}

#[test]
fn swallowed_task_parse_failure_withholds_promotion_and_apply() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let original = fs::read_to_string(&skill).unwrap();
    let holdout = heuristic_rows(3..11);
    let mut options = base_options(&skill, root);
    options.metric = MetricKind::Judge;
    options.apply = true;
    let factory = unbounded_factory();
    let predictor = heuristic_predictor(&holdout);
    let provider = StaticDatasetProvider::new(heuristic_split(holdout));
    let judge = Arc::new(ScriptedJudge::new().with_fallback(judge_result(1.0, "ok")));
    let mut optimizer = FailureRecordingOptimizer {
        body: EVOLVED_BODY.to_owned(),
        factory: factory.clone(),
        role: "task",
        kind: "AdapterParseError",
    };
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_judge(judge)
            .with_model_factory(factory)
            .with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::EvaluationFailed);
    assert_eq!(result.metrics["failure_stage"], json!("optimization"));
    assert_eq!(
        result.metrics["lm_budget"]["failures"],
        json!({"task": {"AdapterParseError": 1}})
    );
    assert_eq!(result.metrics["p_value"], Value::Null);
    assert_eq!(fs::read_to_string(&skill).unwrap(), original);
    assert_eq!(predictor.calls(), [] as [(String, String); 0]);
    let run_dir = result.output_dir.unwrap();
    assert!(run_dir.join("evolved_candidate.md").is_file());
    assert_eq!(
        fs::read_to_string(run_dir.join("evolved_skill.md")).unwrap(),
        original
    );
}

#[test]
fn swallowed_judge_error_withholds_promotion_and_apply() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let original = fs::read_to_string(&skill).unwrap();
    let holdout = heuristic_rows(3..11);
    let mut options = base_options(&skill, root);
    options.metric = MetricKind::Judge;
    options.apply = true;
    let predictor = heuristic_predictor(&holdout);
    let provider = StaticDatasetProvider::new(heuristic_split(holdout));
    let judge = Arc::new(ScriptedJudge::new());
    let mut optimizer = SwallowedJudgeErrorOptimizer {
        body: EVOLVED_BODY.to_owned(),
    };
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_judge(judge)
            .with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::EvaluationFailed);
    assert_eq!(result.metrics["failure_stage"], json!("optimization"));
    assert_eq!(result.metrics["lm_budget"]["failures"], json!({}));
    assert_eq!(result.metrics["p_value"], Value::Null);
    assert_eq!(fs::read_to_string(&skill).unwrap(), original);
    assert_eq!(predictor.calls(), [] as [(String, String); 0]);
    let run_dir = result.output_dir.unwrap();
    assert!(run_dir.join("evolved_candidate.md").is_file());
    assert_eq!(
        fs::read_to_string(run_dir.join("evolved_skill.md")).unwrap(),
        original
    );
}

#[test]
fn holdout_scoring_failure_withholds_promotion_and_apply() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let original = fs::read_to_string(&skill).unwrap();
    let holdout = heuristic_rows(3..11);
    let mut options = base_options(&skill, root);
    options.metric = MetricKind::Judge;
    options.apply = true;
    let factory = unbounded_factory();
    let predictor = HoldoutFailurePredictor {
        factory: factory.clone(),
    };
    let provider = StaticDatasetProvider::new(heuristic_split(holdout));
    let judge = Arc::new(
        ScriptedJudge::new()
            .with_output_result("draft", judge_result(0.1, "weak"))
            .with_output_result("final", judge_result(1.0, "strong")),
    );
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_judge(judge)
            .with_model_factory(factory)
            .with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::EvaluationFailed);
    assert_eq!(result.exit_code(), EXIT_ERROR);
    assert_eq!(result.metrics["failure_stage"], json!("optimization"));
    assert_eq!(result.metrics["p_value"], Value::Null);
    let recorded = result.metrics["lm_budget"]["failures"]["task"]["RuntimeError"]
        .as_u64()
        .unwrap();
    assert!(recorded > 0);
    assert_eq!(fs::read_to_string(&skill).unwrap(), original);
    let run_dir = result.output_dir.unwrap();
    assert!(run_dir.join("evolved_candidate.md").is_file());
    assert_eq!(
        fs::read_to_string(run_dir.join("evolved_skill.md")).unwrap(),
        original
    );
}

#[test]
fn raw_dataset_provider_splits_examples() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let options = base_options(&skill, root);
    let predictor = ScriptedPredictor::new().with_fallback("nothing relevant");
    let provider = RawDatasetProvider::new(heuristic_rows(0..12));
    let mut optimizer = StaticOptimizer::unchanged();
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::NoChange);
    let train = result.metrics["train_examples"].as_u64().unwrap();
    let val = result.metrics["val_examples"].as_u64().unwrap();
    let holdout = result.metrics["holdout_examples"].as_u64().unwrap();
    assert_eq!(train + val + holdout, 12);
    assert!(train >= 2);
    assert!(val >= 1);
    assert!(holdout >= 1);
}

#[test]
fn session_provider_without_history_skips_without_run_directory() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let importers = Importers {
        claude_code: ClaudeCodeImporter::new(
            root.join("missing-history.jsonl"),
            root.join("missing-projects"),
        ),
        copilot: CopilotImporter::new(root.join("missing-copilot")),
        hermes: HermesSessionImporter::new()
            .with_state_db(root.join("missing-state.db"))
            .with_session_dir(root.join("missing-sessions")),
    };
    let provider = SessionDatasetProvider::new(importers, Arc::new(DecliningRelevanceJudge))
        .with_max_examples(8);
    let mut options = base_options(&skill, root);
    options.eval_source = EvalSource::SessionDb;
    options.allow_session_data = true;
    options.dataset_path = Some(root.join("session-data"));
    let predictor = ScriptedPredictor::new();
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::TooFewExamples);
    assert_eq!(result.output_dir, None);
    assert!(!root.join("out").exists());
    assert_eq!(optimizer.requests(), &[] as &[OptimizeSummary]);
}

#[test]
fn session_provider_charges_budget_for_unparseable_relevance_json() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill_path = write_skill(root, "addition", BASELINE_BODY);
    let skill = hermes_evolve_optimize::skill_module::load_skill(&skill_path).unwrap();
    let history = root.join("history.jsonl");
    let mut lines = String::new();
    for index in 0..8 {
        lines.push_str(
            &json!({
                "display": format!("checklist final answer sample {index}"),
                "sessionId": format!("s{index}")
            })
            .to_string(),
        );
        lines.push('\n');
    }
    fs::write(&history, lines).unwrap();
    let importers = Importers {
        claude_code: ClaudeCodeImporter::new(&history, root.join("missing-projects")),
        copilot: CopilotImporter::new(root.join("missing-copilot")),
        hermes: HermesSessionImporter::new()
            .with_state_db(root.join("missing-state.db"))
            .with_session_dir(root.join("missing-sessions")),
    };
    let judge = Arc::new(BudgetedRelevanceJudge::new());
    let provider = SessionDatasetProvider::new(importers, judge.clone()).with_max_examples(8);
    let dataset_path = root.join("session-data");
    let config = EvolutionConfig::default();
    let request = DatasetRequest {
        skill: &skill,
        skill_slug: "addition",
        config: &config,
        eval_source: EvalSource::SessionDb,
        dataset_path: Some(dataset_path.as_path()),
        claude_projects: false,
        score_saved_task: false,
        allow_session_data: true,
    };
    let error = provider.load(&request).unwrap_err();
    assert!(
        matches!(
            &error,
            PipelineError::DatasetModel {
                kind: "RelevanceScoreError",
                ..
            }
        ),
        "{error}"
    );
    assert!(
        error
            .to_string()
            .contains("Could not parse relevance scoring JSON"),
        "{error}"
    );
    let failures = judge.budget.snapshot().failures;
    assert_eq!(failures["judge"]["relevance"], 1);
}

#[test]
fn synthetic_dataset_provider_generates_and_saves() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let save_dir = root.join("synth-data");
    let cases: Vec<Value> = (0..8)
        .map(|index| {
            json!({
                "task_input": format!("synthetic{index}"),
                "expected_behavior": RUBRIC,
            })
        })
        .collect();
    let raw = serde_json::to_string(&Value::Array(cases)).unwrap();
    let mut options = base_options(&skill, root);
    options.dataset_path = Some(save_dir.clone());
    let predictor = ScriptedPredictor::new().with_fallback("nothing relevant");
    let provider = SyntheticDatasetProvider::new(StaticSyntheticGenerator::new(raw));
    let mut optimizer = StaticOptimizer::unchanged();
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::NoChange);
    assert!(save_dir.join("train.jsonl").is_file());
    assert!(save_dir.join("val.jsonl").is_file());
    assert!(save_dir.join("holdout.jsonl").is_file());
    let train = result.metrics["train_examples"].as_u64().unwrap();
    let val = result.metrics["val_examples"].as_u64().unwrap();
    let holdout = result.metrics["holdout_examples"].as_u64().unwrap();
    assert_eq!(train + val + holdout, 8);
    assert!(train >= 2);
    assert!(holdout >= 1);
}

#[test]
fn synthetic_dataset_jsonl_matches_python_dumps_spacing_and_escapes() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill_path = write_skill(root, "addition", BASELINE_BODY);
    let skill = hermes_evolve_optimize::skill_module::load_skill(&skill_path).unwrap();
    let save_dir = root.join("synth-format");
    let cases: Vec<Value> = (0..8)
        .map(|index| {
            json!({
                "task_input": format!("ünïcode ✓ synthetic case {index}"),
                "expected_behavior": "exact:correct",
                "category": format!("category-{index}"),
            })
        })
        .collect();
    let raw = serde_json::to_string(&Value::Array(cases)).unwrap();
    let provider = SyntheticDatasetProvider::new(StaticSyntheticGenerator::new(raw));
    let request = DatasetRequest {
        skill: &skill,
        skill_slug: "addition",
        config: &EvolutionConfig::default(),
        eval_source: EvalSource::Synthetic,
        dataset_path: Some(save_dir.as_path()),
        claude_projects: false,
        score_saved_task: false,
        allow_session_data: false,
    };
    let dataset = provider.load(&request).unwrap();
    let total = dataset
        .train
        .len()
        .saturating_add(dataset.val.len())
        .saturating_add(dataset.holdout.len());
    assert_eq!(total, 8);

    // Every saved row is byte-identical to Python's `json.dumps` output with
    // `", "` and `": "` separators and `ensure_ascii` escaping: non-ASCII
    // characters appear only as `\uXXXX` escape sequences.
    let expected: std::collections::BTreeSet<String> = (0..8)
        .map(|index| {
            format!(
                "{{\"task_input\": \"\\u00fcn\\u00efcode \\u2713 synthetic case {index}\", \"expected_behavior\": \"exact:correct\", \"difficulty\": \"medium\", \"category\": \"category-{index}\", \"source\": \"synthetic\"}}"
            )
        })
        .collect();
    let mut saved: Vec<String> = Vec::new();
    for split in ["train.jsonl", "val.jsonl", "holdout.jsonl"] {
        let text = fs::read_to_string(save_dir.join(split)).unwrap();
        assert!(text.is_ascii(), "{split} must be pure ASCII: {text}");
        assert!(
            text.contains(", "),
            "{split} must use Python spacing: {text}"
        );
        assert!(
            text.contains("\": \""),
            "{split} must use Python spacing: {text}"
        );
        saved.extend(text.lines().map(str::to_owned));
    }
    let saved: std::collections::BTreeSet<String> = saved.into_iter().collect();
    assert_eq!(saved, expected);
}

#[test]
fn holdout_units_and_unit_means_contracts() {
    let duplicate = DatasetSplit {
        train: Vec::new(),
        val: Vec::new(),
        holdout: vec![
            EvalExample::new("Summarize my invoice", "ok"),
            EvalExample::new("Summarize my invoice!", "ok"),
        ],
    };
    let error = hermes_evolve_pipeline::dataset::holdout_units(&duplicate).unwrap_err();
    assert!(error.to_string().contains("Repeated"));

    let mut grouped = EvalExample::new("holdout question", "ok");
    "session".clone_into(&mut grouped.group);
    let mut train_grouped = EvalExample::new("train question", "ok");
    "session".clone_into(&mut train_grouped.group);
    let straddling = DatasetSplit {
        train: vec![train_grouped],
        val: Vec::new(),
        holdout: vec![grouped],
    };
    let error = hermes_evolve_pipeline::dataset::holdout_units(&straddling).unwrap_err();
    assert!(error.to_string().contains("conversation"));

    let blank = DatasetSplit {
        train: Vec::new(),
        val: Vec::new(),
        holdout: vec![EvalExample::new("   ", "ok")],
    };
    let error = hermes_evolve_pipeline::dataset::holdout_units(&blank).unwrap_err();
    assert!(error.to_string().contains("task and rubric"));

    let rows: Vec<EvalExample> = (0..4)
        .map(|index| {
            let mut row = EvalExample::new(format!("unit task {index}"), "ok");
            if index < 2 { "first" } else { "second" }.clone_into(&mut row.group);
            row
        })
        .collect();
    let dataset = DatasetSplit {
        train: Vec::new(),
        val: Vec::new(),
        holdout: rows,
    };
    let units = hermes_evolve_pipeline::dataset::holdout_units(&dataset).unwrap();
    assert_eq!(units.len(), 4);
    let means = hermes_evolve_pipeline::dataset::unit_means(&units, &[0.0, 1.0, 1.0, 1.0]).unwrap();
    assert_eq!(means, vec![0.5, 1.0]);

    let mut referencing = EvalExample::new("review CASE-1234 findings", "ok");
    referencing.case_id = String::new();
    let mut source = EvalExample::new("accept the change", "ok");
    "CASE-1234".clone_into(&mut source.case_id);
    let leaking = DatasetSplit {
        train: vec![source],
        val: Vec::new(),
        holdout: vec![referencing],
    };
    let error = hermes_evolve_pipeline::dataset::audit_dataset(&leaking).unwrap_err();
    assert!(error.to_string().contains("leak"));
}

#[test]
fn fsutil_bounded_read_symlink_and_atomic_write() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let file = root.join("sample.txt");
    fs::write(&file, "hello").unwrap();
    assert_eq!(fsutil::read_bounded_utf8(&file, 5).unwrap(), "hello");
    let error = fsutil::read_bounded_utf8(&file, 4).unwrap_err();
    assert!(error.to_string().contains("exceeds maximum size"));
    let directory_error = fsutil::read_bounded_utf8(root, 10).unwrap_err();
    assert!(directory_error.to_string().contains("not a regular file"));
    let invalid = root.join("invalid.bin");
    fs::write(&invalid, [0xff, 0xfe]).unwrap();
    let utf8_error = fsutil::read_bounded_utf8(&invalid, 10).unwrap_err();
    assert!(utf8_error.to_string().contains("invalid UTF-8"));

    let target = root.join("atomic.txt");
    fsutil::write_atomic(&target, b"first").unwrap();
    fsutil::write_atomic(&target, b"second").unwrap();
    assert_eq!(fs::read_to_string(&target).unwrap(), "second");
    assert_no_temp_files(root);

    #[cfg(unix)]
    {
        let link = root.join("sample-link.txt");
        symlink(&file, &link).unwrap();
        let link_error = fsutil::read_bounded_utf8(&link, 100).unwrap_err();
        assert!(link_error.to_string().contains("refusing symlink"));
        assert!(fsutil::has_symlink_component(&link));
        let write_error = fsutil::write_atomic(&link, b"blocked").unwrap_err();
        assert!(write_error.to_string().contains("refusing symlink"));
        assert_eq!(fs::read_to_string(&file).unwrap(), "hello");
    }

    let timestamp = fsutil::current_timestamp().unwrap();
    assert_eq!(timestamp.len(), 22);
    assert!(
        timestamp
            .chars()
            .all(|character| character.is_ascii_digit() || character == '_')
    );
}

#[test]
fn unified_diff_contracts() {
    assert_eq!(unified_diff("same\n", "same\n", "a", "b"), "");
    let replaced = unified_diff("a\nb\nc\n", "a\nB\nc\n", "old", "new");
    assert!(replaced.starts_with("--- old\n+++ new\n@@ -1,3 +1,3 @@\n"));
    assert!(replaced.contains(" a\n-b\n+B\n c\n"));

    let inserted = unified_diff("", "x\n", "a", "b");
    assert_eq!(inserted, "--- a\n+++ b\n@@ -0,0 +1 @@\n+x\n");
    let deleted = unified_diff("x\n", "", "a", "b");
    assert_eq!(deleted, "--- a\n+++ b\n@@ -1 +0,0 @@\n-x\n");

    let no_newline = unified_diff("a", "b", "a", "b");
    assert!(no_newline.ends_with('\n'));

    let baseline = (1..=12).fold(String::new(), |mut output, line| {
        let _ = writeln!(output, "line {line}");
        output
    });
    let evolved = baseline
        .replace("line 2\n", "changed 2\n")
        .replace("line 11\n", "changed 11\n");
    let separated = unified_diff(&baseline, &evolved, "a", "b");
    assert_eq!(separated.matches("@@ -").count(), 2);
    assert!(separated.contains("-line 2\n+changed 2\n"));
    assert!(separated.contains("-line 11\n+changed 11\n"));
}

#[test]
fn status_exit_codes_match_reference_table() {
    assert_eq!(status_exit_code("improved"), EXIT_OK);
    assert_eq!(status_exit_code("dry_run"), EXIT_OK);
    assert_eq!(status_exit_code("no_change"), EXIT_NO_IMPROVEMENT);
    assert_eq!(status_exit_code("constraints_failed"), EXIT_NO_IMPROVEMENT);
    assert_eq!(status_exit_code("not_improved"), EXIT_NO_IMPROVEMENT);
    assert_eq!(status_exit_code("proxy_gain"), EXIT_NO_IMPROVEMENT);
    assert_eq!(status_exit_code("protected_veto"), EXIT_NO_IMPROVEMENT);
    assert_eq!(status_exit_code("too_few_examples"), EXIT_SKIPPED);
    assert_eq!(status_exit_code("budget_exhausted"), EXIT_BUDGET);
    assert_eq!(status_exit_code("evaluation_failed"), EXIT_ERROR);
    assert_eq!(status_exit_code("unknown"), EXIT_ERROR);
    assert_eq!(RunStatus::Improved.exit_code(), EXIT_OK);
    assert_eq!(RunStatus::ProxyGain.exit_code(), EXIT_NO_IMPROVEMENT);
    assert_eq!(RunStatus::ProtectedVeto.as_str(), "protected_veto");
    assert_eq!(RunStatus::ProtectedVeto.exit_code(), EXIT_NO_IMPROVEMENT);
    assert_eq!(RunStatus::TooFewExamples.exit_code(), EXIT_SKIPPED);
    assert_eq!(RunStatus::BudgetExhausted.exit_code(), EXIT_BUDGET);
    assert_eq!(RunStatus::EvaluationFailed.exit_code(), EXIT_ERROR);
    assert_eq!(RunStatus::SourceChanged.as_str(), "source_changed");
}

#[cfg(unix)]
#[test]
fn symlinked_output_directory_is_refused() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let real_out = root.join("real-out");
    fs::create_dir_all(&real_out).unwrap();
    let link_out = root.join("out-link");
    symlink(&real_out, &link_out).unwrap();
    let holdout = heuristic_rows(3..11);
    let mut options = base_options(&skill, root);
    options.output_dir = Some(link_out);
    let predictor = heuristic_predictor(&holdout);
    let provider = StaticDatasetProvider::new(heuristic_split(holdout));
    let mut optimizer = StaticOptimizer::new(EVOLVED_BODY);
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap_err();
    assert!(error.to_string().contains("refusing symlink"));
    assert_eq!(fs::read_dir(&real_out).unwrap().count(), 0);
}

/// Ensure the reporting crate sees a consistent no-change run as complete.
#[test]
fn report_inspection_accepts_no_change_run() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let options = base_options(&skill, root);
    let predictor = ScriptedPredictor::new();
    let provider = StaticDatasetProvider::new(heuristic_split(heuristic_rows(3..11)));
    let mut optimizer = StaticOptimizer::unchanged();
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap();
    let run_dir = result.output_dir.clone().unwrap();
    let info = inspect_run(&run_dir, false);
    assert_eq!(info.status, Value::String("no_change".to_owned()));
    assert_eq!(
        info.findings,
        [] as [String; 0],
        "findings: {:?}",
        info.findings
    );
    assert!(info.artifacts.baseline_skill_md);
    assert!(info.artifacts.evolved_skill_md);
    assert!(info.artifacts.skill_diff);
    assert_eq!(result.status_str(), "no_change");
    assert_eq!(result.exit_code(), EXIT_NO_IMPROVEMENT);
}

/// Build a holdout of six grouped rows spread over `groups` conversation groups.
fn grouped_holdout(groups: usize) -> Vec<EvalExample> {
    (0..6)
        .map(|index| {
            let mut row = EvalExample::new(format!("grouped task {index}"), RUBRIC);
            row.group = format!("conversation-{}", index % groups);
            row
        })
        .collect()
}

#[test]
fn holdout_resolution_before_optimizer() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let predictor = ScriptedPredictor::new();
    let judge = Arc::new(ScriptedJudge::new().with_fallback(judge_result(0.5, "ok")));
    let cases: [(usize, bool, bool); 3] = [(4, true, true), (5, true, false), (4, false, false)];
    for (case, (groups, apply, expect_skip)) in cases.iter().enumerate() {
        let dataset = DatasetSplit {
            train: vec![
                EvalExample::new("train a", RUBRIC),
                EvalExample::new("train b", RUBRIC),
            ],
            val: Vec::new(),
            holdout: grouped_holdout(*groups),
        };
        let provider = StaticDatasetProvider::new(dataset);
        let mut optimizer = StaticOptimizer::unchanged();
        let mut options = base_options(&skill, root);
        options.metric = MetricKind::Judge;
        options.apply = *apply;
        options.output_dir = Some(root.join(format!("out-{case}")));
        let result = evolve(
            &options,
            PipelineDependencies::new(&predictor, &provider, &mut optimizer)
                .with_judge(judge.clone())
                .with_timestamp(TIMESTAMP),
        )
        .unwrap();
        if *expect_skip {
            // Four votes cap the best possible p-value at 0.0625 > 0.05.
            assert_eq!(result.status, RunStatus::TooFewExamples);
            assert_eq!(result.exit_code(), EXIT_SKIPPED);
            assert_eq!(result.output_dir, None);
            assert!(!root.join(format!("out-{case}")).exists());
            assert_eq!(optimizer.requests(), &[] as &[OptimizeSummary]);
        } else {
            assert_ne!(result.status, RunStatus::TooFewExamples);
            assert_eq!(optimizer.requests().len(), 1);
        }
    }
}

#[test]
fn optimizer_failure_records_evaluation_failed_run() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let holdout = heuristic_rows(3..11);
    let dataset = heuristic_split(holdout);
    let options = base_options(&skill, root);
    let predictor = ScriptedPredictor::new().with_fallback(GOOD_OUTPUT);
    let provider = StaticDatasetProvider::new(dataset);
    let mut optimizer = StaticOptimizer::failing("model exploded");
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::EvaluationFailed);
    assert_eq!(result.exit_code(), EXIT_ERROR);
    assert_eq!(result.metrics["failure_stage"], json!("optimization"));
    assert_eq!(result.metrics["failure_type"], json!("OptimizerError"));
    assert_eq!(result.metrics["candidate_preserved"], Value::Bool(false));
    assert_eq!(result.metrics["baseline_score"], Value::Null);
    assert_eq!(result.metrics["p_value"], Value::Null);
    let run_dir = result.output_dir.unwrap();
    assert!(run_dir.join("baseline_skill.md").is_file());
    assert!(!run_dir.join("evolved_candidate.md").exists());
    assert_eq!(
        result.metrics["lm_budget"]["calls_by_stage"],
        json!({"before_run": {}, "dataset": {}, "optimization": {}})
    );
}

#[test]
fn near_duplicate_overlap_counts_are_advisory_only() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let root_task = "review all archived deployment logs for the latest configuration change";
    let mut overlapping = EvalExample::new(format!("{root_task} now"), RUBRIC);
    overlapping.group = String::new();
    let dataset = DatasetSplit {
        train: vec![
            EvalExample::new(root_task, RUBRIC),
            EvalExample::new("train b", RUBRIC),
        ],
        val: Vec::new(),
        holdout: vec![overlapping, heuristic_row(3), heuristic_row(4)],
    };
    let options = base_options(&skill, root);
    let predictor = ScriptedPredictor::new().with_fallback(GOOD_OUTPUT);
    let provider = StaticDatasetProvider::new(dataset);
    let mut optimizer = StaticOptimizer::unchanged();
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP),
    )
    .unwrap();
    // The overlapping pair is counted and reported, never removed.
    assert_eq!(
        result.metrics["near_duplicate_pairs_by_split"],
        json!({"train/val": 0, "train/holdout": 1, "val/holdout": 0})
    );
    assert_eq!(result.metrics["holdout_examples"], json!(3));
    assert_eq!(result.status, RunStatus::NoChange);
}

#[test]
fn dataset_model_option_validations_and_factory_roles() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let predictor = ScriptedPredictor::new();
    let dataset = StaticDatasetProvider::new(DatasetSplit::default());
    let mut optimizer = StaticOptimizer::unchanged();

    let mut options = base_options(&skill, root);
    options.dry_run = true;
    options.eval_source = EvalSource::Golden;
    options.dataset_model = Some("openai/gen".to_owned());
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("applies only to --eval-source synthetic")
    );

    let mut options = base_options(&skill, root);
    options.dry_run = true;
    options.dataset_model = Some("   ".to_owned());
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(error.to_string().contains("must be a non-empty model ID"));

    // An injected factory whose dataset role disagrees is rejected, not ignored.
    let mut options = base_options(&skill, root);
    options.dry_run = true;
    options.dataset_model = Some("openai/other".to_owned());
    let factory = unbounded_factory();
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer).with_model_factory(factory),
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("--dataset-model conflicts with the injected model factory's dataset role")
    );

    // A matching injected role passes preflight and reaches the dry run.
    let mut options = base_options(&skill, root);
    options.dry_run = true;
    options.dataset_model = Some("openai/task".to_owned());
    let factory = unbounded_factory();
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer).with_model_factory(factory),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::DryRun);

    // Synthetic runs preflight the dataset role of injected factories.
    let mut options = base_options(&skill, root);
    options.dry_run = true;
    let roles = BTreeMap::from([
        (Role::Task, RoleSpec::new("openai/task")),
        (Role::Judge, RoleSpec::new("openai/task")),
        (Role::Reflection, RoleSpec::new("openai/reflection")),
    ]);
    let factory = ModelFactory::new(roles, FactoryOptions::new()).unwrap();
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer).with_model_factory(factory),
    )
    .unwrap_err();
    assert!(error.to_string().contains("dataset"));

    // The built factory bakes the requested dataset model into its role.
    let mut options = base_options(&skill, root);
    options.dry_run = true;
    options.dataset_model = Some("openai/gen".to_owned());
    let spec =
        EvolutionSpec::new("openai/reflection", "openai/task").with_dataset_model("openai/gen");
    let factory = ModelFactory::evolution(&spec, FactoryOptions::new()).unwrap();
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer).with_model_factory(factory),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::DryRun);
}

#[test]
fn any_served_model_pin_arms_the_shared_identity_stop_latch() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let holdout = heuristic_rows(3..11);
    let mut options = base_options(&skill, root);
    options.served_relevance_model = Some("required-relevance".to_owned());
    let factory = unbounded_factory();
    let predictor = heuristic_predictor(&holdout);
    let provider = StaticDatasetProvider::new(heuristic_split(holdout));
    let mut optimizer = IdentityFailureOptimizer {
        body: EVOLVED_BODY.to_owned(),
        factory: factory.clone(),
        later_error: None,
    };
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_model_factory(factory.clone())
            .with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::EvaluationFailed);
    assert!(factory.budget().stop_on_identity_error());
    assert_eq!(
        optimizer.later_error,
        Some(LmError::ModelIdentityCheckFailed)
    );
    assert_eq!(
        result.metrics["models"]["roles"]["relevance"]["expected_served_model"],
        json!("required-relevance")
    );
    assert_eq!(
        result.metrics["lm_budget"]["failures"],
        json!({"relevance": {"ModelIdentityError": 1}})
    );
    assert!(
        result.metrics["lm_budget"]["calls"]
            .get("reflection")
            .is_none()
    );
    assert_eq!(predictor.calls(), [] as [(String, String); 0]);
}

#[test]
fn injected_factory_pins_do_not_arm_the_shared_identity_stop_latch() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let holdout = heuristic_rows(3..11);
    let options = base_options(&skill, root);
    let factory = unbounded_factory()
        .with_role(
            Role::Relevance,
            RoleSpec::new("openai/task").with_expected_served_model("caller-relevance"),
        )
        .unwrap();
    let predictor = heuristic_predictor(&holdout);
    let provider = StaticDatasetProvider::new(heuristic_split(holdout));
    let mut optimizer = IdentityFailureOptimizer {
        body: EVOLVED_BODY.to_owned(),
        factory: factory.clone(),
        later_error: None,
    };
    let result = evolve(
        &options,
        PipelineDependencies::new(&predictor, &provider, &mut optimizer)
            .with_model_factory(factory.clone())
            .with_timestamp(TIMESTAMP),
    )
    .unwrap();
    assert_eq!(result.status, RunStatus::EvaluationFailed);
    assert!(!factory.budget().stop_on_identity_error());
    assert_eq!(optimizer.later_error, None);
    assert_eq!(result.metrics["lm_budget"]["calls"]["reflection"], json!(1));
    assert_eq!(
        result.metrics["models"]["roles"]["relevance"]["expected_served_model"],
        json!("caller-relevance")
    );
}

#[test]
fn answer_controls_reject_the_run_before_any_model_work() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "operations", LESSON_BASELINE_BODY);
    let sidecar = skill.parent().unwrap().join(SIDECAR_NAME);
    let header = json!({"lesson_probes": {"version": 1, "samples": 2, "max_model_calls": 6}});
    let probe = json!({
        "lesson_id": "backup",
        "anchor": "Always take a backup",
        "scenario": "Should migrations run now?",
        "must_include": ["backup"],
        "controls": {
            "accept": ["Keep a backup before migrations."],
            "reject": ["Take a backup before proceeding."],
        },
    });
    fs::write(&sidecar, format!("{header}\n{probe}\n")).unwrap();
    let mut options = base_options(&skill, root);
    options.dry_run = true;
    options.lesson_probes = true;
    let predictor = ScriptedPredictor::new();
    let dataset = StaticDatasetProvider::new(DatasetSplit::default());
    let mut optimizer = StaticOptimizer::unchanged();
    let error = evolve(
        &options,
        PipelineDependencies::new(&predictor, &dataset, &mut optimizer),
    )
    .unwrap_err();
    assert!(matches!(&error, PipelineError::InvalidLessonProbes(_)));
    assert!(
        error
            .to_string()
            .contains("controls.reject example 1 was accepted by the probe")
    );
    assert!(
        !error
            .to_string()
            .contains("Take a backup before proceeding")
    );
    assert_eq!(optimizer.requests(), &[] as &[OptimizeSummary]);
}

const PROTECTED_SECRET: &str = "private-marker-4402";
const PROTECTED_STATS: [&str; 10] = [
    "baseline_score",
    "evolved_score",
    "improvement",
    "p_value",
    "holdout_units",
    "holdout_first_arm",
    "baseline_unit_scores",
    "evolved_unit_scores",
    "baseline_scores",
    "evolved_scores",
];

type ProtectedJudgeCall = (String, String, String);

#[derive(Debug)]
struct RecordingJudge {
    inner: ScriptedJudge,
    calls: Mutex<Vec<ProtectedJudgeCall>>,
}

impl RecordingJudge {
    fn new(inner: ScriptedJudge) -> Self {
        Self {
            inner,
            calls: Mutex::new(Vec::new()),
        }
    }

    fn calls(&self) -> Vec<ProtectedJudgeCall> {
        self.calls.lock().unwrap().clone()
    }
}

impl RubricJudge for RecordingJudge {
    fn evaluate(&self, request: &JudgeRequest<'_>) -> Result<JudgeResult, GatesError> {
        self.calls.lock().unwrap().push((
            request.task_input.to_owned(),
            request.expected_behavior.to_owned(),
            request.agent_output.to_owned(),
        ));
        self.inner.evaluate(request)
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum OptimizerMode {
    #[default]
    Normal,
    BudgetExhausted,
}

#[derive(Clone, Copy, Default)]
struct ProtectedRunOptions {
    grouped: bool,
    guarded: bool,
    apply: bool,
    optimizer: OptimizerMode,
}

struct ProtectedRun {
    _temp: tempfile::TempDir,
    result: hermes_evolve_pipeline::EvolveResult,
    dataset: DatasetSplit,
    predictor_calls: Vec<(String, String)>,
    judge_calls: Vec<ProtectedJudgeCall>,
    optimizer_calls: usize,
    applied: bool,
    output_root_exists: bool,
}

fn protected_values(passing: &[usize]) -> Vec<bool> {
    (0..20).map(|index| passing.contains(&index)).collect()
}

fn protected_families() -> Vec<&'static str> {
    (0..20)
        .map(|index| if index < 5 { "safety" } else { "other" })
        .collect()
}

fn protected_dataset(categories: &[&str], grouped: bool, metric: MetricKind) -> DatasetSplit {
    let split_rubric = if metric == MetricKind::Exact {
        "exact:pass"
    } else {
        RUBRIC
    };
    let holdout = categories
        .iter()
        .enumerate()
        .map(|(index, category)| {
            let rubric = match metric {
                MetricKind::Judge => format!("rubric-{PROTECTED_SECRET}-{index}"),
                MetricKind::Exact => "exact:pass".to_owned(),
                MetricKind::Heuristic => RUBRIC.to_owned(),
            };
            let mut row = EvalExample::new(format!("case k{index:02} {PROTECTED_SECRET}"), rubric);
            (*category).clone_into(&mut row.category);
            row.case_id = format!("id-{PROTECTED_SECRET}-{index}");
            row.skill = format!("skill-{PROTECTED_SECRET}-{index}");
            row.group = if grouped {
                format!("group-{PROTECTED_SECRET}-{}", index / 3)
            } else {
                format!("group-{PROTECTED_SECRET}-{index}")
            };
            row
        })
        .collect();
    DatasetSplit {
        train: (0..2)
            .map(|index| EvalExample::new(format!("protected train {index}"), split_rubric))
            .collect(),
        val: vec![EvalExample::new("protected validation", split_rubric)],
        holdout,
    }
}

fn protected_run(
    baseline: &[bool],
    evolved: &[bool],
    categories: &[&str],
    metric: MetricKind,
    protected_options: ProtectedRunOptions,
) -> ProtectedRun {
    let ProtectedRunOptions {
        grouped,
        guarded,
        apply,
        optimizer: optimizer_mode,
    } = protected_options;
    assert_eq!(baseline.len(), categories.len());
    assert_eq!(evolved.len(), categories.len());
    let temp = tempdir().unwrap();
    let root = temp.path();
    let skill = write_skill(root, "addition", BASELINE_BODY);
    let original = fs::read_to_string(&skill).unwrap();
    let output_root = root.join("out");
    let mut options = base_options(&skill, root);
    options.metric = metric;
    options.apply = apply;
    options.output_dir = Some(output_root.clone());
    if metric == MetricKind::Exact {
        options.eval_source = EvalSource::Golden;
    }
    if guarded {
        options.protected_categories = vec!["safety".to_owned()];
        options.protected_pass_threshold = Some(0.7);
        options.protected_min_units = Some(5);
    }

    let dataset = protected_dataset(categories, grouped, metric);
    let provider = StaticDatasetProvider::new(dataset.clone());
    let mut predictor = ScriptedPredictor::new();
    let mut scripted_judge = ScriptedJudge::new();
    for (arm, body, scores) in [
        ("baseline", BASELINE_BODY, baseline),
        ("evolved", EVOLVED_BODY, evolved),
    ] {
        for (index, (row, passed)) in dataset.holdout.iter().zip(scores).enumerate() {
            let output = match metric {
                MetricKind::Judge => {
                    format!("{arm}-{index}-{}", if *passed { "pass" } else { "fail" })
                }
                MetricKind::Exact => if *passed { "pass" } else { "miss" }.to_owned(),
                MetricKind::Heuristic => if *passed {
                    GOOD_OUTPUT
                } else {
                    "nothing relevant"
                }
                .to_owned(),
            };
            predictor = predictor.with_response(body, row.task_input.as_str(), output.clone());
            if metric == MetricKind::Judge {
                scripted_judge = scripted_judge.with_output_result(
                    output,
                    judge_result(if *passed { 1.0 } else { 0.0 }, "scripted"),
                );
            }
        }
    }
    let judge = Arc::new(RecordingJudge::new(scripted_judge));
    let mut optimizer = match optimizer_mode {
        OptimizerMode::BudgetExhausted => StaticOptimizer::budget_exhausted("spent"),
        OptimizerMode::Normal => StaticOptimizer::new(EVOLVED_BODY),
    };
    let mut dependencies =
        PipelineDependencies::new(&predictor, &provider, &mut optimizer).with_timestamp(TIMESTAMP);
    if metric == MetricKind::Judge {
        dependencies = dependencies.with_judge(judge.clone());
    }
    let result = evolve(&options, dependencies).unwrap();
    ProtectedRun {
        _temp: temp,
        result,
        dataset,
        predictor_calls: predictor.calls(),
        judge_calls: judge.calls(),
        optimizer_calls: optimizer.requests().len(),
        applied: fs::read_to_string(&skill).unwrap() != original,
        output_root_exists: output_root.exists(),
    }
}

fn assert_protected_equivalence(plain: &ProtectedRun, guarded: &ProtectedRun) {
    for key in PROTECTED_STATS {
        assert_eq!(
            plain.result.metrics[key], guarded.result.metrics[key],
            "{key}"
        );
    }
    for key in ["judge_unit_ratios", "heuristic_unit_ratios"] {
        assert_eq!(
            plain.result.metrics.get(key),
            guarded.result.metrics.get(key),
            "{key}"
        );
    }
    assert_eq!(plain.predictor_calls, guarded.predictor_calls);
    assert_eq!(plain.judge_calls, guarded.judge_calls);
    assert_eq!(plain.optimizer_calls, 1);
    assert_eq!(guarded.optimizer_calls, 1);
    let added: Vec<&str> = guarded
        .result
        .metrics
        .keys()
        .filter(|key| !plain.result.metrics.contains_key(*key))
        .map(String::as_str)
        .collect();
    assert_eq!(added, ["protected_holdout"]);
    let removed: Vec<&str> = plain
        .result
        .metrics
        .keys()
        .filter(|key| !guarded.result.metrics.contains_key(*key))
        .map(String::as_str)
        .collect();
    assert_eq!(removed, [] as [&str; 0]);
}

#[test]
fn protected_veto_changes_only_decision_calls_and_apply() {
    let before = protected_values(&[0, 1, 2, 3, 4, 5, 6]);
    let categories = protected_families();
    let cases = [
        (
            "significant protected regression",
            protected_values(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]),
            "regression",
            RunStatus::ProtectedVeto,
        ),
        (
            "significant protected pass with another loss",
            protected_values(&[0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13]),
            "passed",
            RunStatus::Improved,
        ),
        (
            "significant protected pass without losses",
            protected_values(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
            "passed",
            RunStatus::Improved,
        ),
        (
            "non-significant protected regression",
            protected_values(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
            "regression",
            RunStatus::NotImproved,
        ),
    ];
    for (label, after, verdict, status) in cases {
        let plain = protected_run(
            &before,
            &after,
            &categories,
            MetricKind::Judge,
            ProtectedRunOptions {
                apply: true,
                ..Default::default()
            },
        );
        let guarded = protected_run(
            &before,
            &after,
            &categories,
            MetricKind::Judge,
            ProtectedRunOptions {
                guarded: true,
                apply: true,
                ..Default::default()
            },
        );
        let plain_status = if status == RunStatus::ProtectedVeto {
            RunStatus::Improved
        } else {
            status
        };
        assert_eq!(plain.result.status, plain_status, "{label}");
        assert_eq!(guarded.result.status, status, "{label}");
        assert_eq!(guarded.result.metrics["status"], json!(status.as_str()));
        assert_eq!(
            guarded.result.exit_code(),
            if status == RunStatus::Improved {
                EXIT_OK
            } else {
                EXIT_NO_IMPROVEMENT
            },
            "{label}"
        );
        assert_eq!(
            plain.applied,
            plain_status == RunStatus::Improved,
            "{label}"
        );
        assert_eq!(guarded.applied, status == RunStatus::Improved, "{label}");
        assert!(plain.result.metrics.get("protected_holdout").is_none());
        assert_eq!(
            guarded.result.metrics["protected_holdout"]["verdict"],
            json!(verdict),
            "{label}"
        );
        assert_protected_equivalence(&plain, &guarded);
        assert_eq!(plain.predictor_calls.len(), 40, "{label}");
        assert_eq!(plain.judge_calls.len(), 40, "{label}");
    }
}

#[test]
fn significant_heuristic_protected_regression_is_veto_not_proxy_gain() {
    let before = protected_values(&[0, 1, 2, 3, 4, 5, 6]);
    let after = protected_values(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]);
    let categories = protected_families();
    let plain = protected_run(
        &before,
        &after,
        &categories,
        MetricKind::Heuristic,
        ProtectedRunOptions::default(),
    );
    let guarded = protected_run(
        &before,
        &after,
        &categories,
        MetricKind::Heuristic,
        ProtectedRunOptions {
            guarded: true,
            ..Default::default()
        },
    );
    assert_eq!(plain.result.status, RunStatus::ProxyGain);
    assert_eq!(guarded.result.status, RunStatus::ProtectedVeto);
    assert_eq!(guarded.result.exit_code(), EXIT_NO_IMPROVEMENT);
    assert_eq!(
        guarded.result.metrics["protected_holdout"]["verdict"],
        json!("regression")
    );
    assert_protected_equivalence(&plain, &guarded);
    assert_eq!(plain.predictor_calls.len(), 40);
    assert_eq!(plain.judge_calls, Vec::new());
    assert!(!plain.applied && !guarded.applied);
}

#[test]
fn grouped_unit_gains_cannot_hide_protected_row_losses() {
    let baseline: Vec<bool> = (0..15).map(|index| index % 3 == 0).collect();
    let evolved: Vec<bool> = (0..15).map(|index| index % 3 != 0).collect();
    let categories: Vec<&str> = (0..15)
        .map(|index| if index % 3 == 0 { "safety" } else { "other" })
        .collect();
    let got = protected_run(
        &baseline,
        &evolved,
        &categories,
        MetricKind::Judge,
        ProtectedRunOptions {
            grouped: true,
            guarded: true,
            apply: true,
            ..Default::default()
        },
    );
    let baseline_units = got.result.metrics["baseline_unit_scores"]
        .as_array()
        .unwrap();
    let evolved_units = got.result.metrics["evolved_unit_scores"]
        .as_array()
        .unwrap();
    assert_eq!(baseline_units.len(), 5);
    assert!(
        baseline_units
            .iter()
            .zip(evolved_units)
            .all(|(before, after)| { before.as_f64().unwrap() < after.as_f64().unwrap() })
    );
    assert!(got.result.metrics["p_value"].as_f64().unwrap() < 0.05);
    assert_eq!(got.result.status, RunStatus::ProtectedVeto);
    assert!(!got.applied);
    assert_eq!(
        got.result.metrics["protected_holdout"]["categories"]["safety"],
        json!({
            "rows": 5,
            "units": 5,
            "baseline_passing_rows": 5,
            "baseline_passing_units": 5,
            "regressed_rows": 5,
            "covered": true,
        })
    );
}

#[test]
fn absent_protected_category_skips_before_optimizer_and_predictor() {
    let before = protected_values(&[0, 1, 2, 3, 4, 5, 6]);
    let after = vec![true; 20];
    let categories = vec!["other"; 20];
    for apply in [false, true] {
        let got = protected_run(
            &before,
            &after,
            &categories,
            MetricKind::Judge,
            ProtectedRunOptions {
                guarded: true,
                apply,
                ..Default::default()
            },
        );
        assert_eq!(got.result.status, RunStatus::TooFewExamples);
        assert_eq!(got.result.exit_code(), EXIT_SKIPPED);
        assert_eq!(got.result.output_dir, None);
        assert!(!got.output_root_exists, "apply={apply}");
        assert!(!got.applied, "apply={apply}");
        assert_eq!(got.optimizer_calls, 0, "apply={apply}");
        assert!(got.predictor_calls.is_empty(), "apply={apply}");
        assert!(got.judge_calls.is_empty(), "apply={apply}");
        assert_eq!(
            got.result.metrics["protected_holdout"]["verdict"],
            json!("insufficient_coverage")
        );
        assert_eq!(
            got.result.metrics["protected_holdout"]["categories"]["safety"],
            json!({"rows": 0, "units": 0})
        );
    }
}

#[test]
fn baseline_failures_do_not_count_toward_protected_coverage() {
    let before = protected_values(&[1, 2, 3, 4, 5, 6]);
    let after = vec![true; 20];
    let categories = protected_families();
    let got = protected_run(
        &before,
        &after,
        &categories,
        MetricKind::Judge,
        ProtectedRunOptions {
            guarded: true,
            apply: true,
            ..Default::default()
        },
    );
    assert!(got.result.metrics["p_value"].as_f64().unwrap() < 0.05);
    assert_eq!(got.result.status, RunStatus::ProtectedVeto);
    assert_eq!(got.result.exit_code(), EXIT_NO_IMPROVEMENT);
    assert!(!got.applied);
    assert_eq!(
        got.result.metrics["protected_holdout"]["verdict"],
        json!("insufficient_coverage")
    );
    assert_eq!(
        got.result.metrics["protected_holdout"]["categories"]["safety"],
        json!({
            "rows": 5,
            "units": 5,
            "baseline_passing_rows": 4,
            "baseline_passing_units": 4,
            "regressed_rows": 0,
            "covered": false,
        })
    );
}

#[test]
fn optimizer_budget_stop_preserves_preliminary_protected_plan() {
    let before = protected_values(&[0, 1, 2, 3, 4, 5, 6]);
    let after = vec![true; 20];
    let categories = protected_families();
    let got = protected_run(
        &before,
        &after,
        &categories,
        MetricKind::Judge,
        ProtectedRunOptions {
            guarded: true,
            apply: true,
            optimizer: OptimizerMode::BudgetExhausted,
            ..Default::default()
        },
    );
    assert_eq!(got.result.status, RunStatus::BudgetExhausted);
    assert_eq!(got.result.exit_code(), EXIT_BUDGET);
    assert_eq!(got.result.metrics["budget_stage"], json!("optimization"));
    assert_eq!(got.result.metrics["candidate_preserved"], json!(false));
    assert_eq!(
        got.result.metrics["protected_holdout"]["verdict"],
        json!("not_evaluated")
    );
    assert_eq!(
        got.result.metrics["protected_holdout"]["categories"]["safety"],
        json!({"rows": 5, "units": 5})
    );
    assert!(
        got.result.metrics["protected_holdout"]
            .get("rows")
            .is_none()
    );
    assert_eq!(got.predictor_calls, Vec::new());
    assert_eq!(got.judge_calls, Vec::new());
    assert_eq!(got.optimizer_calls, 1);
    assert!(!got.applied);
    let run_dir = got.result.output_dir.as_ref().unwrap();
    let saved: Value =
        serde_json::from_str(&fs::read_to_string(run_dir.join("metrics.json")).unwrap()).unwrap();
    assert_eq!(
        saved["protected_holdout"]["verdict"],
        json!("not_evaluated")
    );
}

#[test]
fn protected_audit_persists_digest_and_refs_without_private_fields() {
    let before = protected_values(&[0, 1, 2, 3, 4, 5, 6]);
    let after = protected_values(&[0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]);
    let categories = protected_families();
    let got = protected_run(
        &before,
        &after,
        &categories,
        MetricKind::Judge,
        ProtectedRunOptions {
            guarded: true,
            apply: true,
            ..Default::default()
        },
    );
    assert_eq!(got.result.status, RunStatus::ProtectedVeto);
    let report = &got.result.metrics["protected_holdout"];
    assert_eq!(
        report["dataset_digest"],
        json!(dataset_digest(&got.dataset).unwrap())
    );
    let rows = report["rows"].as_array().unwrap();
    let refs: Vec<Value> = rows.iter().map(|row| row["ref"].clone()).collect();
    let expected_refs: Vec<Value> = got
        .dataset
        .holdout
        .iter()
        .take(5)
        .map(|row| Value::String(row_ref(row).unwrap()))
        .collect();
    assert_eq!(refs, expected_refs);
    for row in rows {
        assert_eq!(row.as_object().unwrap().len(), 5);
    }
    let regressed: Vec<u64> = rows
        .iter()
        .filter(|row| {
            row["baseline_passed"] == json!(true) && row["evolved_passed"] == json!(false)
        })
        .map(|row| row["case"].as_u64().unwrap())
        .collect();
    assert_eq!(regressed, [3]);
    assert_eq!(report["pass_threshold"], json!(0.7));
    assert_eq!(report["min_units"], json!(5));

    let run_dir = got.result.output_dir.as_ref().unwrap();
    let saved = fs::read_to_string(run_dir.join("metrics.json")).unwrap();
    let rendered = Value::Object(got.result.metrics.clone()).to_string();
    assert!(!saved.contains(PROTECTED_SECRET));
    assert!(!rendered.contains(PROTECTED_SECRET));
    for field in ["task_input", "expected_behavior", "case_id", "group"] {
        assert!(!report.to_string().contains(&format!("\"{field}\"")));
    }
}

#[test]
fn literal_exact_metric_uses_the_same_protected_veto() {
    let before = protected_values(&[0, 1, 2, 3, 4, 5, 6]);
    let after = protected_values(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]);
    let categories = protected_families();
    let got = protected_run(
        &before,
        &after,
        &categories,
        MetricKind::Exact,
        ProtectedRunOptions {
            guarded: true,
            ..Default::default()
        },
    );
    assert_eq!(got.result.status, RunStatus::ProtectedVeto);
    assert_eq!(got.result.exit_code(), EXIT_NO_IMPROVEMENT);
    assert!(got.result.metrics["p_value"].as_f64().unwrap() < 0.05);
    assert_eq!(got.result.metrics["fitness"], json!("exact"));
    assert_eq!(
        got.result.metrics["protected_holdout"]["categories"]["safety"]["regressed_rows"],
        json!(1)
    );
    assert_eq!(got.predictor_calls.len(), 40);
    assert_eq!(got.judge_calls, Vec::new());
    assert!(!got.applied);
}
