//! Dataset providers, holdout unit selection, and leakage validation.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hermes_evolve_core::config::EvolutionConfig;
use hermes_evolve_dataset::audit::{
    NEAR_DUPLICATE_THRESHOLD, audit_leakage, leakage_errors, task_vote_key,
};
use hermes_evolve_dataset::split::{link_related_default, split_examples};
use hermes_evolve_dataset::types::{DatasetSplit, EvalExample, KIND_NEAR_DUPLICATE, Split};
use hermes_evolve_gates::Fraction;
use hermes_evolve_ingest::dataset_builder::{
    EvalDataset as IngestDataset, EvalExample as IngestExample, GoldenDatasetLoader,
    SyntheticDatasetBuilder,
};
use hermes_evolve_ingest::external_importers::{
    BuildOptions, Importers, RelevanceJudge, ScoringRequest, build_dataset_from_external,
};
use hermes_evolve_optimize::skill_module::SkillDocument;

use crate::options::EvalSource;
use crate::util::{mean_finite, seed_i64};
use crate::{MAX_DATASET_EXAMPLES, MAX_FIELD_CHARS, PipelineError, Result};

/// Maximum examples requested from local session history by default.
const SESSION_MAX_EXAMPLES: usize = 50;

/// Inputs supplied to a [`DatasetProvider`] for one run.
pub struct DatasetRequest<'a> {
    /// Loaded baseline skill document.
    pub skill: &'a SkillDocument,
    /// Filesystem-safe skill slug used for default save paths.
    pub skill_slug: &'a str,
    /// Effective evolution configuration for ratios, sizes, and seed.
    pub config: &'a EvolutionConfig,
    /// Requested dataset source.
    pub eval_source: EvalSource,
    /// Golden dataset path or the save directory for generated data.
    pub dataset_path: Option<&'a Path>,
    /// Whether local project transcripts are included in session import.
    pub claude_projects: bool,
    /// Whether the session judge sees the saved task instead of a preview.
    pub score_saved_task: bool,
    /// Whether session history may be sent to model providers.
    pub allow_session_data: bool,
}

/// Where the evaluation examples a provider serves come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DatasetProvenance {
    /// Curated files, caller-supplied examples, or mined session history.
    External,
    /// Text a model generated from the skill document itself.
    SelfGenerated,
}

/// Produces the evaluation dataset for a run.
pub trait DatasetProvider {
    /// Load, generate, or split the dataset for `request`.
    fn load(&self, request: &DatasetRequest<'_>) -> Result<DatasetSplit>;

    /// Report where this provider's examples come from.
    ///
    /// Providers serve external examples unless they say otherwise.
    fn provenance(&self) -> DatasetProvenance {
        DatasetProvenance::External
    }

    /// Report whether `dataset`, as returned by [`load`](Self::load), was
    /// generated from the skill document itself.
    ///
    /// The answer follows [`provenance`](Self::provenance). A provider whose
    /// rows record their own origin inspects them here, because the origin of
    /// its rows is only known once they are loaded.
    fn is_self_generated(&self, _dataset: &DatasetSplit) -> bool {
        self.provenance() == DatasetProvenance::SelfGenerated
    }
}

/// Label of a row a model generated from the skill document itself.
const SYNTHETIC_ROW_SOURCE: &str = "synthetic";

/// Loads curated golden datasets through the workspace loader.
#[derive(Debug, Clone, Copy, Default)]
pub struct GoldenDatasetProvider;

impl DatasetProvider for GoldenDatasetProvider {
    fn load(&self, request: &DatasetRequest<'_>) -> Result<DatasetSplit> {
        if request.eval_source != EvalSource::Golden {
            return Err(PipelineError::Value(format!(
                "Golden dataset provider cannot serve eval source '{}'",
                request.eval_source.as_str()
            )));
        }
        let Some(path) = request.dataset_path else {
            return Err(PipelineError::Value(
                "--eval-source golden requires --dataset-path".to_owned(),
            ));
        };
        let skill_name = if request.skill.name.is_empty() {
            request.skill_slug
        } else {
            request.skill.name.as_str()
        };
        validate_golden_paths(path)?;
        let seed = seed_i64(request.config.seed)?;
        let dataset = GoldenDatasetLoader::load(path, Some(skill_name), seed, true)
            .map_err(|error| PipelineError::Dataset(error.to_string()))?;
        convert_ingest_dataset(&dataset)
    }

    /// A golden row is labelled `golden` unless it states another origin, so a
    /// row that declares itself `synthetic` was generated, not curated. A
    /// saved synthetic dataset renamed to a golden directory keeps its labels.
    fn is_self_generated(&self, dataset: &DatasetSplit) -> bool {
        Split::ALL.iter().any(|split| {
            dataset
                .split(*split)
                .iter()
                .any(|row| row.source == SYNTHETIC_ROW_SOURCE)
        })
    }
}

fn validate_golden_paths(path: &Path) -> Result<()> {
    let mut candidates = vec![path.to_path_buf()];
    if path.is_dir() {
        if path.join("train.jsonl").exists() {
            candidates.extend(Split::ALL.map(|split| path.join(split.file_name())));
        } else {
            candidates.push(path.join("golden.jsonl"));
        }
    }
    for candidate in candidates {
        if crate::fsutil::has_symlink_component(&candidate) {
            return Err(PipelineError::Value(format!(
                "refusing symlink: {}",
                candidate.display()
            )));
        }
        if candidate.exists()
            && !std::fs::symlink_metadata(&candidate)?.file_type().is_file()
            && candidate != path
        {
            return Err(PipelineError::Value(format!(
                "golden dataset entry is not a regular file: {}",
                candidate.display()
            )));
        }
    }
    Ok(())
}

/// Links and splits caller-supplied examples deterministically.
#[derive(Debug, Clone, Default)]
pub struct RawDatasetProvider {
    examples: Vec<EvalExample>,
}

impl RawDatasetProvider {
    /// Create a provider backed by an in-memory example list.
    pub fn new(examples: Vec<EvalExample>) -> Self {
        Self { examples }
    }
}

impl DatasetProvider for RawDatasetProvider {
    fn load(&self, request: &DatasetRequest<'_>) -> Result<DatasetSplit> {
        validate_ratios(request.config)?;
        let seed = seed_i64(request.config.seed)?;
        if self.examples.is_empty() {
            return Ok(DatasetSplit::default());
        }
        validate_examples_limits(&self.examples)?;
        let linked = link_related_default(&self.examples);
        Ok(split_examples(
            &linked,
            request.config.train_ratio,
            request.config.val_ratio,
            seed,
        ))
    }
}

/// Generates raw synthetic test-case text for a skill document.
pub trait SyntheticGenerator {
    /// Return raw text containing a JSON array of test cases.
    fn generate(
        &self,
        artifact_text: &str,
        artifact_type: &str,
        num_cases: usize,
    ) -> Result<String>;
}

/// Builds, splits, and saves synthetic datasets through the workspace builder.
pub struct SyntheticDatasetProvider {
    generator: Box<dyn SyntheticGenerator>,
}

impl SyntheticDatasetProvider {
    /// Bind a generator implementation.
    pub fn new(generator: impl SyntheticGenerator + 'static) -> Self {
        Self {
            generator: Box::new(generator),
        }
    }
}

impl DatasetProvider for SyntheticDatasetProvider {
    /// Every example is generated from the skill text, so a holdout win on
    /// this dataset says nothing about real tasks.
    fn provenance(&self) -> DatasetProvenance {
        DatasetProvenance::SelfGenerated
    }

    fn load(&self, request: &DatasetRequest<'_>) -> Result<DatasetSplit> {
        if request.eval_source != EvalSource::Synthetic {
            return Err(PipelineError::Value(format!(
                "Synthetic dataset provider cannot serve eval source '{}'",
                request.eval_source.as_str()
            )));
        }
        let save_path = request.dataset_path.map_or_else(
            || default_dataset_path(request.skill_slug),
            Path::to_path_buf,
        );
        validate_dataset_output_paths(&save_path)?;
        let output = self.generator.generate(
            request.skill.raw.as_str(),
            "skill",
            request.config.eval_dataset_size,
        )?;
        let builder = SyntheticDatasetBuilder::new(request.config.clone());
        let dataset = builder
            .generate_from_output(&output)
            .map_err(PipelineError::from)?;
        validate_ingest_dataset_limits(&dataset).map_err(|error| {
            PipelineError::dataset_model("SyntheticDatasetError", error.to_string())
        })?;
        let dataset = convert_ingest_dataset(&dataset)?;
        save_dataset_checked(&save_path, &dataset)?;
        Ok(dataset)
    }
}

fn validate_dataset_output_paths(path: &Path) -> Result<()> {
    let mut candidates = vec![path.to_path_buf()];
    candidates.extend(Split::ALL.map(|split| path.join(split.file_name())));
    candidates.push(path.join("provenance.jsonl"));
    for candidate in candidates {
        if crate::fsutil::has_symlink_component(&candidate) {
            return Err(PipelineError::Value(format!(
                "refusing symlink: {}",
                candidate.display()
            )));
        }
        if candidate != path
            && std::fs::symlink_metadata(&candidate)
                .is_ok_and(|metadata| !metadata.file_type().is_file())
        {
            return Err(PipelineError::Value(format!(
                "dataset output entry is not a regular file: {}",
                candidate.display()
            )));
        }
    }
    if std::fs::symlink_metadata(path).is_ok_and(|metadata| !metadata.file_type().is_dir()) {
        return Err(PipelineError::Value(format!(
            "dataset output is not a directory: {}",
            path.display()
        )));
    }
    Ok(())
}

fn save_dataset_checked(path: &Path, dataset: &DatasetSplit) -> Result<()> {
    crate::fsutil::create_dir_all_checked(path)?;
    for split in Split::ALL {
        let mut text = String::new();
        for example in dataset.split(split) {
            // Python-compatible `json.dumps` formatting: `", "` and `": "`
            // separators with `ensure_ascii` escaping, matching the ingest
            // writer used for golden and session datasets.
            let value = serde_json::to_value(example)?;
            text.push_str(&hermes_evolve_ingest::pyjson::dumps(&value, true, false));
            text.push('\n');
        }
        crate::fsutil::write_atomic(&path.join(split.file_name()), text.as_bytes())?;
    }
    Ok(())
}

/// Imports session history with an injected relevance judge.
pub struct SessionDatasetProvider {
    importers: Importers,
    judge: Arc<dyn RelevanceJudge>,
    max_examples: usize,
}

impl SessionDatasetProvider {
    /// Bind local importers and a relevance judge.
    pub fn new(importers: Importers, judge: Arc<dyn RelevanceJudge>) -> Self {
        Self {
            importers,
            judge,
            max_examples: SESSION_MAX_EXAMPLES,
        }
    }

    /// Override the maximum number of mined examples.
    pub fn with_max_examples(mut self, max_examples: usize) -> Self {
        self.max_examples = max_examples;
        self
    }
}

/// Adapter that lets a trait object drive the generic ingestion entry point.
struct JudgeAdapter<'a>(&'a dyn RelevanceJudge);

impl RelevanceJudge for JudgeAdapter<'_> {
    fn score(&self, request: &ScoringRequest<'_>) -> std::result::Result<String, String> {
        self.0.score(request)
    }

    fn records_budget_failures(&self) -> bool {
        self.0.records_budget_failures()
    }

    fn record_budget_failure(&self, kind: &str, message: &str) {
        self.0.record_budget_failure(kind, message);
    }
}

impl DatasetProvider for SessionDatasetProvider {
    fn load(&self, request: &DatasetRequest<'_>) -> Result<DatasetSplit> {
        if request.eval_source != EvalSource::SessionDb {
            return Err(PipelineError::Value(format!(
                "Session dataset provider cannot serve eval source '{}'",
                request.eval_source.as_str()
            )));
        }
        if self.max_examples > MAX_DATASET_EXAMPLES {
            return Err(PipelineError::Value(format!(
                "session max_examples exceeds maximum of {MAX_DATASET_EXAMPLES}"
            )));
        }
        let output_path = request.dataset_path.map_or_else(
            || default_dataset_path(request.skill_slug),
            Path::to_path_buf,
        );
        validate_dataset_output_paths(&output_path)?;
        let skill_name = if request.skill.name.is_empty() {
            request.skill_slug
        } else {
            request.skill.name.as_str()
        };
        let sources = [
            "claude-code".to_owned(),
            "copilot".to_owned(),
            "hermes".to_owned(),
        ];
        let options = BuildOptions {
            skill_name,
            skill_text: request.skill.raw.as_str(),
            sources: sources.as_slice(),
            output_path: output_path.as_path(),
            model: request.config.eval_model.as_str(),
            max_examples: self.max_examples,
            claude_projects: request.claude_projects,
            write_provenance: true,
            score_saved_task: request.score_saved_task,
        };
        let adapter = JudgeAdapter(self.judge.as_ref());
        let dataset = build_dataset_from_external(&self.importers, &options, &adapter)
            .map_err(PipelineError::from)?;
        convert_ingest_dataset(&dataset)
    }
}

/// Reject datasets that exceed the global example or per-field limits.
pub fn validate_dataset_limits(dataset: &DatasetSplit) -> Result<()> {
    let total = dataset
        .train
        .len()
        .saturating_add(dataset.val.len())
        .saturating_add(dataset.holdout.len());
    if total > MAX_DATASET_EXAMPLES {
        return Err(PipelineError::Value(format!(
            "dataset exceeds maximum of {MAX_DATASET_EXAMPLES} examples"
        )));
    }
    for split in Split::ALL {
        validate_examples_limits(dataset.split(split))?;
    }
    Ok(())
}

/// Reject example slices that exceed the count or field-length limits.
pub(crate) fn validate_examples_limits(examples: &[EvalExample]) -> Result<()> {
    if examples.len() > MAX_DATASET_EXAMPLES {
        return Err(PipelineError::Value(format!(
            "dataset exceeds maximum of {MAX_DATASET_EXAMPLES} examples"
        )));
    }
    for example in examples {
        validate_field("task_input", &example.task_input)?;
        validate_field("expected_behavior", &example.expected_behavior)?;
        validate_field("difficulty", &example.difficulty)?;
        validate_field("category", &example.category)?;
        validate_field("source", &example.source)?;
        validate_field("group", &example.group)?;
        validate_field("case_id", &example.case_id)?;
        validate_field("skill", &example.skill)?;
    }
    Ok(())
}

/// Reject ingest datasets that exceed limits before they are cloned.
fn validate_ingest_dataset_limits(dataset: &IngestDataset) -> Result<()> {
    let total = dataset
        .train
        .len()
        .saturating_add(dataset.val.len())
        .saturating_add(dataset.holdout.len());
    if total > MAX_DATASET_EXAMPLES {
        return Err(PipelineError::Value(format!(
            "dataset exceeds maximum of {MAX_DATASET_EXAMPLES} examples"
        )));
    }
    for examples in [&dataset.train, &dataset.val, &dataset.holdout] {
        for example in examples {
            validate_ingest_example(example)?;
        }
    }
    Ok(())
}

/// Check every string field of one ingest example.
fn validate_ingest_example(example: &IngestExample) -> Result<()> {
    validate_field("task_input", &example.task_input)?;
    validate_field("expected_behavior", &example.expected_behavior)?;
    validate_field("difficulty", &example.difficulty)?;
    validate_field("category", &example.category)?;
    validate_field("source", &example.source)?;
    validate_field("group", &example.group)?;
    validate_field("case_id", &example.case_id)?;
    validate_field("skill", &example.skill)
}

/// Reject one dataset field that exceeds the character cap.
fn validate_field(label: &str, value: &str) -> Result<()> {
    if value.len() <= MAX_FIELD_CHARS {
        return Ok(());
    }
    let exceeds = value
        .chars()
        .take(MAX_FIELD_CHARS.saturating_add(1))
        .count()
        > MAX_FIELD_CHARS;
    if exceeds {
        return Err(PipelineError::Value(format!(
            "dataset field {label} exceeds maximum length of {MAX_FIELD_CHARS} characters"
        )));
    }
    Ok(())
}

/// Identity of one independent holdout inference unit.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HoldoutUnit {
    /// Examples sharing an explicit conversation group vote as one unit.
    Group(String),
    /// An ungrouped example votes on its own.
    Example {
        /// Split containing the example.
        split: Split,
        /// Zero-based position within its split.
        index: usize,
    },
}

/// Validate holdout independence and return one key per holdout example.
///
/// Every example needs a non-blank task and rubric, normalized tasks must be
/// unique across all splits, and an explicit conversation group may not appear
/// in more than one split.
pub fn holdout_units(dataset: &DatasetSplit) -> Result<Vec<HoldoutUnit>> {
    validate_dataset_limits(dataset)?;
    let mut tasks = BTreeSet::new();
    let mut groups: BTreeMap<HoldoutUnit, Split> = BTreeMap::new();
    let mut units = Vec::new();
    for split in Split::ALL {
        for (index, row) in dataset.split(split).iter().enumerate() {
            if row.task_input.trim().is_empty() || row.expected_behavior.trim().is_empty() {
                return Err(PipelineError::Value(
                    "Every example needs a task and rubric".to_owned(),
                ));
            }
            let task = task_vote_key(&row.task_input);
            if !tasks.insert(task) {
                return Err(PipelineError::Value(
                    "Repeated task; deduplicate the dataset before scoring".to_owned(),
                ));
            }
            let key = if row.group.is_empty() {
                HoldoutUnit::Example { split, index }
            } else {
                HoldoutUnit::Group(row.group.clone())
            };
            match groups.get(&key) {
                Some(seen) if *seen != split => {
                    return Err(PipelineError::Value(
                        "A conversation occurs in multiple splits".to_owned(),
                    ));
                }
                Some(_) => {}
                None => {
                    groups.insert(key.clone(), split);
                }
            }
            if split == Split::Holdout {
                units.push(key);
            }
        }
    }
    Ok(units)
}

/// Average paired scores within each inference unit, preserving first-seen order.
pub fn unit_means(units: &[HoldoutUnit], scores: &[f64]) -> Result<Vec<f64>> {
    if units.len() != scores.len() {
        return Err(PipelineError::Value(
            "holdout units and scores must have the same length".to_owned(),
        ));
    }
    if units.len() > MAX_DATASET_EXAMPLES {
        return Err(PipelineError::Value(format!(
            "dataset exceeds maximum of {MAX_DATASET_EXAMPLES} examples"
        )));
    }
    let mut order: Vec<HoldoutUnit> = Vec::new();
    let mut buckets: BTreeMap<HoldoutUnit, Vec<f64>> = BTreeMap::new();
    for (unit, score) in units.iter().zip(scores) {
        if !score.is_finite() {
            return Err(PipelineError::Value(
                "holdout scores must be finite".to_owned(),
            ));
        }
        if !buckets.contains_key(unit) {
            order.push(unit.clone());
        }
        buckets.entry(unit.clone()).or_default().push(*score);
    }
    let mut means = Vec::with_capacity(order.len());
    for unit in &order {
        if let Some(values) = buckets.get(unit) {
            means.push(mean_finite(values)?);
        }
    }
    Ok(means)
}

/// Average exact paired scores within each inference unit without rounding ties.
pub fn exact_unit_means(units: &[HoldoutUnit], scores: &[Fraction]) -> Result<Vec<Fraction>> {
    if units.len() != scores.len() {
        return Err(PipelineError::Value(
            "holdout units and scores must have the same length".to_owned(),
        ));
    }
    if units.len() > MAX_DATASET_EXAMPLES {
        return Err(PipelineError::Value(format!(
            "dataset exceeds maximum of {MAX_DATASET_EXAMPLES} examples"
        )));
    }
    let mut order: Vec<HoldoutUnit> = Vec::new();
    let mut buckets: BTreeMap<HoldoutUnit, Vec<Fraction>> = BTreeMap::new();
    for (unit, score) in units.iter().zip(scores) {
        let values = buckets.entry(unit.clone()).or_default();
        if values.is_empty() {
            order.push(unit.clone());
        }
        values.push(score.clone());
    }
    let mut means = Vec::with_capacity(order.len());
    for unit in &order {
        if let Some(values) = buckets.get(unit) {
            let mean = Fraction::mean(values).ok_or_else(|| {
                PipelineError::Value("cannot average an empty score list".to_owned())
            })?;
            means.push(mean);
        }
    }
    Ok(means)
}

/// Reject hard cross-split leakage while ignoring near-duplicate warnings.
pub fn audit_dataset(dataset: &DatasetSplit) -> Result<()> {
    validate_dataset_limits(dataset)?;
    let findings = audit_leakage(dataset, NEAR_DUPLICATE_THRESHOLD)?;
    let errors = leakage_errors(&findings);
    if errors.is_empty() {
        return Ok(());
    }
    let preview = errors
        .iter()
        .take(3)
        .map(|finding| format!("{} {}", finding.kind, finding.key))
        .collect::<Vec<_>>()
        .join(", ");
    Err(PipelineError::Dataset(format!(
        "train/val/holdout leak: [{preview}]"
    )))
}

/// Count near-duplicate task pairs shared by each pair of splits.
///
/// The counts are advisory only: they never remove examples or block a run,
/// but they are recorded in the run metrics for review.
pub fn split_overlap_counts(dataset: &DatasetSplit) -> Result<BTreeMap<String, u64>> {
    let findings = audit_leakage(dataset, NEAR_DUPLICATE_THRESHOLD)?;
    let mut counts = BTreeMap::from([
        ("train/val".to_owned(), 0_u64),
        ("train/holdout".to_owned(), 0_u64),
        ("val/holdout".to_owned(), 0_u64),
    ]);
    for finding in findings
        .iter()
        .filter(|finding| finding.kind == KIND_NEAR_DUPLICATE)
    {
        let Some(pair) = split_pair_name(&finding.splits) else {
            continue;
        };
        if let Some(count) = counts.get_mut(&pair) {
            *count = count.saturating_add(1);
        }
    }
    Ok(counts)
}

/// Canonical `left/right` name of a two-split pair.
fn split_pair_name(splits: &[String]) -> Option<String> {
    let mut names: Vec<&str> = splits.iter().map(String::as_str).collect();
    if names.len() != 2 {
        return None;
    }
    names.sort_unstable();
    match (names[0], names[1]) {
        ("train", "val") => Some("train/val".to_owned()),
        ("holdout", "train") => Some("train/holdout".to_owned()),
        ("holdout", "val") => Some("val/holdout".to_owned()),
        _ => None,
    }
}

/// Return the default save directory for a skill slug.
fn default_dataset_path(skill_slug: &str) -> PathBuf {
    Path::new("datasets").join("skills").join(skill_slug)
}

/// Validate split ratios before passing them to the splitter.
fn validate_ratios(config: &EvolutionConfig) -> Result<()> {
    for (label, ratio) in [
        ("train_ratio", config.train_ratio),
        ("val_ratio", config.val_ratio),
        ("holdout_ratio", config.holdout_ratio),
    ] {
        if !ratio.is_finite() || !(0.0..=1.0).contains(&ratio) {
            return Err(PipelineError::Value(format!(
                "{label} must be a finite value in [0, 1]"
            )));
        }
    }
    Ok(())
}

/// Convert an ingestion example into the canonical dataset record.
fn convert_ingest_example(example: &IngestExample) -> EvalExample {
    EvalExample {
        task_input: example.task_input.clone(),
        expected_behavior: example.expected_behavior.clone(),
        difficulty: example.difficulty.clone(),
        category: example.category.clone(),
        source: example.source.clone(),
        group: example.group.clone(),
        case_id: example.case_id.clone(),
        skill: example.skill.clone(),
    }
}

/// Convert an ingestion dataset into the canonical split container.
fn convert_ingest_dataset(dataset: &IngestDataset) -> Result<DatasetSplit> {
    validate_ingest_dataset_limits(dataset)?;
    Ok(DatasetSplit {
        train: dataset.train.iter().map(convert_ingest_example).collect(),
        val: dataset.val.iter().map(convert_ingest_example).collect(),
        holdout: dataset.holdout.iter().map(convert_ingest_example).collect(),
    })
}
