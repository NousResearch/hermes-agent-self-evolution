//! Evaluation dataset generation, golden-case loading, leakage auditing, and
//! diverse sampling.
//!
//! Ports `evolution.core.dataset_builder` without any runtime Python or model
//! client dependency. Synthetic generation accepts a caller-supplied generator
//! closure so the crate remains deterministic and offline-testable.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::io;
use std::path::Path;
use std::sync::OnceLock;

use hermes_evolve_core::EvolutionError;
use hermes_evolve_core::PyRandom;
use hermes_evolve_core::config::EvolutionConfig;
use regex::Regex;
use serde_json::{Map, Value};

use crate::error::{IngestError, Result};
use crate::pyjson;
use crate::session_import::{contains_extra_secret, contains_primary_secret, scrub_for_dataset};
use crate::util::{
    byte_prefix, char_count, clamp_split_ratios, count_to_f64, f64_to_count, is_word_or_hyphen,
    json_f64, json_usize, next_after_toward_zero, read_bounded_string,
    read_regular_string_no_follow, reject_symlink_components, round_decimals,
    strip_control_characters, u64_like,
};

/// Valid difficulty labels for an evaluation example.
pub const VALID_DIFFICULTIES: [&str; 3] = ["easy", "medium", "hard"];

/// Token Jaccard threshold at or above which two inputs are near-duplicates.
pub const NEAR_DUPLICATE: f64 = 0.9;

/// Maximum bytes of free-form JSON output scanned before giving up.
pub const MAX_JSON_SCAN_BYTES: usize = 1024 * 1024;

/// Maximum delimiter positions retried while extracting JSON from model output.
pub const MAX_JSON_RETRY_ATTEMPTS: usize = 64;

/// Maximum token-set comparisons performed by near-pair joins or deduplication.
pub const MAX_NEAR_PAIR_COMPARISONS: usize = 2_000_000;

/// Maximum near-duplicate pairs returned by [`near_pairs`].
///
/// Large enough for dense clusters (a 46-row cluster is 1,035 pairs) while
/// staying bounded; comparison work is independently capped by
/// [`MAX_NEAR_PAIR_COMPARISONS`].
pub const MAX_NEAR_PAIRS: usize = 250_000;

/// Maximum examples accepted by [`diversity_report`].
pub const MAX_DIVERSITY_ITEMS: usize = 2_000;

/// Maximum case-reference pairs collected while indexing one corpus.
pub const MAX_CASE_REFERENCES: usize = 1_000_000;

/// Maximum special case-ID candidate probes attempted for one corpus.
pub const MAX_SPECIAL_ID_PROBES: usize = 2_000_000;

fn cap_exceeded(kind: &str, limit: usize) -> IngestError {
    IngestError::Validation(format!("{kind} limit of {limit} exceeded"))
}

fn ensure_not_symlink(path: &Path) -> Result<()> {
    let Err(error) = reject_symlink_components(path) else {
        return Ok(());
    };
    if error.kind() == io::ErrorKind::InvalidInput {
        return Err(IngestError::Validation(error.to_string()));
    }
    if error.kind() == io::ErrorKind::NotFound {
        return Ok(());
    }
    Err(IngestError::Io(error))
}

fn core_error_to_ingest(error: EvolutionError) -> IngestError {
    match error {
        EvolutionError::Value(message)
        | EvolutionError::InvalidSeed(message)
        | EvolutionError::InvalidRange(message) => IngestError::Validation(message),
        EvolutionError::FileNotFound(message) => IngestError::FileNotFound(message),
        EvolutionError::Io(error) => IngestError::Io(error),
        EvolutionError::Json(error) => IngestError::Json(error),
    }
}

// ── Example records and dataset container ─────────────────────────────────

/// A single evaluation example.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalExample {
    /// What the user asks.
    pub task_input: String,
    /// Rubric describing what a good response looks like.
    pub expected_behavior: String,
    /// Difficulty label (`easy`, `medium`, or `hard`).
    pub difficulty: String,
    /// Category used for stratified evaluation.
    pub category: String,
    /// Source identifier (`synthetic`, `sessiondb`, `golden`, or importer).
    pub source: String,
    /// Examples sharing a group always land in the same split.
    pub group: String,
    /// Stable identifier for curated golden cases.
    pub case_id: String,
    /// Skill association for curated golden cases.
    pub skill: String,
}

impl Default for EvalExample {
    fn default() -> Self {
        Self {
            task_input: String::new(),
            expected_behavior: String::new(),
            difficulty: "medium".to_owned(),
            category: "general".to_owned(),
            source: "synthetic".to_owned(),
            group: String::new(),
            case_id: String::new(),
            skill: String::new(),
        }
    }
}

impl EvalExample {
    /// Creates an example with the required prompt and rubric fields.
    pub fn new(task_input: impl Into<String>, expected_behavior: impl Into<String>) -> Self {
        Self {
            task_input: task_input.into(),
            expected_behavior: expected_behavior.into(),
            ..Self::default()
        }
    }

    /// Sets the difficulty label.
    #[must_use]
    pub fn with_difficulty(mut self, difficulty: impl Into<String>) -> Self {
        self.difficulty = difficulty.into();
        self
    }

    /// Sets the category.
    #[must_use]
    pub fn with_category(mut self, category: impl Into<String>) -> Self {
        self.category = category.into();
        self
    }

    /// Sets the source identifier.
    #[must_use]
    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source = source.into();
        self
    }

    /// Sets the split group.
    #[must_use]
    pub fn with_group(mut self, group: impl Into<String>) -> Self {
        self.group = group.into();
        self
    }

    /// Sets the curated case identifier.
    #[must_use]
    pub fn with_case_id(mut self, case_id: impl Into<String>) -> Self {
        self.case_id = case_id.into();
        self
    }

    /// Sets the skill association.
    #[must_use]
    pub fn with_skill(mut self, skill: impl Into<String>) -> Self {
        self.skill = skill.into();
        self
    }

    /// Serializes the example the way `EvalExample.to_dict()` does.
    pub fn to_dict(&self) -> Value {
        let mut map = Map::new();
        map.insert(
            "task_input".to_owned(),
            Value::String(self.task_input.clone()),
        );
        map.insert(
            "expected_behavior".to_owned(),
            Value::String(self.expected_behavior.clone()),
        );
        map.insert(
            "difficulty".to_owned(),
            Value::String(self.difficulty.clone()),
        );
        map.insert("category".to_owned(), Value::String(self.category.clone()));
        map.insert("source".to_owned(), Value::String(self.source.clone()));
        if !self.group.is_empty() {
            map.insert("group".to_owned(), Value::String(self.group.clone()));
        }
        if !self.case_id.is_empty() {
            map.insert("case_id".to_owned(), Value::String(self.case_id.clone()));
        }
        if !self.skill.is_empty() {
            map.insert("skill".to_owned(), Value::String(self.skill.clone()));
        }
        Value::Object(map)
    }

    /// Builds an example from a JSON object, ignoring unknown keys.
    pub fn from_dict(value: &Value) -> Result<Self> {
        let Some(object) = value.as_object() else {
            return Err(IngestError::Validation(
                "EvalExample requires a JSON object".to_owned(),
            ));
        };
        let required = |key: &str| -> Result<String> {
            match object.get(key) {
                Some(Value::String(text)) => Ok(text.clone()),
                Some(_) => Err(IngestError::Validation(format!(
                    "EvalExample field {key} must be a string"
                ))),
                None => Err(IngestError::Validation(format!(
                    "EvalExample missing field {key}"
                ))),
            }
        };
        let optional = |key: &str, default: &str| -> Result<String> {
            match object.get(key) {
                None | Some(Value::Null) => Ok(default.to_owned()),
                Some(Value::String(text)) => Ok(text.clone()),
                Some(_) => Err(IngestError::Validation(format!(
                    "EvalExample field {key} must be a string"
                ))),
            }
        };
        Ok(Self {
            task_input: required("task_input")?,
            expected_behavior: required("expected_behavior")?,
            difficulty: optional("difficulty", "medium")?,
            category: optional("category", "general")?,
            source: optional("source", "synthetic")?,
            group: optional("group", "")?,
            case_id: optional("case_id", "")?,
            skill: optional("skill", "")?,
        })
    }

    /// Stable key used to look up per-example provenance without object identity.
    pub fn provenance_key(&self) -> String {
        let mut key = String::new();
        key.push_str(&self.source);
        key.push('\0');
        key.push_str(&self.group);
        key.push('\0');
        key.push_str(&self.task_input);
        key.push('\0');
        key.push_str(&self.expected_behavior);
        key
    }
}

/// Train/val/holdout split of evaluation examples.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EvalDataset {
    /// Training split.
    pub train: Vec<EvalExample>,
    /// Validation split.
    pub val: Vec<EvalExample>,
    /// Holdout split.
    pub holdout: Vec<EvalExample>,
}

impl EvalDataset {
    /// Returns all examples in train, val, holdout order.
    pub fn all_examples(&self) -> Vec<EvalExample> {
        let mut all = Vec::with_capacity(self.train.len() + self.val.len() + self.holdout.len());
        all.extend(self.train.iter().cloned());
        all.extend(self.val.iter().cloned());
        all.extend(self.holdout.iter().cloned());
        all
    }

    /// Returns one split by name (`train`, `val`, or `holdout`).
    pub fn split(&self, name: &str) -> Option<&[EvalExample]> {
        match name {
            "train" => Some(&self.train),
            "val" => Some(&self.val),
            "holdout" => Some(&self.holdout),
            _ => None,
        }
    }

    /// Saves dataset splits to JSONL files, creating the directory if needed.
    pub fn save(&self, path: &Path) -> Result<()> {
        ensure_not_symlink(path)?;
        fs::create_dir_all(path)?;
        for (name, split) in [
            ("train", &self.train),
            ("val", &self.val),
            ("holdout", &self.holdout),
        ] {
            let mut buffer = String::new();
            for example in split {
                buffer.push_str(&pyjson::dumps(&example.to_dict(), true, false));
                buffer.push('\n');
            }
            let target = path.join(format!("{name}.jsonl"));
            hermes_evolve_core::fs::write_atomic(&target, buffer.as_bytes())
                .map_err(core_error_to_ingest)?;
        }
        Ok(())
    }

    /// Loads dataset splits from JSONL files, ignoring missing split files.
    pub fn load(path: &Path) -> Result<Self> {
        if let Err(error) = reject_symlink_components(path)
            && error.kind() != io::ErrorKind::NotFound
        {
            return Err(IngestError::Io(error));
        }
        let mut dataset = Self::default();
        for split_name in ["train", "val", "holdout"] {
            let split_file = path.join(format!("{split_name}.jsonl"));
            let Some(text) =
                read_regular_string_no_follow(&split_file, crate::util::MAX_FILE_BYTES)?
            else {
                continue;
            };
            let mut examples = Vec::new();
            for (index, line) in hermes_evolve_text::frontmatter::split_lines(&text)
                .into_iter()
                .enumerate()
            {
                if line.trim().is_empty() {
                    continue;
                }
                validate_json_numbers(&split_file, index + 1, line)?;
                let value: Value = serde_json::from_str(line)?;
                examples.push(EvalExample::from_dict(&value)?);
            }
            match split_name {
                "train" => dataset.train = examples,
                "val" => dataset.val = examples,
                _ => dataset.holdout = examples,
            }
        }
        Ok(dataset)
    }
}

/// Deterministic, group-aware train/val/holdout split.
///
/// Non-finite or out-of-range ratios are clamped to `[0, 1]`, and the
/// validation share is capped so train plus val never exceeds one.
pub fn split_examples(
    examples: &[EvalExample],
    train_ratio: f64,
    val_ratio: f64,
    seed: i64,
) -> EvalDataset {
    let (train_ratio, val_ratio) = clamp_split_ratios(train_ratio, val_ratio);
    let mut groups: BTreeMap<String, Vec<EvalExample>> = BTreeMap::new();
    for (index, example) in examples.iter().enumerate() {
        let key = if example.group.is_empty() {
            format!("__example_{index}")
        } else {
            format!("group:{}", example.group)
        };
        groups.entry(key).or_default().push(example.clone());
    }
    let mut ordered: Vec<Vec<EvalExample>> = groups.into_values().collect();
    let mut rng = PyRandom::from_seed_i64(seed);
    rng.shuffle(&mut ordered);
    ordered.sort_by_key(|group| std::cmp::Reverse(group.len()));

    let mut dataset = EvalDataset::default();
    let n = examples.len();
    let holdout_ratio = 0.0_f64.max(1.0 - train_ratio - val_ratio);
    let targets = [
        count_to_f64(n) * train_ratio,
        count_to_f64(n) * val_ratio,
        count_to_f64(n) * holdout_ratio,
    ];
    for (slot, group) in ordered.iter().take(3).enumerate() {
        match slot {
            0 => dataset.train.extend(group.iter().cloned()),
            1 => dataset.val.extend(group.iter().cloned()),
            _ => dataset.holdout.extend(group.iter().cloned()),
        }
    }
    for group in ordered.iter().skip(3) {
        let sizes = [
            dataset.train.len(),
            dataset.val.len(),
            dataset.holdout.len(),
        ];
        let mut best = 0usize;
        let mut best_value = targets[0] - count_to_f64(sizes[0]);
        for (slot, (target, size)) in targets.iter().zip(sizes).enumerate().skip(1) {
            let value = *target - count_to_f64(size);
            if value > best_value {
                best = slot;
                best_value = value;
            }
        }
        match best {
            0 => dataset.train.extend(group.iter().cloned()),
            1 => dataset.val.extend(group.iter().cloned()),
            _ => dataset.holdout.extend(group.iter().cloned()),
        }
    }
    dataset
}

// ── Synthetic generation parsing ──────────────────────────────────────────

const CASE_LIST_KEYS: [&str; 5] = ["test_cases", "cases", "examples", "items", "data"];

fn looks_like_case(map: &Map<String, Value>) -> bool {
    map.contains_key("task_input") || map.contains_key("expected_behavior")
}

/// Unwraps one decoded JSON value into a list of raw cases, or `None`.
pub fn cases_from_value(value: &Value) -> Option<Vec<Value>> {
    match value {
        Value::Array(items) => {
            if items.is_empty() || items.iter().any(Value::is_object) {
                Some(items.clone())
            } else {
                None
            }
        }
        Value::Object(map) => {
            if looks_like_case(map) {
                return Some(vec![value.clone()]);
            }
            for key in CASE_LIST_KEYS {
                if let Some(Value::Array(items)) = map.get(key) {
                    return Some(items.clone());
                }
            }
            for item in map.values() {
                if let Value::Array(items) = item
                    && items
                        .iter()
                        .any(|candidate| candidate.as_object().is_some_and(looks_like_case))
                {
                    return Some(items.clone());
                }
            }
            None
        }
        _ => None,
    }
}

/// Pulls a JSON array of test cases out of free-form LLM output.
pub fn extract_json_array(text: &str) -> Option<Vec<Value>> {
    let scan = byte_prefix(text, MAX_JSON_SCAN_BYTES);
    if scan.trim().is_empty() {
        return None;
    }
    let mut skip_until = 0usize;
    let mut attempts = 0usize;
    for (index, character) in scan.char_indices() {
        if index < skip_until || (character != '[' && character != '{') {
            continue;
        }
        if attempts >= MAX_JSON_RETRY_ATTEMPTS {
            break;
        }
        attempts += 1;
        let mut stream = serde_json::Deserializer::from_str(&scan[index..]).into_iter::<Value>();
        let Some(Ok(value)) = stream.next() else {
            continue;
        };
        let end = index + stream.byte_offset();
        if let Some(cases) = cases_from_value(&value) {
            return Some(cases);
        }
        skip_until = end;
    }
    None
}

fn as_text(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(text)) => text.trim().to_owned(),
        _ => String::new(),
    }
}

/// Redact home paths and e-mail addresses and drop control characters from
/// generated text before it can be persisted.
fn sanitize_generated_text(text: &str) -> String {
    scrub_for_dataset(&strip_control_characters(text))
        .trim()
        .to_owned()
}

/// Report whether generated text still contains a credential after redaction.
fn generated_text_has_secret(text: &str) -> bool {
    contains_primary_secret(text) || contains_extra_secret(text)
}

/// Parses generated `test_cases` JSON into deduplicated synthetic examples.
pub fn parse_synthetic_examples(output: &str) -> Result<Vec<EvalExample>> {
    let Some(cases) = extract_json_array(output) else {
        return Err(IngestError::Validation(
            "Could not parse test cases from LLM output".to_owned(),
        ));
    };
    let mut examples = Vec::new();
    for case in cases {
        let Some(object) = case.as_object() else {
            continue;
        };
        let task_input = sanitize_generated_text(&as_text(object.get("task_input")));
        let expected_behavior = sanitize_generated_text(&as_text(object.get("expected_behavior")));
        if task_input.is_empty() || expected_behavior.is_empty() {
            continue;
        }
        if generated_text_has_secret(&task_input) || generated_text_has_secret(&expected_behavior) {
            continue;
        }
        if matches!(
            object.get("group"),
            Some(value) if !value.is_null() && !value.is_string()
        ) {
            return Err(IngestError::Validation(
                "Synthetic case group must be a string".to_owned(),
            ));
        }
        let difficulty_raw =
            sanitize_generated_text(&as_text(object.get("difficulty"))).to_lowercase();
        let difficulty = if VALID_DIFFICULTIES.contains(&difficulty_raw.as_str()) {
            difficulty_raw
        } else {
            "medium".to_owned()
        };
        let category_raw = sanitize_generated_text(&as_text(object.get("category")));
        let category = if category_raw.is_empty() {
            "general".to_owned()
        } else {
            category_raw
        };
        let group = sanitize_generated_text(&as_text(object.get("group")));
        if generated_text_has_secret(&category) || generated_text_has_secret(&group) {
            continue;
        }
        examples.push(EvalExample {
            task_input,
            expected_behavior,
            difficulty,
            category,
            source: "synthetic".to_owned(),
            group,
            ..EvalExample::default()
        });
    }
    if examples.is_empty() {
        return Err(IngestError::Validation(
            "LLM returned no usable test cases (each needs task_input and expected_behavior)"
                .to_owned(),
        ));
    }
    let examples = link_related(&examples, Some(NEAR_DUPLICATE))?;
    dedupe_near_duplicates(&examples, NEAR_DUPLICATE)
}

/// Generates a synthetic dataset from a caller-supplied model generator.
#[derive(Debug, Clone)]
pub struct SyntheticDatasetBuilder {
    /// Evolution configuration supplying dataset size and split ratios.
    pub config: EvolutionConfig,
}

impl SyntheticDatasetBuilder {
    /// Creates a builder backed by the supplied configuration.
    pub fn new(config: EvolutionConfig) -> Self {
        Self { config }
    }

    /// Calls `generator` and converts its `test_cases` output into a split dataset.
    pub fn generate<F>(
        &self,
        artifact_text: &str,
        artifact_type: &str,
        num_cases: Option<usize>,
        generator: F,
    ) -> Result<EvalDataset>
    where
        F: FnOnce(&str, &str, usize) -> Result<String>,
    {
        let n = num_cases
            .filter(|count| *count != 0)
            .unwrap_or(self.config.eval_dataset_size);
        let output = generator(artifact_text, artifact_type, n)?;
        self.generate_from_output(&output)
    }

    /// Converts already-generated model output into a split dataset.
    pub fn generate_from_output(&self, test_cases_output: &str) -> Result<EvalDataset> {
        let examples =
            parse_synthetic_examples(test_cases_output).map_err(|error| match error {
                IngestError::Validation(message) => IngestError::SyntheticDataset(message),
                other => other,
            })?;
        Ok(split_examples(
            &examples,
            self.config.train_ratio,
            self.config.val_ratio,
            0,
        ))
    }
}

// ── Structured (golden) cases ─────────────────────────────────────────────

fn python_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(number) if number.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

fn nonempty(value: Option<&Value>) -> bool {
    match value {
        Some(Value::String(text)) => !text.trim().is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
        _ => false,
    }
}

fn render_value(value: &Value) -> String {
    match value {
        Value::String(text) => text.trim().to_owned(),
        other => pyjson::dumps(other, false, true),
    }
}

fn render_rubric(value: &Value, title: &str) -> String {
    match value {
        Value::String(text) => format!("{title}: {}", text.trim()),
        Value::Array(items) => {
            let mut lines = vec![format!("{title}:")];
            for item in items {
                lines.push(format!("- {}", render_value(item)));
            }
            lines.join("\n")
        }
        Value::Object(map) => {
            let mut lines = vec![format!("{title}:")];
            for (key, item) in map {
                let label = match key.as_str() {
                    "must_include" => Some("Must include"),
                    "must_avoid" => Some("Must avoid"),
                    "criteria" => Some("Criteria"),
                    _ => None,
                };
                if let Some(label) = label
                    && let Value::Array(entries) = item
                {
                    lines.push(format!("{label}:"));
                    for entry in entries {
                        lines.push(format!("  - {}", render_value(entry)));
                    }
                    continue;
                }
                lines.push(format!("- {key}: {}", render_value(item)));
            }
            lines.join("\n")
        }
        other => format!("{title}: {}", render_value(other)),
    }
}

fn iter_string_items(value: Option<&Value>) -> Vec<String> {
    let Some(value) = value else {
        return Vec::new();
    };
    if !crate::util::is_truthy(value) {
        return Vec::new();
    }
    match value {
        Value::Array(items) => items
            .iter()
            .filter_map(Value::as_str)
            .map(|item| item.trim().to_lowercase())
            .collect(),
        Value::String(text) => text
            .chars()
            .map(|character| character.to_string().trim().to_lowercase())
            .collect(),
        Value::Object(map) => map.keys().map(|key| key.trim().to_lowercase()).collect(),
        _ => Vec::new(),
    }
}

fn python_list_repr(items: &[String]) -> String {
    let rendered: Vec<String> = items
        .iter()
        .map(|item| format!("'{}'", item.replace('\\', "\\\\").replace('\'', "\\'")))
        .collect();
    format!("[{}]", rendered.join(", "))
}

fn text_field(
    object: &Map<String, Value>,
    name: &str,
    default: &str,
    where_: &str,
) -> Result<String> {
    match object.get(name) {
        None | Some(Value::Null) => Ok(default.to_owned()),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                Ok(default.to_owned())
            } else {
                Ok(trimmed.to_owned())
            }
        }
        Some(_) => Err(IngestError::GoldenCase(format!(
            "{where_}: {name} must be a string"
        ))),
    }
}

/// Converts one golden row into an [`EvalExample`], or returns a golden-case error.
#[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
pub fn normalize_case(row: &Value, where_: &str) -> Result<EvalExample> {
    let Some(object) = row.as_object() else {
        return Err(IngestError::GoldenCase(format!(
            "{where_}: expected a JSON object, got {}",
            python_type_name(row)
        )));
    };
    let task = object.get("task_input").or_else(|| object.get("input"));
    if !nonempty(task) {
        return Err(IngestError::GoldenCase(format!(
            "{where_}: missing task_input/input"
        )));
    }
    let task_text = match task.unwrap_or(&Value::Null) {
        Value::String(text) => text.trim().to_owned(),
        other => pyjson::dumps(other, false, false),
    };
    let expected = object
        .get("expected_behavior")
        .or_else(|| object.get("expected"))
        .filter(|value| !value.is_null());
    let judge = object.get("judge").filter(|value| !value.is_null());
    for (name, value) in [("expected", expected), ("judge", judge)] {
        if let Some(value) = value
            && !matches!(value, Value::String(_) | Value::Object(_) | Value::Array(_))
        {
            return Err(IngestError::GoldenCase(format!(
                "{where_}: {name} must be a string, object or list"
            )));
        }
    }
    if !nonempty(expected) && !nonempty(judge) {
        return Err(IngestError::GoldenCase(format!(
            "{where_}: missing expected_behavior/expected/judge"
        )));
    }
    if let Some(Value::Object(expected_object)) = expected {
        let include: BTreeSet<String> = iter_string_items(expected_object.get("must_include"))
            .into_iter()
            .collect();
        let avoid: BTreeSet<String> = iter_string_items(expected_object.get("must_avoid"))
            .into_iter()
            .collect();
        let both: Vec<String> = include.intersection(&avoid).cloned().collect();
        if !both.is_empty() {
            return Err(IngestError::GoldenCase(format!(
                "{where_}: must_include and must_avoid contradict: {}",
                python_list_repr(&both)
            )));
        }
    }
    let mut judge_value = judge;
    if let Some(Value::String(expected_text)) = expected {
        let stripped = expected_text.trim_start();
        if stripped.starts_with("exact:") || stripped.starts_with("json:") {
            if nonempty(judge_value) {
                return Err(IngestError::GoldenCase(format!(
                    "{where_}: separate exact: or json: answers from judge criteria"
                )));
            }
            judge_value = None;
        }
    }
    let rubric = if let (Some(Value::String(expected_text)), None) = (expected, judge_value) {
        expected_text.trim().to_owned()
    } else {
        let mut parts = Vec::new();
        if nonempty(expected)
            && let Some(value) = expected
        {
            parts.push(render_rubric(value, "Expected"));
        }
        if nonempty(judge_value)
            && let Some(value) = judge_value
        {
            parts.push(render_rubric(value, "Judge"));
        }
        parts.join("\n\n")
    };
    let difficulty = text_field(object, "difficulty", "medium", where_)?.to_lowercase();
    if !VALID_DIFFICULTIES.contains(&difficulty.as_str()) {
        return Err(IngestError::GoldenCase(format!(
            "{where_}: difficulty must be one of ('easy', 'medium', 'hard'), got '{}'",
            difficulty.replace('\\', "\\\\").replace('\'', "\\'")
        )));
    }
    let mut category = text_field(object, "category", "", where_)?;
    if category.is_empty()
        && let Some(Value::Object(expected_object)) = expected
        && let Some(Value::String(expected_category)) = expected_object.get("category")
    {
        expected_category.trim().clone_into(&mut category);
    }
    let source = text_field(object, "source", "golden", where_)?;
    let group = text_field(object, "group", "", where_)?;
    let id = text_field(object, "id", "", where_)?;
    let case_id = if id.is_empty() {
        text_field(object, "case_id", "", where_)?
    } else {
        id
    };
    let skill = text_field(object, "skill", "", where_)?;
    Ok(EvalExample {
        task_input: task_text,
        expected_behavior: rubric,
        difficulty,
        category: if category.is_empty() {
            "general".to_owned()
        } else {
            category
        },
        source,
        group,
        case_id,
        skill,
    })
}

fn validate_number_token(path: &Path, lineno: usize, token: &str) -> Result<()> {
    if token.contains(['.', 'e', 'E']) {
        match token.parse::<f64>() {
            Ok(value) if !value.is_finite() => {
                return Err(IngestError::GoldenCase(format!(
                    "{}:{lineno}: numeric literal {token} is not finite",
                    path.display()
                )));
            }
            Ok(_) => return Ok(()),
            Err(_) => {
                let body = token.strip_prefix('-').unwrap_or(token);
                if body.bytes().any(|byte| byte.is_ascii_digit()) {
                    return Err(IngestError::GoldenCase(format!(
                        "{}:{lineno}: numeric literal {token} is not finite or out of range",
                        path.display()
                    )));
                }
                return Ok(());
            }
        }
    }
    let digits = token.strip_prefix('-').unwrap_or(token);
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Ok(());
    }
    let in_range = if token.starts_with('-') {
        token.parse::<i64>().is_ok()
    } else {
        token.parse::<u64>().is_ok()
    };
    if in_range {
        return Ok(());
    }
    Err(IngestError::GoldenCase(format!(
        "{}:{lineno}: integer literal {token} is outside the exact 64-bit range",
        path.display()
    )))
}

fn validate_json_numbers(path: &Path, lineno: usize, line: &str) -> Result<()> {
    let bytes = line.as_bytes();
    let mut index = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    while index < bytes.len() {
        let byte = bytes[index];
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            index += 1;
            continue;
        }
        if byte == b'"' {
            in_string = true;
            index += 1;
            continue;
        }
        if byte == b'-' || byte.is_ascii_digit() {
            let start = index;
            index += 1;
            while index < bytes.len() {
                let next = bytes[index];
                if next.is_ascii_digit() || matches!(next, b'.' | b'e' | b'E' | b'+' | b'-') {
                    index += 1;
                } else {
                    break;
                }
            }
            validate_number_token(path, lineno, &line[start..index])?;
            continue;
        }
        index += 1;
    }
    Ok(())
}

/// Reads JSONL rows with a 64 MiB file cap. Without `serde_json`'s
/// `arbitrary_precision` feature, integers are exact only within
/// `i64::MIN..=u64::MAX`; oversized integer literals and non-finite float
/// overflows are rejected rather than silently rounded.
fn read_jsonl(path: &Path) -> Result<Vec<(usize, Value)>> {
    let text = read_bounded_string(path, crate::util::MAX_FILE_BYTES)?;
    let mut rows = Vec::new();
    for (index, line) in hermes_evolve_text::frontmatter::split_lines(&text)
        .into_iter()
        .enumerate()
    {
        let lineno = index + 1;
        if line.trim().is_empty() {
            continue;
        }
        validate_json_numbers(path, lineno, line)?;
        match serde_json::from_str::<Value>(line) {
            Ok(value) => rows.push((lineno, value)),
            Err(error) => {
                return Err(IngestError::GoldenCase(format!(
                    "{}:{lineno}: invalid JSON ({error})",
                    path.display()
                )));
            }
        }
    }
    Ok(rows)
}

// ── Similarity, leakage and diversity ─────────────────────────────────────

fn token_regex() -> Option<&'static Regex> {
    static TOKEN: OnceLock<Option<Regex>> = OnceLock::new();
    TOKEN.get_or_init(|| Regex::new(r"\w+").ok()).as_ref()
}

fn casefold(text: &str) -> String {
    crate::casefold::casefold(text)
}

/// Identity used by skill optimization, including punctuation-only tasks.
pub fn task_vote_key(text: &str) -> String {
    let folded = casefold(text);
    if let Some(regex) = token_regex() {
        let joined = regex
            .find_iter(&folded)
            .map(|matched| matched.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        if !joined.is_empty() {
            return joined;
        }
    }
    text.trim().to_owned()
}

/// Normalizes text to lowercase word tokens separated by single spaces.
///
/// Symbol-only inputs fall back to their trimmed lowercase form instead of
/// collapsing to an empty string.
pub fn normalize_text(text: &str) -> String {
    let lower = text.to_lowercase();
    let normalized = match token_regex() {
        Some(regex) => regex
            .find_iter(&lower)
            .map(|matched| matched.as_str())
            .collect::<Vec<_>>()
            .join(" "),
        None => lower.split_whitespace().collect::<Vec<_>>().join(" "),
    };
    if normalized.is_empty() && !text.trim().is_empty() {
        text.trim().to_lowercase()
    } else {
        normalized
    }
}

/// Returns the set of lowercase word tokens in `text`.
///
/// Symbol-only inputs fall back to a single trimmed lowercase token so distinct
/// symbols never collide as empty sets.
pub fn token_set(text: &str) -> BTreeSet<String> {
    let lower = text.to_lowercase();
    let mut tokens: BTreeSet<String> = match token_regex() {
        Some(regex) => regex
            .find_iter(&lower)
            .map(|matched| matched.as_str().to_owned())
            .collect(),
        None => lower.split_whitespace().map(str::to_owned).collect(),
    };
    if tokens.is_empty() && !text.trim().is_empty() {
        tokens.insert(text.trim().to_lowercase());
    }
    tokens
}

/// Jaccard similarity between two token sets; two empty sets are identical.
pub fn jaccard(left: &BTreeSet<String>, right: &BTreeSet<String>) -> f64 {
    if left.is_empty() && right.is_empty() {
        return 1.0;
    }
    let intersection = left.intersection(right).count();
    let union = left.union(right).count();
    count_to_f64(intersection) / count_to_f64(union)
}

/// One near-duplicate join result, with `left < right` in corpus order.
#[derive(Debug, Clone, PartialEq)]
pub struct NearPair {
    /// Earlier set index.
    pub left: usize,
    /// Later set index.
    pub right: usize,
    /// Jaccard similarity between the two sets.
    pub similarity: f64,
}

/// Exact Jaccard join via prefix filtering.
pub fn near_pairs(tokens: &[BTreeSet<String>], threshold: f64) -> Result<Vec<NearPair>> {
    if !(0.0..=1.0).contains(&threshold) {
        return Err(IngestError::Validation(
            "similarity threshold must be in [0, 1]".to_owned(),
        ));
    }
    let mut frequency: HashMap<String, usize> = HashMap::new();
    for row in tokens {
        for word in row {
            *frequency.entry(word.clone()).or_insert(0) += 1;
        }
    }
    let mut index: HashMap<Option<String>, Vec<usize>> = HashMap::new();
    let mut pairs = Vec::new();
    let mut comparisons = 0usize;
    let mut index_probes = 0usize;
    for (i, row) in tokens.iter().enumerate() {
        let product = threshold * count_to_f64(row.len());
        let required = f64_to_count(next_after_toward_zero(product).ceil());
        let size = row.len().saturating_sub(required).saturating_add(1);
        let mut sorted_words: Vec<&String> = row.iter().collect();
        sorted_words.sort_by(|left, right| {
            let left_frequency = frequency.get(left.as_str()).copied().unwrap_or(0);
            let right_frequency = frequency.get(right.as_str()).copied().unwrap_or(0);
            left_frequency
                .cmp(&right_frequency)
                .then_with(|| left.as_str().cmp(right.as_str()))
        });
        let mut prefix: Vec<Option<String>> = sorted_words
            .into_iter()
            .take(size)
            .map(|word| Some(word.clone()))
            .collect();
        if prefix.is_empty() {
            prefix.push(None);
        }
        let candidates: Vec<usize> = if threshold == 0.0 {
            if comparisons.saturating_add(i) > MAX_NEAR_PAIR_COMPARISONS {
                return Err(cap_exceeded(
                    "near-pair comparison",
                    MAX_NEAR_PAIR_COMPARISONS,
                ));
            }
            (0..i).collect()
        } else {
            let mut set = BTreeSet::new();
            for word in &prefix {
                if let Some(indices) = index.get(word) {
                    for &j in indices {
                        index_probes = index_probes.saturating_add(1);
                        if index_probes > MAX_NEAR_PAIR_COMPARISONS {
                            return Err(cap_exceeded(
                                "near-pair comparison",
                                MAX_NEAR_PAIR_COMPARISONS,
                            ));
                        }
                        if comparisons.saturating_add(set.len()) >= MAX_NEAR_PAIR_COMPARISONS {
                            return Err(cap_exceeded(
                                "near-pair comparison",
                                MAX_NEAR_PAIR_COMPARISONS,
                            ));
                        }
                        set.insert(j);
                    }
                }
            }
            set.into_iter().collect()
        };
        if comparisons.saturating_add(candidates.len()) > MAX_NEAR_PAIR_COMPARISONS {
            return Err(cap_exceeded(
                "near-pair comparison",
                MAX_NEAR_PAIR_COMPARISONS,
            ));
        }
        for j in candidates {
            comparisons += 1;
            let score = jaccard(&tokens[j], row);
            if score >= threshold {
                if pairs.len() >= MAX_NEAR_PAIRS {
                    return Err(cap_exceeded("near-pair result", MAX_NEAR_PAIRS));
                }
                pairs.push(NearPair {
                    left: j,
                    right: i,
                    similarity: score,
                });
            }
        }
        for word in prefix {
            index.entry(word).or_default().push(i);
        }
    }
    Ok(pairs)
}

fn word_id_match(
    text: &str,
    cursor: usize,
    word_owners: &HashMap<&str, usize>,
) -> Option<(usize, usize)> {
    let mut end = cursor;
    for (offset, character) in text[cursor..].char_indices() {
        if !is_word_or_hyphen(character) {
            break;
        }
        end = cursor + offset + character.len_utf8();
    }
    if end == cursor {
        return None;
    }
    let token = &text[cursor..end];
    word_owners.get(token).map(|&owner| (end, owner))
}

fn special_id_match(
    text: &str,
    cursor: usize,
    first: char,
    special_by_first: &HashMap<char, Vec<&str>>,
    rare_owners: &HashMap<&str, usize>,
    probe_count: &mut usize,
    max_special_probes: usize,
) -> Result<Option<(usize, usize)>> {
    let Some(bucket) = special_by_first.get(&first) else {
        return Ok(None);
    };
    let rest = &text[cursor..];
    for &id in bucket {
        *probe_count = probe_count.saturating_add(1);
        if *probe_count > max_special_probes {
            return Err(cap_exceeded("case-reference probe", max_special_probes));
        }
        if !rest.starts_with(id) {
            continue;
        }
        let end = cursor + id.len();
        let next_ok = text[end..]
            .chars()
            .next()
            .is_none_or(|character| !is_word_or_hyphen(character));
        if next_ok && let Some(&owner) = rare_owners.get(id) {
            return Ok(Some((end, owner)));
        }
    }
    Ok(None)
}

fn case_references_from_refs_with_caps(
    examples: &[&EvalExample],
    max_references: usize,
    max_special_probes: usize,
) -> Result<Vec<(usize, usize)>> {
    let mut word_owners: HashMap<&str, usize> = HashMap::new();
    let mut rare_owners: HashMap<&str, usize> = HashMap::new();
    let mut special_by_first: HashMap<char, Vec<&str>> = HashMap::new();
    let mut seen_special: HashSet<&str> = HashSet::new();
    for (index, &example) in examples.iter().enumerate() {
        let case_id = example.case_id.as_str();
        if char_count(case_id) < 4 {
            continue;
        }
        if case_id.chars().all(is_word_or_hyphen) {
            word_owners.insert(case_id, index);
        } else {
            rare_owners.insert(case_id, index);
            if seen_special.insert(case_id)
                && let Some(first) = case_id.chars().next()
            {
                special_by_first.entry(first).or_default().push(case_id);
            }
        }
    }
    if word_owners.is_empty() && special_by_first.is_empty() {
        return Ok(Vec::new());
    }
    for bucket in special_by_first.values_mut() {
        bucket.sort_by_key(|&id| std::cmp::Reverse(char_count(id)));
    }
    let mut references = Vec::new();
    let mut probe_count = 0usize;
    for (j, example) in examples.iter().enumerate() {
        let text = &example.task_input;
        let mut cursor = 0usize;
        while cursor < text.len() {
            let previous_ok = text[..cursor]
                .chars()
                .next_back()
                .is_none_or(|character| !is_word_or_hyphen(character));
            if previous_ok && let Some(first) = text[cursor..].chars().next() {
                let word = word_id_match(text, cursor, &word_owners);
                let special = special_id_match(
                    text,
                    cursor,
                    first,
                    &special_by_first,
                    &rare_owners,
                    &mut probe_count,
                    max_special_probes,
                )?;
                // Both candidates prefix `text[cursor..]`, so the later end
                // also has the larger character count.
                let matched = match (word, special) {
                    (Some((word_end, word_owner)), Some((special_end, special_owner))) => {
                        if special_end > word_end {
                            Some((special_end, special_owner))
                        } else {
                            Some((word_end, word_owner))
                        }
                    }
                    (Some((end, owner)), None) | (None, Some((end, owner))) => Some((end, owner)),
                    (None, None) => None,
                };
                if let Some((end, owner)) = matched {
                    if owner != j {
                        if references.len() >= max_references {
                            return Err(cap_exceeded("case-reference result", max_references));
                        }
                        references.push((owner, j));
                    }
                    cursor = end;
                    continue;
                }
            }
            cursor += text[cursor..].chars().next().map_or(1, char::len_utf8);
        }
    }
    Ok(references)
}

fn case_references_from_refs(examples: &[&EvalExample]) -> Result<Vec<(usize, usize)>> {
    case_references_from_refs_with_caps(examples, MAX_CASE_REFERENCES, MAX_SPECIAL_ID_PROBES)
}

/// Returns `(referenced_case_index, referencing_case_index)` pairs for case-ID
/// mentions in task inputs.
pub fn case_references(examples: &[EvalExample]) -> Result<Vec<(usize, usize)>> {
    let refs: Vec<&EvalExample> = examples.iter().collect();
    case_references_from_refs(&refs)
}

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut index: usize) -> usize {
        while self.parent[index] != index {
            let grandparent = self.parent[self.parent[index]];
            self.parent[index] = grandparent;
            index = grandparent;
        }
        index
    }

    fn union(&mut self, left: usize, right: usize) {
        let left_root = self.find(left);
        let right_root = self.find(right);
        if left_root != right_root {
            let (low, high) = if left_root < right_root {
                (left_root, right_root)
            } else {
                (right_root, left_root)
            };
            self.parent[high] = low;
        }
    }
}

/// Returns copies whose `group` ties together examples that would leak.
pub fn link_related(examples: &[EvalExample], threshold: Option<f64>) -> Result<Vec<EvalExample>> {
    let n = examples.len();
    let mut sets = DisjointSet::new(n);
    let mut first_group: HashMap<&str, usize> = HashMap::new();
    let mut first_text: HashMap<String, usize> = HashMap::new();
    for (index, example) in examples.iter().enumerate() {
        if !example.group.is_empty() {
            if let Some(&first) = first_group.get(example.group.as_str()) {
                sets.union(first, index);
            } else {
                first_group.insert(example.group.as_str(), index);
            }
        }
        let norm = normalize_text(&example.task_input);
        if let Some(&first) = first_text.get(&norm) {
            sets.union(first, index);
        } else {
            first_text.insert(norm, index);
        }
    }
    if let Some(threshold) = threshold {
        let tokens: Vec<BTreeSet<String>> = examples
            .iter()
            .map(|example| token_set(&example.task_input))
            .collect();
        for pair in near_pairs(&tokens, threshold)? {
            sets.union(pair.left, pair.right);
        }
    }
    for (i, j) in case_references(examples)? {
        sets.union(i, j);
    }
    let mut members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for index in 0..n {
        let root = sets.find(index);
        members.entry(root).or_default().push(index);
    }
    let reserved: HashSet<&str> = examples
        .iter()
        .filter(|example| !example.group.is_empty())
        .map(|example| example.group.as_str())
        .collect();
    let mut names: BTreeMap<usize, String> = BTreeMap::new();
    let mut output = Vec::with_capacity(n);
    for (index, example) in examples.iter().enumerate() {
        let root = sets.find(index);
        let is_cluster = members.get(&root).is_some_and(|group| group.len() > 1);
        if is_cluster {
            names.entry(root).or_insert_with(|| {
                let mut explicit: BTreeSet<String> = BTreeSet::new();
                if let Some(indices) = members.get(&root) {
                    for &member in indices {
                        let group = &examples[member].group;
                        if !group.is_empty() {
                            explicit.insert(group.clone());
                        }
                    }
                }
                let mut name = format!("linked:{root}");
                while reserved.contains(name.as_str()) {
                    name.push(':');
                }

                if explicit.len() == 1 {
                    explicit.into_iter().next().unwrap_or(name)
                } else {
                    name
                }
            });
            let mut updated = example.clone();
            if let Some(group) = names.get(&root) {
                updated.group.clone_from(group);
            }
            output.push(updated);
        } else {
            output.push(example.clone());
        }
    }
    Ok(output)
}

/// One cross-split leakage finding.
#[derive(Debug, Clone, PartialEq)]
pub struct LeakageFinding {
    /// Finding kind: `duplicate_input`, `duplicate_id`, `shared_group`,
    /// `case_reference`, or `near_duplicate`.
    pub kind: String,
    /// Locations of the two examples (`split:index / split:index`).
    pub key: String,
    /// Sorted split names involved.
    pub splits: Vec<String>,
    /// Rounded Jaccard similarity for `near_duplicate` findings.
    pub similarity: Option<f64>,
}

impl LeakageFinding {
    /// Serializes the finding into the reference dictionary shape.
    pub fn to_dict(&self) -> Value {
        let mut map = Map::new();
        map.insert("kind".to_owned(), Value::String(self.kind.clone()));
        map.insert("key".to_owned(), Value::String(self.key.clone()));
        map.insert(
            "splits".to_owned(),
            Value::Array(self.splits.iter().cloned().map(Value::String).collect()),
        );
        if let Some(similarity) = self.similarity {
            map.insert("similarity".to_owned(), json_f64(similarity));
        }
        Value::Object(map)
    }
}

fn sorted_split_pair(left: &str, right: &str) -> Vec<String> {
    let mut splits = vec![left.to_owned(), right.to_owned()];
    splits.sort();
    splits.dedup();
    splits
}

fn cross_split_matches(
    named: &[(usize, &EvalExample)],
    threshold: f64,
) -> Result<Vec<(usize, usize, f64)>> {
    let normalized: Vec<String> = named
        .iter()
        .map(|(_, example)| normalize_text(&example.task_input))
        .collect();
    let tokens: Vec<BTreeSet<String>> = named
        .iter()
        .map(|(_, example)| token_set(&example.task_input))
        .collect();
    let mut matches = Vec::new();
    for pair in near_pairs(&tokens, threshold)? {
        if named[pair.left].0 != named[pair.right].0
            && normalized[pair.left] != normalized[pair.right]
        {
            matches.push((pair.left, pair.right, pair.similarity));
        }
    }
    Ok(matches)
}

/// Lists cross-split leaks: shared ids/groups, identical or near-identical inputs.
///
/// Pass `None` for hard errors only, without running the similarity join.
pub fn audit_leakage(
    dataset: &EvalDataset,
    threshold: impl Into<Option<f64>>,
) -> Result<Vec<LeakageFinding>> {
    let split_names = ["train", "val", "holdout"];
    let mut named: Vec<(usize, &EvalExample)> = Vec::new();
    for (slot, split) in [&dataset.train, &dataset.val, &dataset.holdout]
        .into_iter()
        .enumerate()
    {
        for example in split {
            named.push((slot, example));
        }
    }
    let starts = [
        0usize,
        dataset.train.len(),
        dataset.train.len() + dataset.val.len(),
    ];
    let location = |index: usize| -> String {
        let slot = named[index].0;
        format!("{}:{}", split_names[slot], index - starts[slot] + 1)
    };
    let mut findings = Vec::new();
    let mut seen_input: HashMap<String, [Option<usize>; 3]> = HashMap::new();
    let mut seen_id: HashMap<String, [Option<usize>; 3]> = HashMap::new();
    let mut seen_group: HashMap<String, [Option<usize>; 3]> = HashMap::new();
    for (index, (split_slot, example)) in named.iter().enumerate() {
        let mut keys: Vec<(&str, String)> = Vec::new();
        keys.push(("duplicate_input", normalize_text(&example.task_input)));
        if !example.case_id.is_empty() {
            keys.push(("duplicate_id", example.case_id.clone()));
        }
        if !example.group.is_empty() {
            keys.push(("shared_group", example.group.clone()));
        }
        for (kind, key) in keys {
            let seen = match kind {
                "duplicate_input" => &mut seen_input,
                "duplicate_id" => &mut seen_id,
                _ => &mut seen_group,
            };
            let slots = seen.entry(key).or_insert([None; 3]);
            if slots[*split_slot].is_some() {
                continue;
            }
            for (prev_slot, first) in slots.iter().take(*split_slot).enumerate() {
                if let Some(first) = *first {
                    findings.push(LeakageFinding {
                        kind: kind.to_owned(),
                        key: format!("{} / {}", location(first), location(index)),
                        splits: sorted_split_pair(split_names[prev_slot], split_names[*split_slot]),
                        similarity: None,
                    });
                }
            }
            slots[*split_slot] = Some(index);
        }
    }
    let refs: Vec<&EvalExample> = named.iter().map(|(_, example)| *example).collect();
    for (i, j) in case_references_from_refs(&refs)? {
        if named[i].0 != named[j].0 {
            findings.push(LeakageFinding {
                kind: "case_reference".to_owned(),
                key: format!("{} / {}", location(i), location(j)),
                splits: sorted_split_pair(split_names[named[i].0], split_names[named[j].0]),
                similarity: None,
            });
        }
    }
    if let Some(threshold) = threshold.into() {
        for (left, right, similarity) in cross_split_matches(&named, threshold)? {
            findings.push(LeakageFinding {
                kind: "near_duplicate".to_owned(),
                key: format!("{} / {}", location(left), location(right)),
                splits: sorted_split_pair(split_names[named[left].0], split_names[named[right].0]),
                similarity: Some(round_decimals(similarity, 3)),
            });
        }
    }
    Ok(findings)
}

/// Count near-matching cross-split pairs without storing findings or task text.
pub fn split_overlap_counts(dataset: &EvalDataset) -> Result<BTreeMap<String, usize>> {
    let split_names = ["train", "val", "holdout"];
    let mut named: Vec<(usize, &EvalExample)> = Vec::new();
    for (slot, split) in [&dataset.train, &dataset.val, &dataset.holdout]
        .into_iter()
        .enumerate()
    {
        for example in split {
            named.push((slot, example));
        }
    }
    let mut counts = BTreeMap::new();
    for (left, right) in [("train", "val"), ("train", "holdout"), ("val", "holdout")] {
        counts.insert(format!("{left}/{right}"), 0usize);
    }
    for (left, right, _) in cross_split_matches(&named, NEAR_DUPLICATE)? {
        let key = format!(
            "{}/{}",
            split_names[named[left].0], split_names[named[right].0]
        );
        if let Some(count) = counts.get_mut(&key) {
            *count = count.saturating_add(1);
        }
    }
    Ok(counts)
}

/// Filters a finding list down to hard leakage errors.
pub fn leakage_errors(findings: &[LeakageFinding]) -> Vec<LeakageFinding> {
    findings
        .iter()
        .filter(|finding| finding.kind != "near_duplicate")
        .cloned()
        .collect()
}

/// Keeps the first example of every near-duplicate cluster, preserving order.
pub fn dedupe_near_duplicates(
    examples: &[EvalExample],
    threshold: f64,
) -> Result<Vec<EvalExample>> {
    let mut kept: Vec<(BTreeSet<String>, EvalExample)> = Vec::new();
    let mut comparisons = 0usize;
    for example in examples {
        let tokens = token_set(&example.task_input);
        let mut duplicate = false;
        for (existing, _) in &kept {
            if comparisons >= MAX_NEAR_PAIR_COMPARISONS {
                return Err(cap_exceeded(
                    "near-duplicate comparison",
                    MAX_NEAR_PAIR_COMPARISONS,
                ));
            }
            comparisons += 1;
            if jaccard(&tokens, existing) >= threshold {
                duplicate = true;
                break;
            }
        }
        if !duplicate {
            kept.push((tokens, example.clone()));
        }
    }
    Ok(kept.into_iter().map(|(_, example)| example).collect())
}

/// Cheap, model-free diversity metrics for a set of cases.
#[derive(Debug, Clone, PartialEq)]
pub struct DiversityReport {
    /// Number of examples.
    pub n: usize,
    /// Number of distinct categories.
    pub categories: usize,
    /// Normalized category entropy rounded to four decimals.
    pub category_entropy: f64,
    /// Sorted distinct difficulty labels.
    pub difficulties: Vec<String>,
    /// Mean pairwise token distance rounded to four decimals.
    pub mean_pairwise_distance: f64,
    /// Minimum pairwise token distance rounded to four decimals.
    pub min_pairwise_distance: f64,
    /// Number of pairs at or above the near-duplicate threshold.
    pub near_duplicate_pairs: usize,
}

impl DiversityReport {
    /// Serializes the report into the reference dictionary shape.
    pub fn to_dict(&self) -> Value {
        let mut map = Map::new();
        map.insert("n".to_owned(), json_usize(self.n));
        map.insert("categories".to_owned(), json_usize(self.categories));
        map.insert(
            "category_entropy".to_owned(),
            json_f64(self.category_entropy),
        );
        map.insert(
            "difficulties".to_owned(),
            Value::Array(
                self.difficulties
                    .iter()
                    .cloned()
                    .map(Value::String)
                    .collect(),
            ),
        );
        map.insert(
            "mean_pairwise_distance".to_owned(),
            json_f64(self.mean_pairwise_distance),
        );
        map.insert(
            "min_pairwise_distance".to_owned(),
            json_f64(self.min_pairwise_distance),
        );
        map.insert(
            "near_duplicate_pairs".to_owned(),
            json_usize(self.near_duplicate_pairs),
        );
        Value::Object(map)
    }
}

/// Pairwise token distance with an optional triangular cache.
struct PairDistance {
    tokens: Vec<BTreeSet<String>>,
    indices: HashMap<String, usize>,
    cache: Option<Vec<Vec<f64>>>,
}

impl PairDistance {
    fn new(examples: &[EvalExample], reuse: bool) -> Self {
        let mut tokens: Vec<BTreeSet<String>> = Vec::new();
        let mut indices: HashMap<String, usize> = HashMap::new();
        for example in examples {
            if !indices.contains_key(&example.task_input) {
                indices.insert(example.task_input.clone(), tokens.len());
                tokens.push(token_set(&example.task_input));
            }
        }
        // At most 256 * 255 / 2 doubles per comparison. Larger pools still reuse tokens.
        let cache = if reuse && examples.len() <= 256 {
            Some(vec![vec![f64::NAN; tokens.len()]; tokens.len()])
        } else {
            None
        };
        Self {
            tokens,
            indices,
            cache,
        }
    }

    fn distance(&mut self, left: &EvalExample, right: &EvalExample) -> f64 {
        let (Some(&first), Some(&other)) = (
            self.indices.get(&left.task_input),
            self.indices.get(&right.task_input),
        ) else {
            return 1.0 - jaccard(&token_set(&left.task_input), &token_set(&right.task_input));
        };
        if first == other {
            return 0.0;
        }
        let (high, low) = if first > other {
            (first, other)
        } else {
            (other, first)
        };
        if let Some(cache) = self.cache.as_mut() {
            let cached = cache[high][low];
            if !cached.is_nan() {
                return cached;
            }
            let value = 1.0 - jaccard(&self.tokens[high], &self.tokens[low]);
            cache[high][low] = value;
            return value;
        }
        1.0 - jaccard(&self.tokens[first], &self.tokens[other])
    }
}

/// Computes category entropy and pairwise token diversity metrics.
pub fn diversity_report(examples: &[EvalExample]) -> Result<DiversityReport> {
    let mut distance = PairDistance::new(examples, false);
    diversity_report_with_distance(examples, &mut distance)
}

fn diversity_report_with_distance(
    examples: &[EvalExample],
    distance: &mut PairDistance,
) -> Result<DiversityReport> {
    let n = examples.len();
    if n > MAX_DIVERSITY_ITEMS {
        return Err(cap_exceeded("diversity items", MAX_DIVERSITY_ITEMS));
    }
    let mut category_counts: HashMap<String, usize> = HashMap::new();
    let mut category_order: Vec<String> = Vec::new();
    for example in examples {
        if !category_counts.contains_key(&example.category) {
            category_order.push(example.category.clone());
        }
        *category_counts.entry(example.category.clone()).or_insert(0) += 1;
    }
    let entropy = if n == 0 {
        0.0
    } else {
        let n_f = count_to_f64(n);
        let mut sum = 0.0;
        for category in &category_order {
            let ratio = count_to_f64(category_counts[category]) / n_f;
            sum += ratio * ratio.ln();
        }
        -sum
    };
    let normalized_entropy = if category_order.len() > 1 {
        entropy / count_to_f64(category_order.len()).ln()
    } else {
        0.0
    };
    let mut pair_count = 0usize;
    let mut sum = 0.0_f64;
    let mut min_distance = f64::INFINITY;
    let mut near_duplicate_pairs = 0usize;
    for left in 0..n {
        for right in (left + 1)..n {
            let value = distance.distance(&examples[left], &examples[right]);
            pair_count += 1;
            sum += value;
            if value < min_distance {
                min_distance = value;
            }
            if value <= 1.0 - NEAR_DUPLICATE {
                near_duplicate_pairs += 1;
            }
        }
    }
    let (mean_distance, min_distance) = if pair_count == 0 {
        (0.0, 0.0)
    } else {
        (sum / count_to_f64(pair_count), min_distance)
    };
    let difficulties: Vec<String> = examples
        .iter()
        .map(|example| example.difficulty.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    Ok(DiversityReport {
        n,
        categories: category_order.len(),
        category_entropy: round_decimals(normalized_entropy, 4),
        difficulties,
        mean_pairwise_distance: round_decimals(mean_distance, 4),
        min_pairwise_distance: round_decimals(min_distance, 4),
        near_duplicate_pairs,
    })
}

/// Seeded, category-stratified max-min selection of `k` examples.
///
/// Selection considers the whole pool. The `k`-bounded work is linear in the
/// pool size per pick and never silently drops examples.
pub fn select_diverse(examples: &[EvalExample], k: usize, seed: i64) -> Vec<EvalExample> {
    if k == 0 || examples.is_empty() {
        return Vec::new();
    }
    let mut distance = PairDistance::new(examples, false);
    select_diverse_with_distance(examples, k, seed, &mut distance)
}

fn select_diverse_with_distance(
    examples: &[EvalExample],
    k: usize,
    seed: i64,
    distance: &mut PairDistance,
) -> Vec<EvalExample> {
    if k == 0 || examples.is_empty() {
        return Vec::new();
    }
    let n = examples.len();
    let mut rng = PyRandom::from_seed_i64(seed);
    let mut order: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut order);
    let mut category_slots: HashMap<String, usize> = HashMap::new();
    let mut buckets: Vec<Vec<usize>> = Vec::new();
    for &index in &order {
        let category = examples[index].category.clone();
        let slot = if let Some(&slot) = category_slots.get(&category) {
            slot
        } else {
            let slot = buckets.len();
            buckets.push(Vec::new());
            category_slots.insert(category, slot);
            slot
        };
        buckets[slot].push(index);
    }
    let mut min_distances = vec![1.0_f64; n];
    let mut chosen: Vec<usize> = Vec::new();
    let limit = k.min(n);
    while chosen.len() < limit {
        for bucket in &mut buckets {
            if chosen.len() >= k || bucket.is_empty() {
                continue;
            }
            let mut best_position = 0usize;
            let mut best_distance = min_distances[bucket[0]];
            for (position, &index) in bucket.iter().enumerate().skip(1) {
                if min_distances[index] > best_distance {
                    best_distance = min_distances[index];
                    best_position = position;
                }
            }
            let best = bucket.remove(best_position);
            chosen.push(best);
            for index in 0..n {
                let value = distance.distance(&examples[index], &examples[best]);
                if value < min_distances[index] {
                    min_distances[index] = value;
                }
            }
        }
    }
    chosen
        .into_iter()
        .map(|index| examples[index].clone())
        .collect()
}

fn random_sample_indices(n: usize, k: usize, seed: i64) -> Result<Vec<usize>> {
    if k > n {
        return Err(IngestError::Validation(
            "Sample larger than population or is negative".to_owned(),
        ));
    }
    let mut rng = PyRandom::from_seed_i64(seed);
    let mut result = Vec::with_capacity(k);
    let setsize = if k > 5 {
        let target = k.saturating_mul(3);
        let mut power = 1usize;
        while power < target {
            power = power.saturating_mul(4);
        }
        21usize.saturating_add(power)
    } else {
        21
    };
    if n <= setsize {
        let mut pool: Vec<usize> = (0..n).collect();
        for i in 0..k {
            let bound = u64_like(n - i);
            let j = rng
                .randbelow(bound)
                .map_err(|error| IngestError::Validation(error.to_string()))?;
            let j = usize::try_from(j).unwrap_or(0);
            result.push(pool[j]);
            let last = n - i - 1;
            pool[j] = pool[last];
        }
    } else {
        let bound = u64_like(n);
        let mut selected: HashSet<u64> = HashSet::new();
        for _ in 0..k {
            let mut j = rng
                .randbelow(bound)
                .map_err(|error| IngestError::Validation(error.to_string()))?;
            while selected.contains(&j) {
                j = rng
                    .randbelow(bound)
                    .map_err(|error| IngestError::Validation(error.to_string()))?;
            }
            selected.insert(j);
            result.push(usize::try_from(j).unwrap_or(0));
        }
    }
    Ok(result)
}

/// Average diversity metrics over seeds.
#[derive(Debug, Clone, PartialEq)]
pub struct DiversityAverages {
    /// Mean distinct category count.
    pub categories: f64,
    /// Mean normalized category entropy.
    pub category_entropy: f64,
    /// Mean pairwise distance.
    pub mean_pairwise_distance: f64,
    /// Mean minimum pairwise distance.
    pub min_pairwise_distance: f64,
    /// Mean number of near-duplicate pairs.
    pub near_duplicate_pairs: f64,
}

impl DiversityAverages {
    /// Serializes the averages into the reference dictionary shape.
    pub fn to_dict(&self) -> Value {
        let mut map = Map::new();
        map.insert("categories".to_owned(), json_f64(self.categories));
        map.insert(
            "category_entropy".to_owned(),
            json_f64(self.category_entropy),
        );
        map.insert(
            "mean_pairwise_distance".to_owned(),
            json_f64(self.mean_pairwise_distance),
        );
        map.insert(
            "min_pairwise_distance".to_owned(),
            json_f64(self.min_pairwise_distance),
        );
        map.insert(
            "near_duplicate_pairs".to_owned(),
            json_f64(self.near_duplicate_pairs),
        );
        Value::Object(map)
    }
}

/// Result of comparing diverse and uniform sampling over seeds.
#[derive(Debug, Clone, PartialEq)]
pub struct CompareSamplingReport {
    /// Sample size.
    pub k: usize,
    /// Number of seeded trials.
    pub trials: usize,
    /// Size of the candidate pool.
    pub pool: usize,
    /// Average metrics for diverse selection.
    pub diverse: DiversityAverages,
    /// Average metrics for uniform random sampling.
    pub random: DiversityAverages,
}

impl CompareSamplingReport {
    /// Serializes the report into the reference dictionary shape.
    pub fn to_dict(&self) -> Value {
        let mut map = Map::new();
        map.insert("k".to_owned(), json_usize(self.k));
        map.insert("trials".to_owned(), json_usize(self.trials));
        map.insert("pool".to_owned(), json_usize(self.pool));
        map.insert("diverse".to_owned(), self.diverse.to_dict());
        map.insert("random".to_owned(), self.random.to_dict());
        Value::Object(map)
    }
}

fn average_reports(reports: &[DiversityReport]) -> Result<DiversityAverages> {
    if reports.is_empty() {
        return Err(IngestError::Validation(
            "trials must be positive".to_owned(),
        ));
    }
    let count = count_to_f64(reports.len());
    let categories = round_decimals(
        reports
            .iter()
            .map(|report| count_to_f64(report.categories))
            .sum::<f64>()
            / count,
        4,
    );
    let category_entropy = round_decimals(
        reports
            .iter()
            .map(|report| report.category_entropy)
            .sum::<f64>()
            / count,
        4,
    );
    let mean_pairwise_distance = round_decimals(
        reports
            .iter()
            .map(|report| report.mean_pairwise_distance)
            .sum::<f64>()
            / count,
        4,
    );
    let min_pairwise_distance = round_decimals(
        reports
            .iter()
            .map(|report| report.min_pairwise_distance)
            .sum::<f64>()
            / count,
        4,
    );
    let near_duplicate_pairs = round_decimals(
        reports
            .iter()
            .map(|report| count_to_f64(report.near_duplicate_pairs))
            .sum::<f64>()
            / count,
        4,
    );
    Ok(DiversityAverages {
        categories,
        category_entropy,
        mean_pairwise_distance,
        min_pairwise_distance,
        near_duplicate_pairs,
    })
}

/// Compares `select_diverse` against uniform `random.sample` over seeds.
pub fn compare_sampling(
    examples: &[EvalExample],
    k: usize,
    trials: usize,
) -> Result<CompareSamplingReport> {
    let k = k.min(examples.len());
    if examples.len() > MAX_DIVERSITY_ITEMS {
        return Err(IngestError::Validation(format!(
            "compare_sampling input exceeds {MAX_DIVERSITY_ITEMS} items"
        )));
    }
    if trials == 0 {
        return Err(IngestError::Validation(
            "trials must be positive".to_owned(),
        ));
    }
    let distance_examples: &[EvalExample] = if k > 0 { examples } else { &[] };
    let mut distance = PairDistance::new(distance_examples, trials > 1);
    let mut diverse_reports = Vec::with_capacity(trials);
    let mut random_reports = Vec::with_capacity(trials);
    for seed in 0..trials {
        let seed_i64 = i64::try_from(seed).unwrap_or(i64::MAX);
        let selected = select_diverse_with_distance(examples, k, seed_i64, &mut distance);
        diverse_reports.push(diversity_report_with_distance(&selected, &mut distance)?);
        let indices = random_sample_indices(examples.len(), k, seed_i64)?;
        let baseline: Vec<EvalExample> = indices
            .iter()
            .map(|&index| examples[index].clone())
            .collect();
        random_reports.push(diversity_report_with_distance(&baseline, &mut distance)?);
    }
    Ok(CompareSamplingReport {
        k,
        trials,
        pool: examples.len(),
        diverse: average_reports(&diverse_reports)?,
        random: average_reports(&random_reports)?,
    })
}

// ── Repeated tasks and dataset audit report ───────────────────────────────

/// One repeated-vote finding in a dataset split.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepeatedTask {
    /// Split containing the first occurrence.
    pub first_split: String,
    /// One-based index of the first occurrence in its split.
    pub first: usize,
    /// Split containing the repeat.
    pub split: String,
    /// One-based index of the repeat in its split.
    pub repeat: usize,
}

impl RepeatedTask {
    /// Serializes the finding into the reference dictionary shape.
    pub fn to_dict(&self) -> Value {
        let mut map = Map::new();
        map.insert(
            "first_split".to_owned(),
            Value::String(self.first_split.clone()),
        );
        map.insert("first".to_owned(), json_usize(self.first));
        map.insert("split".to_owned(), Value::String(self.split.clone()));
        map.insert("repeat".to_owned(), json_usize(self.repeat));
        Value::Object(map)
    }
}

/// Lists repeated task identities across all splits.
pub fn repeated_tasks(dataset: &EvalDataset) -> Vec<RepeatedTask> {
    let mut first: HashMap<String, (String, usize)> = HashMap::new();
    let mut repeats = Vec::new();
    for (split_name, split) in [
        ("train", &dataset.train),
        ("val", &dataset.val),
        ("holdout", &dataset.holdout),
    ] {
        for (index, row) in split.iter().enumerate() {
            let ordinal = index + 1;
            let key = task_vote_key(&row.task_input);
            let origin = first
                .entry(key)
                .or_insert_with(|| (split_name.to_owned(), ordinal));
            if origin.0.as_str() != split_name || origin.1 != ordinal {
                repeats.push(RepeatedTask {
                    first_split: origin.0.clone(),
                    first: origin.1,
                    split: split_name.to_owned(),
                    repeat: ordinal,
                });
            }
        }
    }
    repeats
}

/// Split sizes in an audit report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitCounts {
    /// Training examples.
    pub train: usize,
    /// Validation examples.
    pub val: usize,
    /// Holdout examples.
    pub holdout: usize,
}

impl SplitCounts {
    /// Serializes the counts into the reference dictionary shape.
    pub fn to_dict(&self) -> Value {
        let mut map = Map::new();
        map.insert("train".to_owned(), json_usize(self.train));
        map.insert("val".to_owned(), json_usize(self.val));
        map.insert("holdout".to_owned(), json_usize(self.holdout));
        Value::Object(map)
    }
}

/// Offline validation report produced by the dataset audit CLI.
#[derive(Debug, Clone, PartialEq)]
pub struct AuditReport {
    /// Whether no hard leakage and no repeated tasks were found.
    pub ok: bool,
    /// Repeated task findings.
    pub repeated_tasks: Vec<RepeatedTask>,
    /// Per-split example counts.
    pub splits: SplitCounts,
    /// Number of distinct non-empty linked groups.
    pub linked_groups: usize,
    /// Diversity metrics over all examples.
    pub diversity: DiversityReport,
    /// Leakage findings (errors and warnings).
    pub leakage: Vec<LeakageFinding>,
}

impl AuditReport {
    /// Serializes the report into the reference dictionary shape.
    pub fn to_dict(&self) -> Value {
        let mut map = Map::new();
        map.insert("ok".to_owned(), Value::Bool(self.ok));
        map.insert(
            "repeated_tasks".to_owned(),
            Value::Array(
                self.repeated_tasks
                    .iter()
                    .map(RepeatedTask::to_dict)
                    .collect(),
            ),
        );
        map.insert("splits".to_owned(), self.splits.to_dict());
        map.insert("linked_groups".to_owned(), json_usize(self.linked_groups));
        map.insert("diversity".to_owned(), self.diversity.to_dict());
        map.insert(
            "leakage".to_owned(),
            Value::Array(self.leakage.iter().map(LeakageFinding::to_dict).collect()),
        );
        Value::Object(map)
    }
}

/// Builds the offline audit report for a dataset.
pub fn audit_dataset(dataset: &EvalDataset) -> Result<AuditReport> {
    let findings = audit_leakage(dataset, NEAR_DUPLICATE)?;
    let repeats = repeated_tasks(dataset);
    let all = dataset.all_examples();
    let linked_groups = all
        .iter()
        .filter(|example| !example.group.is_empty())
        .map(|example| example.group.clone())
        .collect::<BTreeSet<_>>()
        .len();
    let ok = leakage_errors(&findings).is_empty() && repeats.is_empty();
    Ok(AuditReport {
        ok,
        repeated_tasks: repeats,
        splits: SplitCounts {
            train: dataset.train.len(),
            val: dataset.val.len(),
            holdout: dataset.holdout.len(),
        },
        linked_groups,
        diversity: diversity_report(&all)?,
        leakage: findings,
    })
}

// ── Golden loader ─────────────────────────────────────────────────────────

/// Loads hand-curated evaluation datasets from JSONL files.
pub struct GoldenDatasetLoader;

impl GoldenDatasetLoader {
    /// Reads and validates every row of one golden JSONL file.
    pub fn read_examples(
        path: &Path,
        skill: Option<&str>,
        allow_empty: bool,
    ) -> Result<Vec<EvalExample>> {
        let mut examples = Vec::new();
        let mut ids: HashMap<String, usize> = HashMap::new();
        for (lineno, row) in read_jsonl(path)? {
            let where_ = format!("{}:{lineno}", path.display());
            let example = normalize_case(&row, &where_)?;
            if !example.case_id.is_empty() {
                if let Some(&first) = ids.get(&example.case_id) {
                    return Err(IngestError::GoldenCase(format!(
                        "{}:{lineno}: duplicate id '{}' (first on line {first})",
                        path.display(),
                        example.case_id
                    )));
                }
                ids.insert(example.case_id.clone(), lineno);
            }
            if let Some(expected_skill) = skill
                && !example.skill.is_empty()
                && example.skill != expected_skill
            {
                return Err(IngestError::GoldenCase(format!(
                    "{}:{lineno}: case is for skill '{}', not '{expected_skill}'",
                    path.display(),
                    example.skill
                )));
            }
            examples.push(example);
        }
        if examples.is_empty() && !allow_empty {
            return Err(IngestError::GoldenCase(format!(
                "{}: no cases",
                path.display()
            )));
        }
        Ok(examples)
    }

    /// Loads a golden dataset, auto-splitting single files and auditing pre-split
    /// directories.
    pub fn load(path: &Path, skill: Option<&str>, seed: i64, strict: bool) -> Result<EvalDataset> {
        if path.is_dir() && path.join("train.jsonl").exists() {
            let mut dataset = EvalDataset::default();
            for split_name in ["train", "val", "holdout"] {
                let split_file = path.join(format!("{split_name}.jsonl"));
                if split_file.exists() {
                    let examples = Self::read_examples(&split_file, skill, true)?;
                    match split_name {
                        "train" => dataset.train = examples,
                        "val" => dataset.val = examples,
                        _ => dataset.holdout = examples,
                    }
                }
            }
            let errors = audit_leakage(&dataset, None::<f64>)?;
            if strict && !errors.is_empty() {
                let preview = errors
                    .iter()
                    .take(3)
                    .map(LeakageFinding::to_dict)
                    .map(|value| pyjson::dumps(&value, true, false))
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(IngestError::GoldenCase(format!(
                    "{}: train/val/holdout leak: [{preview}]",
                    path.display()
                )));
            }
            if errors.is_empty() {
                let all = dataset.all_examples();
                let linked = link_related(&all, None)?;
                let train_len = dataset.train.len();
                let val_len = dataset.val.len();
                let holdout_end = train_len + val_len + dataset.holdout.len();
                dataset.train = linked[..train_len].to_vec();
                dataset.val = linked[train_len..train_len + val_len].to_vec();
                dataset.holdout = linked[train_len + val_len..holdout_end].to_vec();
            }
            return Ok(dataset);
        }
        let golden_file =
            if path.extension().and_then(|extension| extension.to_str()) == Some("jsonl") {
                path.to_path_buf()
            } else {
                path.join("golden.jsonl")
            };
        if !golden_file.exists() {
            return Err(IngestError::FileNotFound(format!(
                "No golden dataset found at {}",
                golden_file.display()
            )));
        }
        let examples = Self::read_examples(&golden_file, skill, false)?;
        let linked = link_related(&examples, Some(NEAR_DUPLICATE))?;
        Ok(split_examples(&linked, 0.5, 0.25, seed))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn case_references_fails_closed_when_special_probe_cap_exceeded() {
        let examples = [
            EvalExample::new("plain one", "r").with_case_id("R 0001"),
            EvalExample::new("plain two", "r").with_case_id("R 0002"),
            EvalExample::new("plain three", "r").with_case_id("R 0003"),
            EvalExample::new("plain four", "r").with_case_id("R 0004"),
            EvalExample::new("review R 9999", "r").with_case_id("REF-1"),
        ];
        let refs: Vec<&EvalExample> = examples.iter().collect();
        let error = case_references_from_refs_with_caps(&refs, MAX_CASE_REFERENCES, 3).unwrap_err();
        assert!(matches!(&error, IngestError::Validation(_)), "{error:?}");
        let message = error.to_string();
        assert!(message.contains("case-reference probe"), "{message}");
        assert!(message.contains("limit of 3"), "{message}");

        assert_eq!(
            case_references_from_refs_with_caps(&refs, MAX_CASE_REFERENCES, 4).unwrap(),
            Vec::<(usize, usize)>::new()
        );
    }

    #[test]
    fn case_references_fails_closed_when_result_cap_exceeded() {
        let examples = [
            EvalExample::new("rule body", "r").with_case_id("R-0001"),
            EvalExample::new("see R-0001", "r").with_case_id("R-0002"),
            EvalExample::new("see R-0001", "r").with_case_id("R-0003"),
            EvalExample::new("see R-0001", "r").with_case_id("R-0004"),
        ];
        let refs: Vec<&EvalExample> = examples.iter().collect();
        let error =
            case_references_from_refs_with_caps(&refs, 2, MAX_SPECIAL_ID_PROBES).unwrap_err();
        assert!(matches!(&error, IngestError::Validation(_)), "{error:?}");
        let message = error.to_string();
        assert!(message.contains("case-reference result"), "{message}");
        assert!(message.contains("limit of 2"), "{message}");

        assert_eq!(
            case_references_from_refs_with_caps(&refs, 3, MAX_SPECIAL_ID_PROBES).unwrap(),
            vec![(0, 1), (0, 2), (0, 3)]
        );
    }
}
