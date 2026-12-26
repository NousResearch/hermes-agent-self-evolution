//! Example records, split containers, report shapes, and row normalization.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{DatasetError, Result};

/// Difficulty labels accepted by structured row normalization.
pub const VALID_DIFFICULTIES: [&str; 3] = ["easy", "medium", "hard"];
/// Default difficulty assigned to examples that omit one.
pub const DEFAULT_DIFFICULTY: &str = "medium";
/// Default category assigned to examples that omit one.
pub const DEFAULT_CATEGORY: &str = "general";
/// Default source assigned to examples that omit one.
pub const DEFAULT_SOURCE: &str = "synthetic";
/// Default source assigned to normalized structured rows.
pub const DEFAULT_GOLDEN_SOURCE: &str = "golden";

/// Classification of an expected-behavior label.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LabelKind {
    /// Free-form rubric prose.
    Prose,
    /// A literal answer introduced by `exact:`.
    Exact,
    /// A literal JSON object introduced by `json:`.
    Json,
}

/// Return the label classification for expected-behavior text.
pub fn label_kind(expected_behavior: &str) -> LabelKind {
    let trimmed = expected_behavior.trim_start();
    if trimmed.starts_with("exact:") {
        LabelKind::Exact
    } else if trimmed.starts_with("json:") {
        LabelKind::Json
    } else {
        LabelKind::Prose
    }
}

/// Resolve a literal answer label to its comparison target.
///
/// Leading whitespace is ignored so the label kind and resolved target agree.
/// `exact:<answer>` returns the trimmed answer text. `json:<object>` returns a
/// canonical compact JSON object with sorted keys, rejecting duplicate keys,
/// non-integer numbers, and non-object roots. Any other text is rejected.
pub fn exact_target(expected_behavior: &str) -> Result<String> {
    let expected_behavior = expected_behavior.trim_start();
    if let Some(rest) = expected_behavior.strip_prefix("json:") {
        return hermes_evolve_core::digest::canonical_object(rest)
            .map_err(|error| DatasetError::Validation(error.to_string()));
    }
    if let Some(rest) = expected_behavior.strip_prefix("exact:") {
        let answer = rest.trim();
        if answer.is_empty() {
            return Err(DatasetError::Validation("Missing exact answer".to_owned()));
        }
        return Ok(answer.to_owned());
    }
    Err(DatasetError::Validation("Missing exact answer".to_owned()))
}

fn default_difficulty() -> String {
    DEFAULT_DIFFICULTY.to_owned()
}

fn default_category() -> String {
    DEFAULT_CATEGORY.to_owned()
}

fn default_source() -> String {
    DEFAULT_SOURCE.to_owned()
}

fn is_empty_string(value: &str) -> bool {
    value.is_empty()
}

/// A single evaluation example.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalExample {
    /// What the task asks.
    pub task_input: String,
    /// Rubric describing a good response.
    pub expected_behavior: String,
    /// Difficulty label: `easy`, `medium`, or `hard`.
    #[serde(default = "default_difficulty")]
    pub difficulty: String,
    /// Category used for stratified evaluation.
    #[serde(default = "default_category")]
    pub category: String,
    /// Provenance label such as `synthetic`, `sessiondb`, or `golden`.
    #[serde(default = "default_source")]
    pub source: String,
    /// Group identity; examples sharing a group stay in one split.
    #[serde(default, skip_serializing_if = "is_empty_string")]
    pub group: String,
    /// Stable identifier for curated cases.
    #[serde(default, skip_serializing_if = "is_empty_string")]
    pub case_id: String,
    /// Skill association for curated cases.
    #[serde(default, skip_serializing_if = "is_empty_string")]
    pub skill: String,
}

impl Default for EvalExample {
    fn default() -> Self {
        Self {
            task_input: String::new(),
            expected_behavior: String::new(),
            difficulty: DEFAULT_DIFFICULTY.to_owned(),
            category: DEFAULT_CATEGORY.to_owned(),
            source: DEFAULT_SOURCE.to_owned(),
            group: String::new(),
            case_id: String::new(),
            skill: String::new(),
        }
    }
}

impl EvalExample {
    /// Construct an example with default labels.
    pub fn new(task_input: impl Into<String>, expected_behavior: impl Into<String>) -> Self {
        Self {
            task_input: task_input.into(),
            expected_behavior: expected_behavior.into(),
            ..Self::default()
        }
    }

    /// Return the grouping key used by seeded splitting for an input position.
    pub fn group_key(&self, index: usize) -> String {
        if self.group.is_empty() {
            format!("__example_{index}")
        } else {
            let group = &self.group;
            format!("group:{group}")
        }
    }

    /// Return the label classification of the expected behavior.
    pub fn label_kind(&self) -> LabelKind {
        label_kind(&self.expected_behavior)
    }
}

/// Return the lowercase SHA-256 hex digest of an example's task and rubric.
///
/// The two fields are separated by a NUL byte so different field boundaries
/// cannot collide.
pub fn example_digest(example: &EvalExample) -> String {
    let mut payload =
        String::with_capacity(example.task_input.len() + example.expected_behavior.len() + 1);
    payload.push_str(&example.task_input);
    payload.push('\0');
    payload.push_str(&example.expected_behavior);
    hermes_evolve_core::digest::sha256_str(&payload)
}

/// Dataset partition name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Split {
    /// Training partition.
    Train,
    /// Validation partition.
    Val,
    /// Held-out evaluation partition.
    Holdout,
}

impl Split {
    /// Every split in canonical order.
    pub const ALL: [Self; 3] = [Self::Train, Self::Val, Self::Holdout];

    /// Return the lowercase split name.
    pub const fn as_str(&self) -> &'static str {
        match *self {
            Self::Train => "train",
            Self::Val => "val",
            Self::Holdout => "holdout",
        }
    }

    /// Return the JSONL file name for this split.
    pub fn file_name(self) -> String {
        let name = self.as_str();
        format!("{name}.jsonl")
    }

    /// Parse a split name, rejecting unknown values.
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "train" => Ok(Self::Train),
            "val" => Ok(Self::Val),
            "holdout" => Ok(Self::Holdout),
            other => Err(DatasetError::InvalidSplit(format!(
                "invalid split '{other}': expected train, val, or holdout"
            ))),
        }
    }
}

impl fmt::Display for Split {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for Split {
    type Err = DatasetError;

    fn from_str(value: &str) -> Result<Self> {
        Self::parse(value)
    }
}

impl TryFrom<&str> for Split {
    type Error = DatasetError;

    fn try_from(value: &str) -> Result<Self> {
        Self::parse(value)
    }
}

/// Train, validation, and holdout examples.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetSplit {
    /// Training examples.
    #[serde(default)]
    pub train: Vec<EvalExample>,
    /// Validation examples.
    #[serde(default)]
    pub val: Vec<EvalExample>,
    /// Held-out examples.
    #[serde(default)]
    pub holdout: Vec<EvalExample>,
}

impl DatasetSplit {
    /// Return copied examples in split order: train, val, holdout.
    pub fn all_examples(&self) -> Vec<EvalExample> {
        self.train
            .iter()
            .chain(self.val.iter())
            .chain(self.holdout.iter())
            .cloned()
            .collect()
    }

    /// Consume the dataset and return examples in split order.
    pub fn into_all_examples(self) -> Vec<EvalExample> {
        let mut examples = self.train;
        examples.extend(self.val);
        examples.extend(self.holdout);
        examples
    }

    /// Borrow the examples assigned to one split.
    pub fn split(&self, split: Split) -> &[EvalExample] {
        match split {
            Split::Train => &self.train,
            Split::Val => &self.val,
            Split::Holdout => &self.holdout,
        }
    }

    /// Mutably borrow the examples assigned to one split.
    pub fn split_mut(&mut self, split: Split) -> &mut Vec<EvalExample> {
        match split {
            Split::Train => &mut self.train,
            Split::Val => &mut self.val,
            Split::Holdout => &mut self.holdout,
        }
    }

    /// Return the total number of examples across all splits.
    pub fn len(&self) -> usize {
        self.train.len() + self.val.len() + self.holdout.len()
    }

    /// Return whether every split is empty.
    pub fn is_empty(&self) -> bool {
        self.train.is_empty() && self.val.is_empty() && self.holdout.is_empty()
    }

    /// Return example counts per split.
    pub fn counts(&self) -> SplitCounts {
        SplitCounts {
            train: self.train.len(),
            val: self.val.len(),
            holdout: self.holdout.len(),
        }
    }

    /// Return the number of distinct non-empty groups across all splits.
    pub fn linked_groups(&self) -> usize {
        let mut groups = BTreeSet::new();
        for example in self
            .train
            .iter()
            .chain(self.val.iter())
            .chain(self.holdout.iter())
        {
            if !example.group.is_empty() {
                groups.insert(example.group.as_str());
            }
        }
        groups.len()
    }
}

/// Example counts for each split.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitCounts {
    /// Number of training examples.
    #[serde(default)]
    pub train: usize,
    /// Number of validation examples.
    #[serde(default)]
    pub val: usize,
    /// Number of held-out examples.
    #[serde(default)]
    pub holdout: usize,
}

impl SplitCounts {
    /// Return the total count across splits.
    pub const fn total(self) -> usize {
        self.train + self.val + self.holdout
    }

    /// Return the count for one split.
    pub const fn get(self, split: Split) -> usize {
        match split {
            Split::Train => self.train,
            Split::Val => self.val,
            Split::Holdout => self.holdout,
        }
    }
}

/// A repeated task identity located within a dataset.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepeatedTask {
    /// Split containing the first occurrence.
    pub first_split: String,
    /// One-based position of the first occurrence within its split.
    pub first: usize,
    /// Split containing the repeat.
    pub split: String,
    /// One-based position of the repeat within its split.
    pub repeat: usize,
}

/// Finding kind for duplicate normalized inputs.
pub const KIND_DUPLICATE_INPUT: &str = "duplicate_input";
/// Finding kind for duplicate case identifiers.
pub const KIND_DUPLICATE_ID: &str = "duplicate_id";
/// Finding kind for explicit groups shared across splits.
pub const KIND_SHARED_GROUP: &str = "shared_group";
/// Finding kind for one case mentioning another case identifier.
pub const KIND_CASE_REFERENCE: &str = "case_reference";
/// Finding kind for near-duplicate inputs, which is a warning.
pub const KIND_NEAR_DUPLICATE: &str = "near_duplicate";
/// Finding kind reported when an audit cannot complete.
///
/// This kind is a hard error: a report containing it never counts as clean.
pub const KIND_AUDIT_ERROR: &str = "audit_error";

/// One cross-split leakage finding.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LeakageFinding {
    /// Finding kind: `duplicate_id`, `shared_group`, `duplicate_input`,
    /// `case_reference`, or `near_duplicate`.
    pub kind: String,
    /// Locations of the two cases as `split:index / split:index`.
    pub key: String,
    /// Sorted names of the splits involved.
    pub splits: Vec<String>,
    /// Token Jaccard similarity for `near_duplicate` findings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub similarity: Option<f64>,
}

/// Cheap diversity metrics for a set of examples.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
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
    /// Number of pairs at or above the near-duplicate similarity.
    pub near_duplicate_pairs: usize,
}

/// Label distributions and literal answer coverage for a dataset.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LabelCoverage {
    /// Total examples inspected.
    pub total: usize,
    /// Counts keyed by difficulty label.
    pub difficulties: BTreeMap<String, usize>,
    /// Counts keyed by category label.
    pub categories: BTreeMap<String, usize>,
    /// Counts keyed by source label.
    pub sources: BTreeMap<String, usize>,
    /// Number of `exact:` literal labels.
    pub exact_labels: usize,
    /// Number of `json:` literal labels.
    pub json_labels: usize,
}

/// Split sizes and realized proportions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SplitBalance {
    /// Training examples.
    pub train: usize,
    /// Validation examples.
    pub val: usize,
    /// Held-out examples.
    pub holdout: usize,
    /// Total examples.
    pub total: usize,
    /// Fraction of examples in train.
    pub train_ratio: f64,
    /// Fraction of examples in val.
    pub val_ratio: f64,
    /// Fraction of examples in holdout.
    pub holdout_ratio: f64,
}

/// One current holdout row exposed in an earlier development split.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreviousExposure {
    /// One-based position in the current holdout.
    pub holdout: usize,
    /// First prior location as `train:index` or `val:index`.
    pub previous: String,
    /// Matching key kind: `task`, `id`, or `group`.
    pub kind: String,
}

/// Summary produced by a dataset audit.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AuditReport {
    /// Whether the dataset has no hard leakage, repeated tasks, or prior exposure.
    pub ok: bool,
    /// Repeated task occurrences across all splits.
    #[serde(default)]
    pub repeated_tasks: Vec<RepeatedTask>,
    /// Example counts per split.
    #[serde(default)]
    pub splits: SplitCounts,
    /// Number of distinct non-empty groups across all splits.
    #[serde(default)]
    pub linked_groups: usize,
    /// Diversity metrics across every example.
    #[serde(default)]
    pub diversity: DiversityReport,
    /// Cross-split leakage findings, including near-duplicate warnings.
    #[serde(default)]
    pub leakage: Vec<LeakageFinding>,
    /// Holdout exposure findings when a previous development split was supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_exposure: Option<Vec<PreviousExposure>>,
}

/// Averaged diversity metrics over several seeds.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SamplingSummary {
    /// Mean number of distinct categories.
    pub categories: f64,
    /// Mean normalized category entropy.
    pub category_entropy: f64,
    /// Mean pairwise token distance.
    pub mean_pairwise_distance: f64,
    /// Mean minimum pairwise token distance.
    pub min_pairwise_distance: f64,
    /// Mean near-duplicate pair count.
    pub near_duplicate_pairs: f64,
}

/// Comparison of diverse selection against uniform seeded sampling.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SamplingComparison {
    /// Requested selection size after clamping to the available examples.
    pub k: usize,
    /// Number of seeds averaged.
    pub trials: usize,
    /// Number of examples in the pool.
    pub pool: usize,
    /// Averaged diverse selection metrics.
    pub diverse: SamplingSummary,
    /// Averaged uniform sampling metrics.
    pub random: SamplingSummary,
}

/// Convert one decoded JSON row into an [`EvalExample`].
///
/// Accepts both the native shape (`task_input`, `expected_behavior`, optional
/// labels) and the structured shape (`input`, `expected`, `judge`, `id`,
/// `skill`) used by curated suites. `location` prefixes validation messages,
/// typically `path:line`.
pub fn normalize_case(row: &Value, location: &str) -> Result<EvalExample> {
    let Some(object) = row.as_object() else {
        return Err(DatasetError::Validation(format!(
            "{location}: expected a JSON object, got {}",
            json_type_name(row)
        )));
    };
    let task_input = normalize_task_input(object, location)?;
    let expected = object
        .get("expected_behavior")
        .or_else(|| object.get("expected"))
        .filter(|value| !value.is_null());
    let judge = object.get("judge").filter(|value| !value.is_null());
    validate_expected_and_judge(expected, judge, location)?;
    let rubric = build_rubric(expected, judge, location)?;

    let difficulty = text_field(object, "difficulty", DEFAULT_DIFFICULTY, location)?.to_lowercase();
    if !VALID_DIFFICULTIES.contains(&difficulty.as_str()) {
        let allowed = VALID_DIFFICULTIES.join("', '");
        return Err(DatasetError::Validation(format!(
            "{location}: difficulty must be one of ('{allowed}'), got '{difficulty}'"
        )));
    }
    let mut category = text_field(object, "category", "", location)?;
    if category.is_empty()
        && let Some(Value::Object(expected_map)) = expected
        && let Some(Value::String(value)) = expected_map.get("category")
    {
        value.trim().clone_into(&mut category);
    }
    let category = if category.is_empty() {
        DEFAULT_CATEGORY.to_owned()
    } else {
        category
    };
    let source = text_field(object, "source", DEFAULT_GOLDEN_SOURCE, location)?;
    let group = text_field(object, "group", "", location)?;
    let name_id = text_field(object, "id", "", location)?;
    let case_id = if name_id.is_empty() {
        text_field(object, "case_id", "", location)?
    } else {
        name_id
    };
    let skill = text_field(object, "skill", "", location)?;

    Ok(EvalExample {
        task_input,
        expected_behavior: rubric,
        difficulty,
        category,
        source,
        group,
        case_id,
        skill,
    })
}

fn normalize_task_input(object: &serde_json::Map<String, Value>, location: &str) -> Result<String> {
    let Some(task_value) = object.get("task_input").or_else(|| object.get("input")) else {
        return Err(DatasetError::Validation(format!(
            "{location}: missing task_input/input"
        )));
    };
    if !value_is_nonempty(Some(task_value)) {
        return Err(DatasetError::Validation(format!(
            "{location}: missing task_input/input"
        )));
    }
    Ok(match task_value {
        Value::String(text) => text.trim().to_owned(),
        other => python_json(other),
    })
}

fn validate_expected_and_judge(
    expected: Option<&Value>,
    judge: Option<&Value>,
    location: &str,
) -> Result<()> {
    for (name, value) in [("expected", expected), ("judge", judge)] {
        if let Some(value) = value
            && !matches!(value, Value::String(_) | Value::Object(_) | Value::Array(_))
        {
            return Err(DatasetError::Validation(format!(
                "{location}: {name} must be a string, object or list"
            )));
        }
    }
    if !value_is_nonempty(expected) && !value_is_nonempty(judge) {
        return Err(DatasetError::Validation(format!(
            "{location}: missing expected_behavior/expected/judge"
        )));
    }
    if let Some(Value::Object(expected_map)) = expected {
        let include = label_set(expected_map.get("must_include"));
        let avoid = label_set(expected_map.get("must_avoid"));
        let conflicts: Vec<&String> = include.intersection(&avoid).collect();
        if !conflicts.is_empty() {
            let rendered = conflicts
                .iter()
                .map(|label| format!("'{label}'"))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(DatasetError::Validation(format!(
                "{location}: must_include and must_avoid contradict: [{rendered}]"
            )));
        }
    }
    Ok(())
}

fn build_rubric(expected: Option<&Value>, judge: Option<&Value>, location: &str) -> Result<String> {
    let mut judge = judge;
    if let Some(Value::String(text)) = expected
        && label_kind(text) != LabelKind::Prose
    {
        if value_is_nonempty(judge) {
            return Err(DatasetError::Validation(format!(
                "{location}: separate exact: or json: answers from judge criteria"
            )));
        }
        judge = None;
    }
    if let (Some(Value::String(text)), None) = (expected, judge) {
        return Ok(text.trim().to_owned());
    }
    let mut parts = Vec::new();
    if let Some(value) = expected
        && value_is_nonempty(Some(value))
    {
        parts.push(render_rubric(value, "Expected"));
    }
    if let Some(value) = judge
        && value_is_nonempty(Some(value))
    {
        parts.push(render_rubric(value, "Judge"));
    }
    Ok(parts.join("\n\n"))
}

fn text_field(
    object: &serde_json::Map<String, Value>,
    name: &str,
    default: &str,
    location: &str,
) -> Result<String> {
    match object.get(name) {
        None | Some(Value::Null) => Ok(default.to_owned()),
        Some(Value::String(value)) => {
            let trimmed = value.trim();
            if trimmed.is_empty() {
                Ok(default.to_owned())
            } else {
                Ok(trimmed.to_owned())
            }
        }
        Some(_) => Err(DatasetError::Validation(format!(
            "{location}: {name} must be a string"
        ))),
    }
}

fn value_is_nonempty(value: Option<&Value>) -> bool {
    match value {
        Some(Value::String(text)) => !text.trim().is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        _ => false,
    }
}

/// Normalize a `must_include` / `must_avoid` value into whole labels.
///
/// A JSON string is one label, never a sequence of single-character labels, so
/// overlapping strings do not produce phantom contradictions.
fn label_set(value: Option<&Value>) -> BTreeSet<String> {
    match value {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .map(|item| item.trim().to_lowercase())
            .filter(|item| !item.is_empty())
            .collect(),
        Some(Value::String(text)) => {
            let label = text.trim().to_lowercase();
            if label.is_empty() {
                BTreeSet::new()
            } else {
                BTreeSet::from([label])
            }
        }
        _ => BTreeSet::new(),
    }
}

fn render_value(value: &Value) -> String {
    match value {
        Value::String(text) => text.trim().to_owned(),
        other => python_json(other),
    }
}

fn render_rubric(value: &Value, title: &str) -> String {
    match value {
        Value::String(text) => {
            let text = text.trim();
            format!("{title}: {text}")
        }
        Value::Array(items) => {
            let mut lines = vec![format!("{title}:")];
            for item in items {
                let rendered = render_value(item);
                lines.push(format!("- {rendered}"));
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
                if let (Some(label), Value::Array(items)) = (label, item) {
                    lines.push(format!("{label}:"));
                    for entry in items {
                        let rendered = render_value(entry);
                        lines.push(format!("  - {rendered}"));
                    }
                } else {
                    let rendered = render_value(item);
                    lines.push(format!("- {key}: {rendered}"));
                }
            }
            lines.join("\n")
        }
        other => {
            let rendered = render_value(other);
            format!("{title}: {rendered}")
        }
    }
}

fn python_json(value: &Value) -> String {
    match value {
        Value::Null => "null".to_owned(),
        Value::Bool(flag) => (if *flag { "true" } else { "false" }).to_owned(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => serde_json::to_string(text).unwrap_or_default(),
        Value::Array(items) => {
            let rendered = items.iter().map(python_json).collect::<Vec<_>>().join(", ");
            format!("[{rendered}]")
        }
        Value::Object(map) => {
            let sorted: BTreeMap<&str, &Value> = map
                .iter()
                .map(|(key, value)| (key.as_str(), value))
                .collect();
            let rendered = sorted
                .iter()
                .map(|(key, item)| {
                    let key_text = serde_json::to_string(key).unwrap_or_default();
                    let entry = python_json(item);
                    format!("{key_text}: {entry}")
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!("{{{rendered}}}")
        }
    }
}

fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(number) => {
            if number.is_i64() || number.is_u64() {
                "int"
            } else {
                "float"
            }
        }
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}
