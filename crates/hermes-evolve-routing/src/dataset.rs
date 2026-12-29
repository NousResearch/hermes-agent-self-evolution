//! Labelled routing requests with explicit no-skill labels and split integrity.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use hermes_evolve_core::digest::sha256_str;
use serde::Serialize;
use serde_json::{Map, Value};

use crate::catalog::SkillCatalog;
use crate::error::{Result, RoutingError};
use crate::util::{
    ascii_words, count_value, is_word_byte, json_string, python_repr, python_str_json,
    python_truthy_json, ratio, round_places, split_lines, u64_to_f64,
};

/// Names of the supported data splits.
pub const SPLITS: &[&str] = &["train", "dev", "test"];
/// Names of the supported example kinds.
pub const KINDS: &[&str] = &["positive", "hard_negative", "no_skill"];

/// Maximum dataset file size accepted by [`RoutingDataset::load`].
const MAX_DATASET_BYTES: usize = 64 * 1024 * 1024;
/// Maximum single JSONL line length accepted by [`RoutingDataset::load`].
const MAX_LINE_BYTES: usize = 1024 * 1024;
/// Maximum candidate pairs compared during near-duplicate detection.
pub const MAX_NEAR_DUP_COMPARISONS: usize = 2_000_000;
/// Maximum near-duplicate findings emitted before scanning stops.
pub const MAX_NEAR_DUP_PAIRS: usize = 1_000;
/// Alias for [`MAX_NEAR_DUP_PAIRS`] naming the reported finding cap.
pub const MAX_NEAR_DUP_REPORTED: usize = MAX_NEAR_DUP_PAIRS;
/// Words excluded from the description overlap check.
const OVERLAP_STOP: &[&str] = &[
    "a", "an", "the", "to", "and", "or", "of", "for", "in", "on", "my", "me", "i", "it", "with",
    "via", "from", "is", "this", "that", "can", "you",
];

/// Normalizes text to lowercase ASCII alphanumeric words separated by spaces.
pub fn normalize(text: &str) -> String {
    let lowered = text.to_lowercase();
    ascii_words(&lowered).join(" ")
}

/// Returns the raw lowercase word set of a text.
fn raw_token_set(text: &str) -> BTreeSet<String> {
    let lowered = text.to_lowercase();
    ascii_words(&lowered)
        .into_iter()
        .map(str::to_owned)
        .collect()
}

/// One user request. `expected` is `None` when no skill should load.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RoutingExample {
    /// Unique request identifier.
    pub id: String,
    /// Literal request text.
    pub query: String,
    /// Expected skill name, or `None` for an abstention.
    pub expected: Option<String>,
    /// Split the request belongs to.
    pub split: String,
    /// Kind of example: positive, hard_negative, or no_skill.
    pub kind: String,
    /// Decoy skill name for a hard negative.
    pub decoy: Option<String>,
    /// Origin label of the example.
    pub source: String,
    /// Optional free-form review notes.
    pub notes: String,
}

impl Default for RoutingExample {
    fn default() -> Self {
        Self {
            id: String::new(),
            query: String::new(),
            expected: None,
            split: "test".to_owned(),
            kind: "positive".to_owned(),
            decoy: None,
            source: "golden".to_owned(),
            notes: String::new(),
        }
    }
}

impl RoutingExample {
    /// Creates an example with default split, kind, source, and notes.
    pub fn new(id: impl Into<String>, query: impl Into<String>, expected: Option<&str>) -> Self {
        Self {
            id: id.into(),
            query: query.into(),
            expected: expected.map(str::to_owned),
            ..Self::default()
        }
    }

    /// Sets the split.
    pub fn with_split(mut self, split: impl Into<String>) -> Self {
        self.split = split.into();
        self
    }

    /// Sets the kind.
    pub fn with_kind(mut self, kind: impl Into<String>) -> Self {
        self.kind = kind.into();
        self
    }

    /// Sets the decoy skill.
    pub fn with_decoy(mut self, decoy: impl Into<String>) -> Self {
        self.decoy = Some(decoy.into());
        self
    }

    /// Sets the source label.
    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source = source.into();
        self
    }

    /// Sets the notes.
    pub fn with_notes(mut self, notes: impl Into<String>) -> Self {
        self.notes = notes.into();
        self
    }

    /// Converts the example into a JSON object with the reference field names.
    pub fn to_dict(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }

    /// Builds an example from a JSON object, validating field types.
    pub fn from_dict(data: &Value) -> Result<Self> {
        let Some(object) = data.as_object() else {
            return Err(RoutingError::Value("example must be an object".to_owned()));
        };
        let id = required_scalar(object, "id")?;
        let query = required_scalar(object, "query")?;
        let expected = optional_string(object, "expected")?;
        let decoy = optional_string(object, "decoy")?;
        let split = defaulted_string(object, "split", "test")?;
        let kind = defaulted_string(object, "kind", "positive")?;
        let source = defaulted_string(object, "source", "golden")?;
        let notes = defaulted_string(object, "notes", "")?;
        Ok(Self {
            id,
            query,
            expected,
            split,
            kind,
            decoy,
            source,
            notes,
        })
    }
}

/// Reads a required scalar field using Python `str()` semantics.
fn required_scalar(object: &Map<String, Value>, key: &str) -> Result<String> {
    let value = object
        .get(key)
        .ok_or_else(|| RoutingError::Value(format!("missing field '{key}'")))?;
    if value.is_array() || value.is_object() {
        return Err(RoutingError::Value(format!(
            "field '{key}' must be a scalar"
        )));
    }
    Ok(python_str_json(value))
}

/// Reads an optional nullable string field.
fn optional_string(object: &Map<String, Value>, key: &str) -> Result<Option<String>> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(RoutingError::Value(format!(
            "field '{key}' must be a string or null"
        ))),
    }
}

/// Reads a string field with a fallback when the key is absent.
fn defaulted_string(object: &Map<String, Value>, key: &str, default: &str) -> Result<String> {
    match object.get(key) {
        None => Ok(default.to_owned()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(_) => Err(RoutingError::Value(format!(
            "field '{key}' must be a string"
        ))),
    }
}

/// A labelled routing dataset.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct RoutingDataset {
    /// Examples in file order.
    pub examples: Vec<RoutingExample>,
}

impl RoutingDataset {
    /// Creates a dataset from examples.
    pub fn new(examples: Vec<RoutingExample>) -> Self {
        Self { examples }
    }

    /// Loads a bounded JSONL file of routing examples.
    ///
    /// The read refuses symlinked paths and non-regular files through the
    /// shared no-follow open. A leaf swapped for a link between the
    /// component check and the open fails closed; swapping an ancestor
    /// directory inside that window is a residual of the shared opener.
    pub fn load(path: &Path) -> Result<Self> {
        let text = read_dataset_text(path)?;
        let mut examples = Vec::new();
        for (number, line) in split_lines(&text).into_iter().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            if line.len() > MAX_LINE_BYTES {
                return Err(bad_line(path, number + 1, "line exceeds size limit"));
            }
            let value: Value = serde_json::from_str(line)
                .map_err(|error| bad_line(path, number + 1, &error.to_string()))?;
            let example = RoutingExample::from_dict(&value)
                .map_err(|error| bad_line(path, number + 1, &error.to_string()))?;
            examples.push(example);
        }
        Ok(Self { examples })
    }

    /// Writes the dataset as JSONL with the reference formatting.
    ///
    /// The rows are committed through an atomic temporary-file rename, so a
    /// reader never observes a half-written dataset and a symlinked target is
    /// refused instead of clobbered.
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let mut text = String::new();
        for example in &self.examples {
            text.push_str(&example_json_default(example));
            text.push('\n');
        }
        hermes_evolve_core::fs::write_atomic(path, text.as_bytes()).map_err(|error| match error {
            hermes_evolve_core::EvolutionError::Io(io) => RoutingError::Io(io),
            other => RoutingError::Value(other.to_string()),
        })
    }

    /// Returns a dataset containing only examples of one split.
    pub fn split(&self, name: &str) -> Self {
        Self {
            examples: self
                .examples
                .iter()
                .filter(|example| example.split == name)
                .cloned()
                .collect(),
        }
    }

    /// Returns the SHA-256 digest of the canonical dataset encoding.
    pub fn digest(&self) -> String {
        let rows: Vec<String> = self.examples.iter().map(example_digest_json).collect();
        let payload = format!("[{}]", rows.join(","));
        sha256_str(&payload)
    }
}

/// Wraps a per-line parse failure with the file name and line number.
fn bad_line(path: &Path, number: usize, detail: &str) -> RoutingError {
    RoutingError::Value(format!(
        "{}:{number}: bad routing example: {detail}",
        path.display()
    ))
}

/// Reads a bounded UTF-8 dataset without following symbolic links.
///
/// The oversize refusal keeps the reference text, and decoding happens here
/// so a UTF-8 failure is reported as an I/O error like `read_to_string`.
fn read_dataset_text(path: &Path) -> Result<String> {
    let bytes = hermes_evolve_core::fs::read_regular_file_bounded(path, MAX_DATASET_BYTES)
        .map_err(|error| match error.kind() {
            std::io::ErrorKind::InvalidData => RoutingError::Value(format!(
                "{}: dataset exceeds {MAX_DATASET_BYTES} bytes",
                path.display()
            )),
            _ => RoutingError::Io(error),
        })?;
    String::from_utf8(bytes).map_err(|error| {
        RoutingError::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, error))
    })
}

/// Renders an optional string as a JSON value.
fn optional_json_ascii(value: Option<&str>) -> String {
    value.map_or_else(|| "null".to_owned(), |text| json_string(text, true))
}

/// Builds one row of the canonical digest payload.
fn example_digest_json(example: &RoutingExample) -> String {
    format!(
        "{{\"decoy\":{},\"expected\":{},\"id\":{},\"kind\":{},\"notes\":{},\"query\":{},\"source\":{},\"split\":{}}}",
        optional_json_ascii(example.decoy.as_deref()),
        optional_json_ascii(example.expected.as_deref()),
        json_string(&example.id, true),
        json_string(&example.kind, true),
        json_string(&example.notes, true),
        json_string(&example.query, true),
        json_string(&example.source, true),
        json_string(&example.split, true),
    )
}

/// Builds one JSONL line with the reference default spacing and key order.
fn example_json_default(example: &RoutingExample) -> String {
    let optional = |value: &Option<String>| {
        value
            .as_deref()
            .map_or_else(|| "null".to_owned(), |text| json_string(text, false))
    };
    format!(
        "{{\"id\": {}, \"query\": {}, \"expected\": {}, \"split\": {}, \"kind\": {}, \"decoy\": {}, \"source\": {}, \"notes\": {}}}",
        json_string(&example.id, false),
        json_string(&example.query, false),
        optional(&example.expected),
        json_string(&example.split, false),
        json_string(&example.kind, false),
        optional(&example.decoy),
        json_string(&example.source, false),
        json_string(&example.notes, false),
    )
}

/// Report returned by [`check_integrity`].
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct IntegrityReport {
    /// Validation errors; any error fails the report.
    pub errors: Vec<String>,
    /// Non-fatal findings.
    pub warnings: Vec<String>,
    /// Summary counters keyed by report name.
    pub counts: BTreeMap<String, Value>,
}

impl IntegrityReport {
    /// Reports whether the dataset passed all error checks.
    pub fn ok(&self) -> bool {
        self.errors.is_empty()
    }

    /// Renders the report as a JSON object.
    pub fn as_dict(&self) -> Value {
        let mut object = Map::new();
        object.insert("ok".to_owned(), Value::Bool(self.ok()));
        object.insert(
            "errors".to_owned(),
            Value::Array(self.errors.iter().cloned().map(Value::String).collect()),
        );
        object.insert(
            "warnings".to_owned(),
            Value::Array(self.warnings.iter().cloned().map(Value::String).collect()),
        );
        object.insert(
            "counts".to_owned(),
            Value::Object(self.counts.clone().into_iter().collect()),
        );
        Value::Object(object)
    }
}

/// Options controlling [`check_integrity_with`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntegrityOptions {
    /// Jaccard similarity threshold for cross-split near duplicates.
    pub near_dup_jaccard: f64,
    /// Whether blinding findings are errors instead of warnings.
    pub blind: bool,
}

impl Default for IntegrityOptions {
    fn default() -> Self {
        Self {
            near_dup_jaccard: 0.8,
            blind: true,
        }
    }
}

/// Checks split integrity, labels, and blinding with default options.
pub fn check_integrity(
    dataset: &RoutingDataset,
    catalog: Option<&SkillCatalog>,
) -> IntegrityReport {
    check_integrity_with(dataset, catalog, 0.8, true)
}

/// Checks split integrity, labels, and blinding with explicit options.
pub fn check_integrity_with(
    dataset: &RoutingDataset,
    catalog: Option<&SkillCatalog>,
    near_dup_jaccard: f64,
    blind: bool,
) -> IntegrityReport {
    let options = IntegrityOptions {
        near_dup_jaccard,
        blind,
    };
    check_integrity_options(dataset, catalog, &options)
}

/// Checks split integrity, labels, and blinding using an options value.
pub fn check_integrity_options(
    dataset: &RoutingDataset,
    catalog: Option<&SkillCatalog>,
    options: &IntegrityOptions,
) -> IntegrityReport {
    let mut report = IntegrityReport::default();
    let names: BTreeSet<String> = catalog.map_or_else(BTreeSet::new, SkillCatalog::names);
    let by_split = validate_examples(dataset, catalog, &names, &mut report);
    check_exact_duplicates(dataset, &mut report);
    let splits: Vec<String> = by_split.keys().cloned().collect();
    if splits.len() > 1 {
        check_near_duplicates(&by_split, &splits, options.near_dup_jaccard, &mut report);
    }
    if catalog.is_some() {
        check_blinding(dataset, catalog, &names, options.blind, &mut report);
    }
    finish_counts(dataset, catalog, &by_split, &names, &mut report);
    report
}

/// Validates individual examples and groups them by split.
fn validate_examples<'a>(
    dataset: &'a RoutingDataset,
    catalog: Option<&SkillCatalog>,
    names: &BTreeSet<String>,
    report: &mut IntegrityReport,
) -> BTreeMap<String, Vec<&'a RoutingExample>> {
    let mut ids: BTreeSet<String> = BTreeSet::new();
    let mut by_split: BTreeMap<String, Vec<&'a RoutingExample>> = BTreeMap::new();
    for example in &dataset.examples {
        if !ids.insert(example.id.clone()) {
            report.errors.push(format!("duplicate id {}", example.id));
        }
        if !SPLITS.contains(&example.split.as_str()) {
            report.errors.push(format!(
                "{}: unknown split {}",
                example.id,
                python_repr(&example.split)
            ));
        }
        if !KINDS.contains(&example.kind.as_str()) {
            report.errors.push(format!(
                "{}: unknown kind {}",
                example.id,
                python_repr(&example.kind)
            ));
        }
        if example.kind == "no_skill" && example.expected.is_some() {
            report.errors.push(format!(
                "{}: no_skill example must have expected=null",
                example.id
            ));
        }
        if example.kind == "positive" && example.expected.is_none() {
            report.errors.push(format!(
                "{}: positive example needs an expected skill",
                example.id
            ));
        }
        if example.kind == "hard_negative" && example.decoy.as_deref().is_none_or(str::is_empty) {
            report
                .errors
                .push(format!("{}: hard_negative needs a decoy skill", example.id));
        }
        if example.decoy.is_some() && example.decoy == example.expected {
            report
                .errors
                .push(format!("{}: decoy equals expected", example.id));
        }
        if catalog.is_some() {
            for (label, what) in [(&example.expected, "expected"), (&example.decoy, "decoy")] {
                if let Some(label) = label
                    && !names.contains(label)
                {
                    report.errors.push(format!(
                        "{}: {what} skill {} not in catalog",
                        example.id,
                        python_repr(label)
                    ));
                }
            }
        }
        by_split
            .entry(example.split.clone())
            .or_default()
            .push(example);
    }
    by_split
}

/// Flags identical normalized requests that appear in different splits.
fn check_exact_duplicates(dataset: &RoutingDataset, report: &mut IntegrityReport) {
    let mut seen: BTreeMap<String, (String, String)> = BTreeMap::new();
    for example in &dataset.examples {
        let key = normalize(&example.query);
        if let Some((first_id, first_split)) = seen.get(&key)
            && *first_split != example.split
        {
            report.errors.push(format!(
                "{}: identical query also in split {first_split} ({first_id})",
                example.id
            ));
        }
        seen.entry(key)
            .or_insert_with(|| (example.id.clone(), example.split.clone()));
    }
}

/// Builds prefix tokens for the exact Jaccard join.
fn prefix_tokens(
    tokens: &BTreeSet<String>,
    freq: &BTreeMap<String, usize>,
    threshold: f64,
) -> Vec<String> {
    let total = tokens.len();
    let mut ordered: Vec<&String> = tokens.iter().collect();
    ordered.sort_by(|left, right| {
        let left_freq = freq.get(left.as_str()).copied().unwrap_or(0);
        let right_freq = freq.get(right.as_str()).copied().unwrap_or(0);
        left_freq
            .cmp(&right_freq)
            .then_with(|| left.as_str().cmp(right.as_str()))
    });
    let mut out = Vec::new();
    for (index, token) in ordered.into_iter().enumerate() {
        let remaining = total - index;
        if ratio(remaining, total) < threshold {
            break;
        }
        out.push(token.clone());
    }
    out
}

/// Indexed row used for cross-split near-duplicate comparison.
type NearDupRow<'a> = (&'a RoutingExample, BTreeSet<String>, String);

/// Validates examples and flags near duplicates across splits.
fn check_near_duplicates(
    by_split: &BTreeMap<String, Vec<&RoutingExample>>,
    splits: &[String],
    threshold: f64,
    report: &mut IntegrityReport,
) {
    let rows: BTreeMap<String, Vec<NearDupRow<'_>>> = splits
        .iter()
        .map(|split| {
            let entries = by_split.get(split).map_or_else(Vec::new, |examples| {
                examples
                    .iter()
                    .map(|example| {
                        (
                            *example,
                            raw_token_set(&example.query),
                            normalize(&example.query),
                        )
                    })
                    .collect()
            });
            (split.clone(), entries)
        })
        .collect();
    let mut freq: BTreeMap<String, usize> = BTreeMap::new();
    for group in rows.values() {
        for (_, tokens, _) in group {
            for token in tokens {
                *freq.entry(token.clone()).or_insert(0) += 1;
            }
        }
    }
    let mut comparisons = 0usize;
    let mut findings = 0usize;
    for (position, left_split) in splits.iter().enumerate() {
        for right_split in &splits[position + 1..] {
            let Some(left_rows) = rows.get(left_split) else {
                continue;
            };
            let Some(right_rows) = rows.get(right_split) else {
                continue;
            };
            let mut postings: BTreeMap<String, Vec<usize>> = BTreeMap::new();
            for (index, (_, tokens, _)) in right_rows.iter().enumerate() {
                for token in prefix_tokens(tokens, &freq, threshold) {
                    postings.entry(token).or_default().push(index);
                }
            }
            for (left, left_tokens, left_normalized) in left_rows {
                if left_tokens.is_empty() {
                    continue;
                }
                let candidates: BTreeSet<usize> = if threshold > 0.0 {
                    let mut set = BTreeSet::new();
                    for token in prefix_tokens(left_tokens, &freq, threshold) {
                        if let Some(indices) = postings.get(&token) {
                            set.extend(indices.iter().copied());
                        }
                    }
                    set
                } else {
                    (0..right_rows.len()).collect()
                };
                for index in candidates {
                    if comparisons >= MAX_NEAR_DUP_COMPARISONS {
                        report.errors.push(format!(
                            "near-duplicate comparisons exceed {MAX_NEAR_DUP_COMPARISONS}"
                        ));
                        return;
                    }
                    comparisons += 1;
                    let Some((right, right_tokens, right_normalized)) = right_rows.get(index)
                    else {
                        continue;
                    };
                    if right_tokens.is_empty() {
                        continue;
                    }
                    let shared = left_tokens
                        .iter()
                        .filter(|token| right_tokens.contains(*token))
                        .count();
                    let union = left_tokens.len() + right_tokens.len() - shared;
                    if ratio(shared, union) >= threshold && left_normalized != right_normalized {
                        if findings.saturating_add(1) >= MAX_NEAR_DUP_PAIRS {
                            report.errors.push(format!(
                                "near-duplicate findings exceed {MAX_NEAR_DUP_PAIRS}"
                            ));
                            return;
                        }
                        findings += 1;
                        report.errors.push(format!(
                            "near-duplicate across splits: {}({}) ~ {}({})",
                            left.id, left_split, right.id, right_split
                        ));
                    }
                }
            }
        }
    }
}

/// Reports whether a normalized skill name appears verbatim in a query.
fn name_verbatim(query: &str, normalized_name: &str) -> bool {
    if normalized_name.is_empty() {
        return query.is_empty();
    }
    let bytes = query.as_bytes();
    let mut start = 0;
    while start < bytes.len() {
        let Some(offset) = query[start..].find(normalized_name) else {
            return false;
        };
        let position = start + offset;
        let end = position + normalized_name.len();
        let before_ok = position == 0 || !is_word_byte(bytes[position - 1]);
        let after_ok = end == bytes.len() || !is_word_byte(bytes[end]);
        if before_ok && after_ok {
            return true;
        }
        start = position + 1;
    }
    false
}

/// Removes stop words from the raw token set of a text.
fn overlap_tokens(text: &str) -> BTreeSet<String> {
    raw_token_set(text)
        .into_iter()
        .filter(|token| !OVERLAP_STOP.contains(&token.as_str()))
        .collect()
}

/// Checks literal skill names and description overlaps in positive examples.
fn check_blinding(
    dataset: &RoutingDataset,
    catalog: Option<&SkillCatalog>,
    names: &BTreeSet<String>,
    blind: bool,
    report: &mut IntegrityReport,
) {
    let Some(catalog) = catalog else {
        return;
    };
    let patterns: Vec<(&str, String)> = names
        .iter()
        .filter(|name| name.chars().count() > 3)
        .map(|name| (name.as_str(), normalize(name)))
        .collect();
    let mut overlaps = Vec::new();
    for example in &dataset.examples {
        if example.kind != "positive" {
            continue;
        }
        let query = normalize(&example.query);
        for (name, normalized_name) in &patterns {
            if name_verbatim(&query, normalized_name) {
                let message = format!(
                    "{}: query names skill {} verbatim (unblinded)",
                    example.id,
                    python_repr(name)
                );
                if blind {
                    report.errors.push(message);
                } else {
                    report.warnings.push(message);
                }
            }
        }
        let Some(expected) = example.expected.as_deref().filter(|text| !text.is_empty()) else {
            continue;
        };
        if !names.contains(expected) {
            continue;
        }
        let Some(entry) = catalog.get(expected) else {
            continue;
        };
        let query_tokens = overlap_tokens(&example.query);
        let description_tokens = overlap_tokens(&entry.description);
        let shared = query_tokens
            .iter()
            .filter(|token| description_tokens.contains(*token))
            .count();
        let overlap = ratio(shared, query_tokens.len().max(1));
        overlaps.push(overlap);
        if overlap > 0.5 {
            let message = format!(
                "{}: {:.0}% of query words copied from expected description",
                example.id,
                overlap * 100.0
            );
            if blind {
                report.errors.push(message);
            } else {
                report.warnings.push(message);
            }
        }
    }
    let count = u64::try_from(overlaps.len().max(1)).unwrap_or(u64::MAX);
    let total: f64 = overlaps.iter().sum();
    let mean = round_places(total / u64_to_f64(count), 4);
    let mean_value = serde_json::Number::from_f64(mean).map_or(Value::Null, Value::Number);
    report
        .counts
        .insert("mean_description_overlap".to_owned(), mean_value);
}

/// Adds summary counters and coverage warnings to a report.
fn finish_counts(
    dataset: &RoutingDataset,
    catalog: Option<&SkillCatalog>,
    by_split: &BTreeMap<String, Vec<&RoutingExample>>,
    names: &BTreeSet<String>,
    report: &mut IntegrityReport,
) {
    report
        .counts
        .insert("examples".to_owned(), count_value(dataset.examples.len()));
    for (split, examples) in by_split {
        report
            .counts
            .insert(format!("split_{split}"), count_value(examples.len()));
    }
    for kind in KINDS {
        let count = dataset
            .examples
            .iter()
            .filter(|example| example.kind == *kind)
            .count();
        report
            .counts
            .insert(format!("kind_{kind}"), count_value(count));
    }
    if catalog.is_none() {
        return;
    }
    let covered: BTreeSet<String> = dataset
        .examples
        .iter()
        .filter(|example| example.split == "test")
        .filter_map(|example| {
            example
                .expected
                .as_deref()
                .filter(|text| !text.is_empty())
                .map(str::to_owned)
        })
        .collect();
    report.counts.insert(
        "test_skill_coverage".to_owned(),
        Value::String(format!("{}/{}", covered.len(), names.len())),
    );
    let missing: Vec<String> = names.difference(&covered).cloned().collect();
    if !missing.is_empty() {
        let shown: Vec<String> = missing.iter().take(10).cloned().collect();
        report.warnings.push(format!(
            "{} skills have no test positive: {}",
            missing.len(),
            shown.join(", ")
        ));
    }
}

/// Converts session events into reviewable routing examples.
pub fn examples_from_events(events: &[Value]) -> Vec<RoutingExample> {
    examples_from_events_with_source(events, "sessiondb")
}

/// Converts session events into examples with an explicit source label.
pub fn examples_from_events_with_source(events: &[Value], source: &str) -> Vec<RoutingExample> {
    let mut out = Vec::new();
    for (index, event) in events.iter().enumerate() {
        let Some(object) = event.as_object() else {
            continue;
        };
        let query = event_query(object);
        let Some(query) = query else {
            continue;
        };
        let mut expected = object
            .get("manual_skill")
            .filter(|value| python_truthy_json(value))
            .map(python_str_json);
        let command = object
            .get("manual_command")
            .filter(|value| python_truthy_json(value))
            .map_or_default(python_str_json);
        let command = command.trim();
        if expected.as_deref().is_none_or(str::is_empty) && command.starts_with('/') {
            expected = command[1..].split_whitespace().next().map(str::to_owned);
        }
        if let Some(expected) = expected.filter(|value| !value.is_empty()) {
            out.push(RoutingExample {
                id: format!("{source}-{index}"),
                query,
                expected: Some(expected),
                split: "train".to_owned(),
                kind: "positive".to_owned(),
                decoy: None,
                source: source.to_owned(),
                notes: "manual correction; review before use".to_owned(),
            });
        } else if object.get("should_load_skill") == Some(&Value::Bool(false)) {
            out.push(RoutingExample {
                id: format!("{source}-{index}"),
                query,
                expected: None,
                split: "train".to_owned(),
                kind: "no_skill".to_owned(),
                decoy: None,
                source: source.to_owned(),
                notes: "explicit no-skill signal".to_owned(),
            });
        }
    }
    out
}

/// Extracts the first truthy query field from an event object.
fn event_query(object: &Map<String, Value>) -> Option<String> {
    for key in ["query", "user_message"] {
        if let Some(value) = object.get(key)
            && python_truthy_json(value)
        {
            return Some(python_str_json(value));
        }
    }
    None
}
