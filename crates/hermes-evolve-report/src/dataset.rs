//! Pure dataset readiness checks used by library inspection.
//!
//! The reference monitor asks the dataset loader whether `<root>/<slug>` can
//! supply at least two training examples and one holdout example. This module
//! implements that contract without depending on the evaluation pipeline:
//! JSONL rows are validated, cross-split leaks are rejected, golden files are
//! split with the same seeded grouping, and minimum counts are reported.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::num::FpCategory;
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

use hermes_evolve_core::PyRandom;
use regex::Regex;
use serde_json::Value;

use crate::error::{ReportError, Result};
use crate::fsutil::{is_symlink, path_text, read_capped_bytes};
use crate::library::{DatasetCounts, DatasetStatus, slug};
use crate::limits::{MAX_DATASET_BYTES, MIN_HOLDOUT_EXAMPLES, MIN_TRAIN_EXAMPLES};

/// Default near-duplicate similarity threshold used when linking golden cases.
const NEAR_DUPLICATE: f64 = 0.9;
/// Minimum case identifier length recognized in case references.
const MIN_CASE_ID_CHARS: usize = 4;
/// Maximum document frequency for tokens indexed during near-duplicate linking.
pub const MAX_NEAR_DUP_DF: usize = 25;
/// Maximum near-duplicate candidate work and comparisons for one dataset.
pub const MAX_NEAR_DUP_COMPARISONS: usize = 2_000_000;
/// Maximum identifier scan operations performed for one dataset.
pub const MAX_ID_SCAN_OPS: usize = 5_000_000;

/// One normalized dataset row used by readiness checks.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DatasetCase {
    task_input: String,
    expected_behavior: String,
    group: String,
    case_id: String,
    skill: String,
}

/// Construct a validation error.
fn value_error(message: impl Into<String>) -> ReportError {
    ReportError::value(message)
}

/// Charge one bounded work unit, failing closed once `limit` is exceeded.
fn charge_work(work: &mut usize, limit: usize, message: &str) -> Result<()> {
    let next = work.checked_add(1).ok_or_else(|| value_error(message))?;
    if next > limit {
        return Err(value_error(message));
    }
    *work = next;
    Ok(())
}

/// Report whether a slug is exactly one safe path component.
fn is_safe_dataset_slug(slug_text: &str) -> bool {
    if slug_text.is_empty() || slug_text == "." || slug_text == ".." {
        return false;
    }
    if slug_text.contains('/') || slug_text.contains('\\') {
        return false;
    }
    let mut components = Path::new(slug_text).components();
    matches!(
        (components.next(), components.next()),
        (Some(Component::Normal(part)), None) if part == OsStr::new(slug_text)
    )
}

/// Resolve one dataset directory and verify canonical containment.
fn contained_dataset_directory(datasets_root: &Path, slug_text: &str) -> Option<PathBuf> {
    if !is_safe_dataset_slug(slug_text) {
        return None;
    }
    let directory = datasets_root.join(slug_text);
    if is_symlink(&directory) || !directory.is_dir() {
        return None;
    }
    let canonical_root = datasets_root.canonicalize().ok()?;
    let canonical_directory = directory.canonicalize().ok()?;
    if canonical_directory == canonical_root
        || !canonical_directory.starts_with(&canonical_root)
        || canonical_directory.parent() != Some(canonical_root.as_path())
    {
        return None;
    }
    Some(canonical_directory)
}

/// Check whether `<datasets_root>/<slug(key)>` is ready for optimization.
///
/// The result mirrors the reference status document: `checked` is false when
/// no dataset root is available, `ready` is false with a reason when the
/// directory is missing or invalid, and valid datasets report their counts and
/// optional readiness reason.
pub fn dataset_status(datasets_root: &Path, key: &str) -> DatasetStatus {
    let slug_text = slug(key);
    let Some(canonical_directory) = contained_dataset_directory(datasets_root, &slug_text) else {
        return DatasetStatus::not_ready("no dataset directory");
    };
    let directory = datasets_root.join(&slug_text);
    match check_dataset_dir(&canonical_directory, key) {
        Ok(counts) => {
            let ready =
                counts.train >= MIN_TRAIN_EXAMPLES && counts.holdout >= MIN_HOLDOUT_EXAMPLES;
            let mut status = DatasetStatus {
                checked: true,
                ready: Some(ready),
                counts: Some(counts),
                path: Some(path_text(&directory)),
                reason: None,
            };
            if !ready {
                status.reason =
                    Some("too few train or holdout examples after splitting".to_owned());
            }
            status
        }
        Err(_) => DatasetStatus::invalid(),
    }
}

/// Load and validate one dataset directory under the readiness contract.
fn check_dataset_dir(directory: &Path, key: &str) -> Result<DatasetCounts> {
    check_split_files(directory)?;
    let train_path = directory.join("train.jsonl");
    if train_path.is_file() {
        return load_presplit(directory, key);
    }
    let golden_path = directory.join("golden.jsonl");
    if !golden_path.is_file() {
        return Err(value_error("no golden dataset found"));
    }
    let mut cases = read_examples(&golden_path, false)?;
    link_related(&mut cases, Some(NEAR_DUPLICATE))?;
    validate_flat_cases(&cases, key)?;
    split_counts(&cases, 0)
}

/// Reject unsafe split files before reading them.
fn check_split_files(directory: &Path) -> Result<()> {
    for split in ["train", "val", "holdout", "golden"] {
        let path = directory.join(format!("{split}.jsonl"));
        match std::fs::symlink_metadata(&path) {
            Ok(metadata) => {
                let file_type = metadata.file_type();
                if file_type.is_symlink()
                    || !file_type.is_file()
                    || metadata.len() > MAX_DATASET_BYTES
                {
                    return Err(value_error("unsafe dataset file"));
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(ReportError::Io(error)),
        }
    }
    Ok(())
}

/// Load pre-split train, validation and holdout files.
fn load_presplit(directory: &Path, key: &str) -> Result<DatasetCounts> {
    let mut splits: [Vec<DatasetCase>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (index, name) in ["train", "val", "holdout"].iter().enumerate() {
        let path = directory.join(format!("{name}.jsonl"));
        if path.is_file() {
            splits[index] = read_examples(&path, true)?;
        }
    }
    if audit_leakage_errors(&splits)? {
        return Err(value_error("dataset leak"));
    }
    validate_split_cases(&splits, key)?;
    Ok(DatasetCounts {
        train: splits[0].len(),
        val: splits[1].len(),
        holdout: splits[2].len(),
    })
}

/// Read validated cases from one JSONL file.
fn read_examples(path: &Path, allow_empty: bool) -> Result<Vec<DatasetCase>> {
    let limit_bytes = usize::try_from(MAX_DATASET_BYTES)
        .map_err(|_| value_error("dataset size limit out of range"))?;
    let bytes = read_capped_bytes(path, limit_bytes)?;
    let text =
        String::from_utf8(bytes).map_err(|_| value_error("dataset file is not valid utf-8"))?;
    let mut loaded: Vec<DatasetCase> = Vec::new();
    let mut identifiers: BTreeMap<String, usize> = BTreeMap::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let line_number = index
            .checked_add(1)
            .ok_or_else(|| value_error("line number overflow"))?;
        let row: Value = serde_json::from_str(line)
            .map_err(|error| value_error(format!("invalid JSON on line {line_number}: {error}")))?;
        let case = normalize_case(&row)
            .map_err(|error| value_error(format!("line {line_number}: {error}")))?;
        if !case.case_id.is_empty() {
            if let Some(first) = identifiers.get(&case.case_id) {
                return Err(value_error(format!(
                    "duplicate id {} on lines {first} and {line_number}",
                    case.case_id
                )));
            }
            identifiers.insert(case.case_id.clone(), line_number);
        }
        loaded.push(case);
    }
    if loaded.is_empty() && !allow_empty {
        return Err(value_error("no cases"));
    }
    Ok(loaded)
}

/// Normalize one JSON row into a dataset case.
fn normalize_case(row: &Value) -> Result<DatasetCase> {
    let Some(map) = row.as_object() else {
        return Err(value_error("expected a JSON object"));
    };
    let task = map.get("task_input").or_else(|| map.get("input"));
    if !non_empty(task) {
        return Err(value_error("missing task_input/input"));
    }
    let task_input = match task {
        Some(Value::String(text)) => text.trim().to_owned(),
        Some(value) => serde_json::to_string(value)?,
        None => String::new(),
    };
    let expected = map.get("expected_behavior").or_else(|| map.get("expected"));
    let judge = map.get("judge");
    for value in [expected, judge].into_iter().flatten() {
        if !matches!(
            value,
            Value::Null | Value::String(_) | Value::Object(_) | Value::Array(_)
        ) {
            return Err(value_error(
                "expected and judge must be strings, objects or lists",
            ));
        }
    }
    if !non_empty(expected) && !non_empty(judge) {
        return Err(value_error("missing expected_behavior/expected/judge"));
    }
    if let Some(Value::Object(expected_map)) = expected {
        let include = string_set(expected_map.get("must_include"));
        let avoid = string_set(expected_map.get("must_avoid"));
        if include.iter().any(|item| avoid.contains(item)) {
            return Err(value_error("must_include and must_avoid contradict"));
        }
    }
    let labelled = matches!(
        expected,
        Some(Value::String(text))
            if text.trim_start().starts_with("exact:")
                || text.trim_start().starts_with("json:")
    );
    if labelled && non_empty(judge) {
        return Err(value_error(
            "separate exact: or json: answers from judge criteria",
        ));
    }
    let expected_behavior = build_rubric(expected, judge);
    let difficulty = text_field(map, "difficulty", "medium")?.to_lowercase();
    if !matches!(difficulty.as_str(), "easy" | "medium" | "hard") {
        return Err(value_error("invalid difficulty"));
    }
    text_field(map, "category", "")?;
    text_field(map, "source", "golden")?;
    let group = text_field(map, "group", "")?;
    let id_value = text_field(map, "id", "")?;
    let case_id = if id_value.is_empty() {
        text_field(map, "case_id", "")?
    } else {
        id_value
    };
    let skill = text_field(map, "skill", "")?;
    Ok(DatasetCase {
        task_input,
        expected_behavior,
        group,
        case_id,
        skill,
    })
}

/// Report whether an optional JSON value is non-empty in the reference sense.
fn non_empty(value: Option<&Value>) -> bool {
    match value {
        Some(Value::String(text)) => !text.trim().is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
        _ => false,
    }
}

/// Collect trimmed lower-case strings from a JSON array.
fn string_set(value: Option<&Value>) -> BTreeSet<String> {
    let Some(Value::Array(items)) = value else {
        return BTreeSet::new();
    };
    let mut result = BTreeSet::new();
    for entry in items {
        if let Value::String(text) = entry {
            result.insert(text.trim().to_lowercase());
        }
    }
    result
}

/// Read a trimmed string field with a default for missing, null, or empty.
fn text_field(map: &serde_json::Map<String, Value>, name: &str, default: &str) -> Result<String> {
    match map.get(name) {
        None | Some(Value::Null) => Ok(default.to_owned()),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            Ok(if trimmed.is_empty() {
                default.to_owned()
            } else {
                trimmed.to_owned()
            })
        }
        Some(_) => Err(value_error(format!("{name} must be a string"))),
    }
}

/// Build the normalized rubric text from expected and judge fields.
fn build_rubric(expected: Option<&Value>, judge: Option<&Value>) -> String {
    if let Some(Value::String(text)) = expected
        && !non_empty(judge)
    {
        return text.trim().to_owned();
    }
    let mut parts: Vec<String> = Vec::new();
    if non_empty(expected)
        && let Some(value) = expected
    {
        parts.push(render_rubric(value, "Expected"));
    }
    if non_empty(judge)
        && let Some(value) = judge
    {
        parts.push(render_rubric(value, "Judge"));
    }
    parts.join("\n\n")
}

/// Render one structured rubric value compactly.
fn render_rubric(value: &Value, title: &str) -> String {
    match value {
        Value::String(text) => format!("{title}: {}", text.trim()),
        Value::Array(items) => {
            let mut lines = vec![format!("{title}:")];
            for entry in items {
                lines.push(format!("- {}", render_value(entry)));
            }
            lines.join("\n")
        }
        Value::Object(map) => {
            let mut lines = vec![format!("{title}:")];
            for (key, entry) in map {
                lines.push(format!("- {key}: {}", render_value(entry)));
            }
            lines.join("\n")
        }
        other => format!("{title}: {}", render_value(other)),
    }
}

/// Render one value inside a rubric.
fn render_value(value: &Value) -> String {
    match value {
        Value::String(text) => text.trim().to_owned(),
        other => other.to_string(),
    }
}

/// Report whether any hard leak exists across the three splits.
fn audit_leakage_errors(splits: &[Vec<DatasetCase>; 3]) -> Result<bool> {
    let mut named: Vec<(usize, &DatasetCase)> = Vec::new();
    for (split_index, cases) in splits.iter().enumerate() {
        for row in cases {
            named.push((split_index, row));
        }
    }
    let mut seen: BTreeMap<(u8, String), usize> = BTreeMap::new();
    for (index, (split_index, row)) in named.iter().enumerate() {
        let mut lookup_keys: Vec<(u8, String)> = vec![(0, normalize_words(&row.task_input))];
        if !row.case_id.is_empty() {
            lookup_keys.push((1, row.case_id.clone()));
        }
        if !row.group.is_empty() {
            lookup_keys.push((2, row.group.clone()));
        }
        for key in lookup_keys {
            match seen.get(&key).copied() {
                Some(first) => {
                    if let Some((first_split, _)) = named.get(first)
                        && first_split != split_index
                    {
                        return Ok(true);
                    }
                }
                None => {
                    seen.insert(key, index);
                }
            }
        }
    }
    let mut identifiers: BTreeMap<String, usize> = BTreeMap::new();
    for (index, (_, row)) in named.iter().enumerate() {
        if row.case_id.chars().count() >= MIN_CASE_ID_CHARS {
            identifiers.insert(row.case_id.clone(), index);
        }
    }
    if identifiers.is_empty() {
        return Ok(false);
    }
    let mut work: usize = 0;
    for (index, (split_index, row)) in named.iter().enumerate() {
        for target in referenced_cases(&row.task_input, &identifiers, &mut work)? {
            if target == index {
                continue;
            }
            if let Some((target_split, _)) = named.get(target)
                && target_split != split_index
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Find case identifiers mentioned in one task input within the scan budget.
fn referenced_cases(
    text: &str,
    identifiers: &BTreeMap<String, usize>,
    work: &mut usize,
) -> Result<Vec<usize>> {
    let mut referenced = Vec::new();
    for (case_id, index) in identifiers {
        charge_work(work, MAX_ID_SCAN_OPS, "identifier scan limit exceeded")?;
        let mut search_from = 0_usize;
        while let Some(offset) = text
            .get(search_from..)
            .and_then(|slice| slice.find(case_id.as_str()))
        {
            charge_work(work, MAX_ID_SCAN_OPS, "identifier scan limit exceeded")?;
            let start = search_from.saturating_add(offset);
            let end = start.saturating_add(case_id.len());
            let before_ok = text
                .get(..start)
                .and_then(|prefix| prefix.chars().next_back())
                .is_none_or(|character| !is_word_or_hyphen(character));
            let after_ok = text
                .get(end..)
                .and_then(|suffix| suffix.chars().next())
                .is_none_or(|character| !is_word_or_hyphen(character));
            if before_ok && after_ok {
                referenced.push(*index);
            }
            search_from = end;
        }
    }
    Ok(referenced)
}

/// Report whether a character belongs to a word or hyphen boundary.
fn is_word_or_hyphen(character: char) -> bool {
    character.is_alphanumeric() || character == '_' || character == '-'
}

/// Validate one pre-split dataset array.
fn validate_split_cases(splits: &[Vec<DatasetCase>; 3], key: &str) -> Result<()> {
    let mut tasks: BTreeSet<String> = BTreeSet::new();
    let mut groups: BTreeMap<String, usize> = BTreeMap::new();
    for (split_index, split_cases) in splits.iter().enumerate() {
        for row in split_cases {
            validate_case(row, key, &mut tasks)?;
            if !row.group.is_empty() {
                match groups.get(&row.group).copied() {
                    Some(found_split) if found_split != split_index => {
                        return Err(value_error("a conversation occurs in multiple splits"));
                    }
                    Some(_) => {}
                    None => {
                        groups.insert(row.group.clone(), split_index);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Validate cases that share one implicit split after golden splitting.
fn validate_flat_cases(cases: &[DatasetCase], key: &str) -> Result<()> {
    let mut seen_tasks: BTreeSet<String> = BTreeSet::new();
    for row in cases {
        validate_case(row, key, &mut seen_tasks)?;
    }
    Ok(())
}

/// Validate one case and record its task identity.
fn validate_case(row: &DatasetCase, key: &str, tasks: &mut BTreeSet<String>) -> Result<()> {
    if row.task_input.trim().is_empty() || row.expected_behavior.trim().is_empty() {
        return Err(value_error("every example needs a task and rubric"));
    }
    if !row.skill.is_empty() && row.skill != key {
        return Err(value_error("wrong skill"));
    }
    if !tasks.insert(task_vote_key(&row.task_input)) {
        return Err(value_error("repeated task"));
    }
    Ok(())
}

/// Link related cases by explicit group, normalized input, similarity and
/// case references, then assign shared group names.
fn link_related(cases: &mut [DatasetCase], threshold: Option<f64>) -> Result<()> {
    let count = cases.len();
    let mut parent: Vec<usize> = (0..count).collect();
    let mut first: BTreeMap<(u8, String), usize> = BTreeMap::new();
    for (index, row) in cases.iter().enumerate() {
        let mut lookup_keys: Vec<(u8, String)> = Vec::new();
        if !row.group.is_empty() {
            lookup_keys.push((1, row.group.clone()));
        }
        lookup_keys.push((0, normalize_words(&row.task_input)));
        for key in lookup_keys {
            match first.get(&key).copied() {
                Some(existing) => union(&mut parent, existing, index),
                None => {
                    first.insert(key, index);
                }
            }
        }
    }
    if let Some(value) = threshold {
        link_near_duplicates(cases, value, &mut parent)?;
    }
    link_case_references(cases, &mut parent)?;
    assign_linked_groups(cases, &mut parent);
    Ok(())
}

/// Find the representative index of one union-find element.
fn find_root(parent: &mut [usize], mut index: usize) -> usize {
    while parent[index] != index {
        let grandparent = parent[parent[index]];
        parent[index] = grandparent;
        index = grandparent;
    }
    index
}

/// Join two union-find elements under the smaller representative.
fn union(parent: &mut [usize], left: usize, right: usize) {
    let left_root = find_root(parent, left);
    let right_root = find_root(parent, right);
    if left_root != right_root {
        let base_root = left_root.min(right_root);
        let branch_root = left_root.max(right_root);
        parent[branch_root] = base_root;
    }
}

/// Link near-duplicate task inputs using prefix-filtered token Jaccard.
fn link_near_duplicates(cases: &[DatasetCase], threshold: f64, parent: &mut [usize]) -> Result<()> {
    if !(0.0..=1.0).contains(&threshold) {
        return Err(value_error("similarity threshold must be in [0, 1]"));
    }
    if matches!(threshold.classify(), FpCategory::Zero) {
        for index in 1..cases.len() {
            union(parent, 0, index);
        }
        return Ok(());
    }
    let token_rows: Vec<BTreeSet<String>> =
        cases.iter().map(|row| token_set(&row.task_input)).collect();
    let mut frequency: BTreeMap<String, usize> = BTreeMap::new();
    for row in &token_rows {
        for token in row {
            let count = frequency.entry(token.clone()).or_insert(0);
            *count = count
                .checked_add(1)
                .ok_or_else(|| value_error("token count overflow"))?;
        }
    }
    let mut index: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut first_empty: Option<usize> = None;
    let mut work: usize = 0;
    for (position, row) in token_rows.iter().enumerate() {
        if row.is_empty() {
            if let Some(previous) = first_empty {
                union(parent, previous, position);
            } else {
                first_empty = Some(position);
            }
            continue;
        }
        let required = required_tokens(threshold, row.len())?;
        let size = row
            .len()
            .checked_add(1)
            .and_then(|value| value.checked_sub(required))
            .unwrap_or(0);
        let mut ordered: Vec<&String> = row.iter().collect();
        ordered.sort_by(|left, right| {
            let left_count = frequency.get(*left).copied().unwrap_or(0);
            let right_count = frequency.get(*right).copied().unwrap_or(0);
            left_count
                .cmp(&right_count)
                .then_with(|| left.as_str().cmp(right.as_str()))
        });
        let prefix: Vec<&String> = ordered.into_iter().take(size).collect();
        let mut candidate_set: BTreeSet<usize> = BTreeSet::new();
        for token in &prefix {
            if frequency.get(*token).copied().unwrap_or(0) > MAX_NEAR_DUP_DF {
                continue;
            }
            if let Some(existing) = index.get(*token) {
                for prior in existing {
                    charge_work(
                        &mut work,
                        MAX_NEAR_DUP_COMPARISONS,
                        "near-duplicate comparison limit exceeded",
                    )?;
                    candidate_set.insert(*prior);
                }
            }
        }
        for other in candidate_set {
            charge_work(
                &mut work,
                MAX_NEAR_DUP_COMPARISONS,
                "near-duplicate comparison limit exceeded",
            )?;
            let score = similarity(&token_rows[other], row)?;
            if score >= threshold {
                union(parent, other, position);
            }
        }
        for token in prefix {
            if frequency.get(token).copied().unwrap_or(0) <= MAX_NEAR_DUP_DF {
                index.entry(token.clone()).or_default().push(position);
            }
        }
    }
    Ok(())
}

/// Compute the prefix length required to find all matching candidates.
fn required_tokens(threshold: f64, len: usize) -> Result<usize> {
    let len_value = u32::try_from(len).map_err(|_| value_error("token count out of range"))?;
    let adjusted = (threshold * f64::from(len_value)).next_down().ceil();
    if adjusted <= 0.0 {
        return Ok(0);
    }
    format!("{adjusted:.0}")
        .parse::<usize>()
        .map_err(|_| value_error("token count out of range"))
}

/// Compute Jaccard similarity of two token sets.
fn similarity(left: &BTreeSet<String>, right: &BTreeSet<String>) -> Result<f64> {
    if left.is_empty() && right.is_empty() {
        return Ok(1.0);
    }
    let intersection = left.intersection(right).count();
    let union = left
        .len()
        .checked_add(right.len())
        .and_then(|sum| sum.checked_sub(intersection))
        .ok_or_else(|| value_error("token count overflow"))?;
    if union == 0 {
        return Ok(0.0);
    }
    let numerator =
        u32::try_from(intersection).map_err(|_| value_error("token count out of range"))?;
    let denominator = u32::try_from(union).map_err(|_| value_error("token count out of range"))?;
    Ok(f64::from(numerator) / f64::from(denominator))
}

/// Link cases whose task input mentions another case identifier.
fn link_case_references(cases: &[DatasetCase], parent: &mut [usize]) -> Result<()> {
    let mut identifiers: BTreeMap<String, usize> = BTreeMap::new();
    for (index, row) in cases.iter().enumerate() {
        if row.case_id.chars().count() >= MIN_CASE_ID_CHARS {
            identifiers.insert(row.case_id.clone(), index);
        }
    }
    if identifiers.is_empty() {
        return Ok(());
    }
    let mut work: usize = 0;
    for (index, row) in cases.iter().enumerate() {
        for target in referenced_cases(&row.task_input, &identifiers, &mut work)? {
            if target != index {
                union(parent, target, index);
            }
        }
    }
    Ok(())
}

/// Assign one shared group name to every linked component.
fn assign_linked_groups(cases: &mut [DatasetCase], parent: &mut [usize]) {
    let count = cases.len();
    let mut component_roots: Vec<usize> = Vec::with_capacity(count);
    for index in 0..count {
        component_roots.push(find_root(parent, index));
    }
    let mut members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (index, member_root) in component_roots.iter().enumerate() {
        members.entry(*member_root).or_default().push(index);
    }
    let reserved: BTreeSet<String> = cases
        .iter()
        .filter(|entry| !entry.group.is_empty())
        .map(|entry| entry.group.clone())
        .collect();
    let mut group_names: BTreeMap<usize, String> = BTreeMap::new();
    for (member_root, indices) in &members {
        if indices.len() <= 1 {
            continue;
        }
        let explicit: BTreeSet<String> = indices
            .iter()
            .filter_map(|index| cases.get(*index))
            .filter(|entry| !entry.group.is_empty())
            .map(|entry| entry.group.clone())
            .collect();
        let label = if explicit.len() == 1 {
            explicit
                .into_iter()
                .next()
                .unwrap_or_else(|| format!("linked:{member_root}"))
        } else {
            let mut candidate = format!("linked:{member_root}");
            while reserved.contains(&candidate) {
                candidate.push(':');
            }
            candidate
        };
        group_names.insert(*member_root, label);
    }
    for (index, row) in cases.iter_mut().enumerate() {
        if let Some(label) = group_names.get(&component_roots[index]) {
            row.group.clone_from(label);
        }
    }
}

/// Split a golden dataset into train, validation and holdout counts.
fn split_counts(cases: &[DatasetCase], seed: u64) -> Result<DatasetCounts> {
    let mut groups: BTreeMap<String, usize> = BTreeMap::new();
    for (index, row) in cases.iter().enumerate() {
        let key = if row.group.is_empty() {
            format!("__example_{index}")
        } else {
            format!("group:{}", row.group)
        };
        let count = groups.entry(key).or_insert(0);
        *count = count
            .checked_add(1)
            .ok_or_else(|| value_error("group size overflow"))?;
    }
    let mut ordered: Vec<usize> = groups.into_values().collect();
    let mut random = PyRandom::from_seed_u64(seed);
    random.shuffle(&mut ordered);
    ordered.sort_by_key(|size| std::cmp::Reverse(*size));
    let mut split_sizes = [0_usize; 3];
    for (split, size) in split_sizes.iter_mut().zip(ordered.iter().take(3)) {
        *split = *size;
    }
    let total =
        i128::try_from(cases.len()).map_err(|_| value_error("dataset size out of range"))?;
    for size in ordered.iter().skip(3) {
        let len_train =
            i128::try_from(split_sizes[0]).map_err(|_| value_error("dataset size out of range"))?;
        let len_val =
            i128::try_from(split_sizes[1]).map_err(|_| value_error("dataset size out of range"))?;
        let len_holdout =
            i128::try_from(split_sizes[2]).map_err(|_| value_error("dataset size out of range"))?;
        let scaled_train = len_train
            .checked_mul(4)
            .ok_or_else(|| value_error("split score overflow"))?;
        let scaled_val = len_val
            .checked_mul(4)
            .ok_or_else(|| value_error("split score overflow"))?;
        let scaled_holdout = len_holdout
            .checked_mul(4)
            .ok_or_else(|| value_error("split score overflow"))?;
        let doubled_total = total
            .checked_mul(2)
            .ok_or_else(|| value_error("split score overflow"))?;
        let deficit_scores = [
            doubled_total
                .checked_sub(scaled_train)
                .ok_or_else(|| value_error("split score overflow"))?,
            total
                .checked_sub(scaled_val)
                .ok_or_else(|| value_error("split score overflow"))?,
            total
                .checked_sub(scaled_holdout)
                .ok_or_else(|| value_error("split score overflow"))?,
        ];
        let mut best = 0_usize;
        let mut best_score = deficit_scores[0];
        for (index, score) in deficit_scores.iter().enumerate().skip(1) {
            if *score > best_score {
                best_score = *score;
                best = index;
            }
        }
        split_sizes[best] = split_sizes[best]
            .checked_add(*size)
            .ok_or_else(|| value_error("split size overflow"))?;
    }
    Ok(DatasetCounts {
        train: split_sizes[0],
        val: split_sizes[1],
        holdout: split_sizes[2],
    })
}

/// Return the compiled word tokenizer.
fn word_pattern() -> Option<&'static Regex> {
    static PATTERN: OnceLock<Option<Regex>> = OnceLock::new();
    PATTERN.get_or_init(|| Regex::new(r"\w+").ok()).as_ref()
}

/// Extract lower-cased word tokens from text.
fn word_tokens(text: &str) -> Vec<String> {
    let Some(pattern) = word_pattern() else {
        return Vec::new();
    };
    let lowered = text.to_lowercase();
    pattern
        .find_iter(&lowered)
        .map(|found| found.as_str().to_owned())
        .collect()
}

/// Normalize task text to space-separated lower-case word tokens.
fn normalize_words(text: &str) -> String {
    word_tokens(text).join(" ")
}

/// Build the set of lower-case word tokens in text.
fn token_set(text: &str) -> BTreeSet<String> {
    word_tokens(text).into_iter().collect()
}

/// Build the task identity used to reject duplicate examples.
fn task_vote_key(text: &str) -> String {
    let tokens = word_tokens(text);
    if tokens.is_empty() {
        text.trim().to_owned()
    } else {
        tokens.join(" ")
    }
}
