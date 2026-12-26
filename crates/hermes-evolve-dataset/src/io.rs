//! Bounded JSONL reading and writing plus split-aware dataset persistence.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use hermes_evolve_core::EvolutionError;
use hermes_evolve_core::fs::{open_regular_readonly_no_follow, write_atomic};
use serde_json::Value;

use crate::audit::{audit_leakage_default_checked, leakage_errors};
use crate::error::{DatasetError, Result};
use crate::split::{
    DEFAULT_TRAIN_RATIO, DEFAULT_VAL_RATIO, link_related, link_related_default_checked,
    split_examples,
};
use crate::types::{DatasetSplit, EvalExample, Split, normalize_case};

/// Maximum bytes accepted for one JSONL line, including its line terminator.
pub const MAX_LINE_BYTES: usize = 1_048_576;
/// Maximum examples accepted from one JSONL file by default.
pub const MAX_EXAMPLES: usize = 1_000_000;
/// Maximum bytes accepted from one JSONL file by default.
pub const MAX_FILE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum blank physical lines accepted from one JSONL file by default.
pub const MAX_BLANK_LINES: usize = 100_000;

/// Validation and size limits for JSONL loading.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonlLoadOptions {
    /// Optional skill name that every non-empty row skill must match.
    pub skill: Option<String>,
    /// Whether an empty file or blank-only file is accepted.
    pub allow_empty: bool,
    /// Maximum bytes per physical line, including its line terminator.
    pub max_line_bytes: usize,
    /// Maximum bytes accepted from the whole file.
    pub max_file_bytes: usize,
    /// Maximum number of examples accepted from the file.
    pub max_examples: usize,
}

impl Default for JsonlLoadOptions {
    fn default() -> Self {
        Self {
            skill: None,
            allow_empty: false,
            max_line_bytes: MAX_LINE_BYTES,
            max_file_bytes: MAX_FILE_BYTES,
            max_examples: MAX_EXAMPLES,
        }
    }
}

/// Validation and size limits for JSONL writing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonlWriteOptions {
    /// Whether an empty example slice is accepted.
    pub allow_empty: bool,
    /// Maximum bytes per encoded line, including its line terminator.
    pub max_line_bytes: usize,
}

impl Default for JsonlWriteOptions {
    fn default() -> Self {
        Self {
            allow_empty: false,
            max_line_bytes: MAX_LINE_BYTES,
        }
    }
}

/// Read a JSONL file into normalized examples using default bounds.
pub fn load_jsonl(path: &Path) -> Result<Vec<EvalExample>> {
    load_jsonl_with_options(path, &JsonlLoadOptions::default())
}

/// Read a JSONL file and enforce an optional skill filter.
pub fn load_jsonl_with_skill(
    path: &Path,
    skill: Option<&str>,
    allow_empty: bool,
) -> Result<Vec<EvalExample>> {
    let options = JsonlLoadOptions {
        skill: skill.map(str::to_owned),
        allow_empty,
        ..JsonlLoadOptions::default()
    };
    load_jsonl_with_options(path, &options)
}

/// Read a JSONL file into normalized examples with explicit bounds.
pub fn load_jsonl_with_options(
    path: &Path,
    options: &JsonlLoadOptions,
) -> Result<Vec<EvalExample>> {
    if options.max_line_bytes == 0 {
        return Err(DatasetError::LimitExceeded(
            "max_line_bytes must be greater than zero".to_owned(),
        ));
    }
    if options.max_file_bytes == 0 {
        return Err(DatasetError::LimitExceeded(
            "max_file_bytes must be greater than zero".to_owned(),
        ));
    }
    let mut examples = Vec::new();
    let mut first_lines: BTreeMap<String, usize> = BTreeMap::new();
    let mut blank_lines = 0usize;
    let display = path.display();
    for_each_line(
        path,
        options.max_line_bytes,
        options.max_file_bytes,
        |line_number: usize, line: &str| -> Result<()> {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                blank_lines += 1;
                if blank_lines > MAX_BLANK_LINES {
                    return Err(DatasetError::LimitExceeded(format!(
                        "{display}: blank line count exceeds limit of {MAX_BLANK_LINES}"
                    )));
                }
                return Ok(());
            }
            if examples.len() >= options.max_examples {
                let limit = options.max_examples;
                return Err(DatasetError::LimitExceeded(format!(
                    "{display}:{line_number}: exceeds maximum of {limit} examples"
                )));
            }
            let row: Value = serde_json::from_str(trimmed).map_err(|error| {
                DatasetError::MalformedLine(format!(
                    "{display}:{line_number}: invalid JSON ({error})"
                ))
            })?;
            let location = format!("{display}:{line_number}");
            let example = normalize_case(&row, &location)?;
            if !example.case_id.is_empty() {
                if let Some(first) = first_lines.get(&example.case_id) {
                    let duplicate = &example.case_id;
                    return Err(DatasetError::DuplicateId(format!(
                        "{location}: duplicate id '{duplicate}' (first on line {first})"
                    )));
                }
                first_lines.insert(example.case_id.clone(), line_number);
            }
            if let Some(skill) = &options.skill
                && !skill.is_empty()
                && !example.skill.is_empty()
                && example.skill.as_str() != skill.as_str()
            {
                let found = &example.skill;
                return Err(DatasetError::Validation(format!(
                    "{location}: case is for skill '{found}', not '{skill}'"
                )));
            }
            examples.push(example);
            Ok(())
        },
    )?;
    if examples.is_empty() && !options.allow_empty {
        return Err(DatasetError::EmptyInput(format!("{display}: no cases")));
    }
    Ok(examples)
}

/// Write examples as one compact JSON object per line with default bounds.
pub fn write_jsonl(path: &Path, examples: &[EvalExample]) -> Result<()> {
    write_jsonl_with_options(path, examples, &JsonlWriteOptions::default())
}

/// Write examples as one compact JSON object per line with explicit bounds.
pub fn write_jsonl_with_options(
    path: &Path,
    examples: &[EvalExample],
    options: &JsonlWriteOptions,
) -> Result<()> {
    if options.max_line_bytes == 0 {
        return Err(DatasetError::LimitExceeded(
            "max_line_bytes must be greater than zero".to_owned(),
        ));
    }
    let display = path.display();
    if examples.is_empty() && !options.allow_empty {
        return Err(DatasetError::EmptyInput(format!("{display}: no cases")));
    }
    let mut first_rows: BTreeMap<&str, usize> = BTreeMap::new();
    let mut payload: Vec<u8> = Vec::new();
    for (index, example) in examples.iter().enumerate() {
        let row_number = index + 1;
        if !example.case_id.is_empty()
            && let Some(first) = first_rows.insert(example.case_id.as_str(), row_number)
        {
            let duplicate = &example.case_id;
            return Err(DatasetError::DuplicateId(format!(
                "{display}: row {row_number}: duplicate id '{duplicate}' (first on row {first})"
            )));
        }
        let line = serde_json::to_string(example)?;
        let limit = options.max_line_bytes;
        if line.len().saturating_add(1) > limit {
            return Err(DatasetError::OversizedLine(format!(
                "{display}: row {row_number}: line exceeds {limit} bytes"
            )));
        }
        payload.extend_from_slice(line.as_bytes());
        payload.push(b'\n');
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    write_atomic_dataset(path, &payload)
}

/// Map the shared atomic-write error contract into dataset errors.
fn write_atomic_dataset(path: &Path, bytes: &[u8]) -> Result<()> {
    write_atomic(path, bytes).map_err(|error| match error {
        EvolutionError::Io(error) => DatasetError::Io(error),
        other => DatasetError::Validation(other.to_string()),
    })
}

/// Read one named split from a directory of JSONL files.
pub fn load_split(path: &Path, split: Split) -> Result<Vec<EvalExample>> {
    let file = if path.is_dir() {
        path.join(split.file_name())
    } else {
        path.to_path_buf()
    };
    load_jsonl_with_skill(&file, None, true)
}

/// Parse a split name and read its JSONL file from a directory.
pub fn load_split_named(path: &Path, split: &str) -> Result<Vec<EvalExample>> {
    let parsed = Split::parse(split)?;
    load_split(path, parsed)
}

/// Write one named split into a directory of JSONL files.
pub fn write_split(path: &Path, split: Split, examples: &[EvalExample]) -> Result<()> {
    std::fs::create_dir_all(path)?;
    let file = path.join(split.file_name());
    write_jsonl_with_options(
        &file,
        examples,
        &JsonlWriteOptions {
            allow_empty: true,
            ..JsonlWriteOptions::default()
        },
    )
}

/// Parse a split name and write its JSONL file into a directory.
pub fn write_split_named(path: &Path, split: &str, examples: &[EvalExample]) -> Result<()> {
    let parsed = Split::parse(split)?;
    write_split(path, parsed, examples)
}

/// Read a pre-split directory, skipping absent split files.
pub fn load_dataset_dir(path: &Path) -> Result<DatasetSplit> {
    let mut dataset = DatasetSplit::default();
    let mut found = false;
    for split in Split::ALL {
        let file = path.join(split.file_name());
        if std::fs::symlink_metadata(&file).is_ok() {
            found = true;
            let examples = load_jsonl_with_skill(&file, None, true)?;
            *dataset.split_mut(split) = examples;
        }
    }
    if !found {
        let display = path.display();
        return Err(DatasetError::EmptyInput(format!(
            "{display}: no split files found"
        )));
    }
    Ok(dataset)
}

/// Load the saved development splits required by a holdout history audit.
///
/// Both `train.jsonl` and `val.jsonl` must exist. Either may be empty. No split
/// is reconstructed from a golden file, and any previous holdout is ignored.
pub fn load_previous_development(path: &Path, skill: Option<&str>) -> Result<DatasetSplit> {
    let train = load_jsonl_with_skill(&path.join(Split::Train.file_name()), skill, true)?;
    let val = load_jsonl_with_skill(&path.join(Split::Val.file_name()), skill, true)?;
    Ok(DatasetSplit {
        train,
        val,
        holdout: Vec::new(),
    })
}

/// Save all three splits into `train.jsonl`, `val.jsonl`, and `holdout.jsonl`.
pub fn save_dataset(path: &Path, dataset: &DatasetSplit) -> Result<()> {
    std::fs::create_dir_all(path)?;
    let options = JsonlWriteOptions {
        allow_empty: true,
        ..JsonlWriteOptions::default()
    };
    for split in Split::ALL {
        let file = path.join(split.file_name());
        write_jsonl_with_options(&file, dataset.split(split), &options)?;
    }
    Ok(())
}

/// Return whether a directory holds a complete saved split set.
///
/// Any present `train.jsonl`, `val.jsonl`, or `holdout.jsonl` file means all
/// three are required. An incomplete set is an error: history audits must never
/// substitute a freshly generated holdout for a missing saved file. Presence is
/// read from directory entries, so a dangling split symlink still counts as a
/// saved assignment. An empty directory returns `false`, allowing the caller to
/// fall back to `golden.jsonl`.
pub fn require_complete_splits(path: &Path) -> Result<bool> {
    let present = present_split_files(path)?;
    if present.is_empty() {
        return Ok(false);
    }
    let mut missing: Vec<&str> = ["train.jsonl", "val.jsonl", "holdout.jsonl"]
        .into_iter()
        .filter(|name| !present.contains(*name))
        .collect();
    if missing.is_empty() {
        return Ok(true);
    }
    missing.sort_unstable();
    Err(DatasetError::Validation(format!(
        "Incomplete current split directory: missing {}",
        missing.join(", ")
    )))
}

/// Load a golden dataset from a pre-split directory or a single JSONL file.
///
/// Pre-split directories are audited; with `strict` any hard leak raises an
/// error. Single files are linked and seeded-split after loading.
pub fn load_golden_dataset(
    path: &Path,
    skill: Option<&str>,
    seed: i64,
    strict: bool,
) -> Result<DatasetSplit> {
    load_golden_dataset_with_mode(path, skill, seed, strict, false)
}

/// Load a golden dataset while refusing an ambiguous current split directory.
///
/// When `path` is a directory with any saved split, all of `train.jsonl`,
/// `val.jsonl`, and `holdout.jsonl` must be present. Empty train and validation
/// files are allowed. A directory with no saved split files and a single golden
/// file both fall back to the ordinary linked and seeded split.
pub fn load_golden_dataset_with_history(
    path: &Path,
    skill: Option<&str>,
    seed: i64,
    strict: bool,
) -> Result<DatasetSplit> {
    load_golden_dataset_with_mode(path, skill, seed, strict, true)
}

fn load_golden_dataset_with_mode(
    path: &Path,
    skill: Option<&str>,
    seed: i64,
    strict: bool,
    require_complete: bool,
) -> Result<DatasetSplit> {
    let use_splits = if path.is_dir() {
        if require_complete {
            require_complete_splits(path)?
        } else {
            std::fs::symlink_metadata(path.join("train.jsonl")).is_ok()
        }
    } else {
        false
    };
    if use_splits {
        let mut dataset = DatasetSplit::default();
        for split in Split::ALL {
            let file = path.join(split.file_name());
            if require_complete || std::fs::symlink_metadata(&file).is_ok() {
                let examples = load_jsonl_with_skill(&file, skill, true)?;
                *dataset.split_mut(split) = examples;
            }
        }
        let findings = audit_leakage_default_checked(&dataset)?;
        let errors = leakage_errors(&findings);
        if strict && !errors.is_empty() {
            let preview: Vec<String> = errors
                .iter()
                .take(3)
                .map(|finding| format!("{} {}", finding.kind, finding.key))
                .collect();
            let display = path.display();
            return Err(DatasetError::Validation(format!(
                "{display}: train/val/holdout leak: [{}]",
                preview.join(", ")
            )));
        }
        if errors.is_empty() {
            let examples = dataset.all_examples();
            let linked = link_related(&examples, None)?;
            let train_len = dataset.train.len();
            let val_len = dataset.val.len();
            let mut linked_iter = linked.into_iter();
            dataset.train = linked_iter.by_ref().take(train_len).collect();
            dataset.val = linked_iter.by_ref().take(val_len).collect();
            dataset.holdout = linked_iter.collect();
        }
        return Ok(dataset);
    }

    let golden_file = resolve_golden_file(path);
    if std::fs::symlink_metadata(&golden_file).is_err() {
        let display = golden_file.display();
        return Err(DatasetError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("No golden dataset found at {display}"),
        )));
    }
    let examples = load_jsonl_with_skill(&golden_file, skill, false)?;
    let linked = link_related_default_checked(&examples)?;
    Ok(split_examples(
        &linked,
        DEFAULT_TRAIN_RATIO,
        DEFAULT_VAL_RATIO,
        seed,
    ))
}

fn present_split_files(path: &Path) -> Result<BTreeSet<String>> {
    let mut present = BTreeSet::new();
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        let name = entry.file_name();
        if let Some(name) = name.to_str()
            && matches!(name, "train.jsonl" | "val.jsonl" | "holdout.jsonl")
        {
            present.insert(name.to_owned());
        }
    }
    Ok(present)
}

/// Load a golden dataset with default skill, seed, and strict validation.
pub fn load_golden_default(path: &Path) -> Result<DatasetSplit> {
    load_golden_dataset(path, None, 0, true)
}

/// Load a dataset from a pre-split directory or a single golden file.
pub fn load_dataset(path: &Path) -> Result<DatasetSplit> {
    load_golden_default(path)
}

fn resolve_golden_file(path: &Path) -> PathBuf {
    if path.extension().and_then(OsStr::to_str) == Some("jsonl") {
        path.to_path_buf()
    } else {
        path.join("golden.jsonl")
    }
}

fn for_each_line<F>(
    path: &Path,
    max_line_bytes: usize,
    max_file_bytes: usize,
    mut visit: F,
) -> Result<()>
where
    F: FnMut(usize, &str) -> Result<()>,
{
    let file = open_regular_readonly_no_follow(path)?;
    let mut reader = BufReader::new(file);
    let mut buffer: Vec<u8> = Vec::new();
    let mut line_number = 0usize;
    let mut total_bytes = 0usize;
    loop {
        buffer.clear();
        line_number += 1;
        let mut saw_data = false;
        loop {
            let step = {
                let chunk = reader.fill_buf()?;
                if chunk.is_empty() {
                    break;
                }
                let newline = chunk.iter().position(|&byte| byte == b'\n');
                let take = newline.map_or(chunk.len(), |position| position + 1);
                if total_bytes.saturating_add(take) > max_file_bytes {
                    return Err(DatasetError::LimitExceeded(format!(
                        "{}: file exceeds {max_file_bytes} bytes",
                        path.display()
                    )));
                }
                if buffer.len().saturating_add(take) > max_line_bytes {
                    None
                } else {
                    buffer.extend_from_slice(&chunk[..take]);
                    total_bytes = total_bytes.saturating_add(take);
                    Some((newline.is_some(), take))
                }
            };
            match step {
                None => {
                    let display = path.display();
                    return Err(DatasetError::OversizedLine(format!(
                        "{display}:{line_number}: line exceeds {max_line_bytes} bytes"
                    )));
                }
                Some((true, take)) => {
                    reader.consume(take);
                    saw_data = true;
                    break;
                }
                Some((false, take)) => {
                    reader.consume(take);
                    saw_data = true;
                }
            }
        }
        if !saw_data {
            break;
        }
        let bytes = std::mem::take(&mut buffer);
        let text = String::from_utf8(bytes).map_err(|error| {
            let display = path.display();
            DatasetError::MalformedLine(format!("{display}:{line_number}: invalid UTF-8 ({error})"))
        })?;
        visit(line_number, &text)?;
    }
    Ok(())
}
