//! Evolution run inspection and listing.

use std::fmt::Write as _;
use std::num::FpCategory;
use std::path::{Path, PathBuf};

use hermes_evolve_text::frontmatter::split_lines;
use serde_json::{Map, Value};

use crate::error::{ReportError, Result};
use crate::fsutil::{is_symlink, path_text, read_capped};
use crate::library::types::{RunArtifacts, RunInfo};
use crate::library::{body_sha256, slug};
use crate::limits::{MAX_METRICS_BYTES, MAX_SKILL_BYTES};

/// Maximum nesting depth accepted while validating metrics JSON.
const MAX_METRICS_DEPTH: usize = 128;
/// Maximum directory entries inspected while listing runs.
pub const MAX_RUN_ENTRIES: usize = 10_000;
/// Maximum run records inspected while listing runs.
pub const MAX_RUN_RECORDS: usize = 1_000;

/// Return the body digest of a regular run artifact, or `None` when absent,
/// symlinked, oversized, or unreadable.
pub fn artifact_body_sha(path: &Path) -> Option<String> {
    if is_symlink(path) || !path.is_file() {
        return None;
    }
    let raw = read_capped(path, MAX_SKILL_BYTES).ok()?;
    Some(body_sha256(&raw))
}

/// Summarize one evolution run directory without modifying it.
pub fn inspect_run(run_dir: &Path, check_live: bool) -> RunInfo {
    let mut info = new_run_info(run_dir);
    info.artifacts = RunArtifacts {
        baseline_skill_md: artifact_present(&run_dir.join("baseline_skill.md")),
        evolved_skill_md: artifact_present(&run_dir.join("evolved_skill.md")),
        evolved_candidate_md: None,
        skill_diff: artifact_present(&run_dir.join("skill.diff")),
    };
    let metrics_path = run_dir.join("metrics.json");
    if is_symlink(&metrics_path) || !metrics_path.is_file() {
        info.status = Value::String("incomplete".to_owned());
        info.findings
            .push("no metrics.json (run crashed, was interrupted, or is still running)".to_owned());
        return info;
    }
    let metrics = match read_metrics(&metrics_path) {
        Ok(value) => value,
        Err(error) => {
            info.status = Value::String("invalid_metrics".to_owned());
            info.findings
                .push(format!("metrics.json unreadable: {error}"));
            return info;
        }
    };
    let Some(map) = metrics.as_object() else {
        info.status = Value::String("invalid_metrics".to_owned());
        info.findings
            .push("metrics.json unreadable: not an object".to_owned());
        return info;
    };
    copy_metrics(&mut info, map);
    let failed = failed_constraints(&metrics);
    if !failed.is_empty() {
        info.failed_constraints = Some(failed);
    }
    inspect_artifacts(&mut info, run_dir, map);
    if check_live
        && let Some(skill_path) = map.get("skill_path")
        && value_truthy(skill_path)
    {
        let path = PathBuf::from(value_to_path_string(skill_path));
        let approved = info.status.as_str() == Some("improved")
            && map
                .get("fitness")
                .is_none_or(|fitness| fitness.as_str() == Some("judge"));
        info.live = Some(live_state(&path, map, approved));
    }
    info
}

/// List run directories under `output_dir` in sorted order.
pub fn list_runs(
    output_dir: &Path,
    skill: Option<&str>,
    status: Option<&str>,
    check_live: bool,
) -> Result<Vec<RunInfo>> {
    let mut runs: Vec<RunInfo> = Vec::new();
    if !output_dir.is_dir() {
        return Ok(runs);
    }
    let skill_filter = skill.filter(|value| !value.is_empty());
    let status_filter = status.filter(|value| !value.is_empty());
    let mut entry_budget = MAX_RUN_ENTRIES;
    let mut inspected: usize = 0;
    for skill_dir in sorted_entries(output_dir, &mut entry_budget)? {
        if is_symlink(&skill_dir) || !skill_dir.is_dir() {
            continue;
        }
        if let Some(wanted) = skill_filter {
            let directory_name = skill_dir
                .file_name()
                .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
            if directory_name != slug(wanted) {
                continue;
            }
        }
        for run_dir in sorted_entries(&skill_dir, &mut entry_budget)? {
            if is_symlink(&run_dir) || !run_dir.is_dir() {
                continue;
            }
            let Some(next_inspected) = inspected.checked_add(1) else {
                return Err(ReportError::value("run record limit exceeded"));
            };
            if next_inspected > MAX_RUN_RECORDS {
                return Err(ReportError::value("run record limit exceeded"));
            }
            inspected = next_inspected;
            let info = inspect_run(&run_dir, check_live);
            if let Some(wanted) = status_filter
                && info.status.as_str() != Some(wanted)
            {
                continue;
            }
            runs.push(info);
        }
    }
    Ok(runs)
}

/// Read and truncate a run's `skill.diff` artifact for display.
pub fn read_run_diff(run_dir: &Path, max_lines: usize) -> Result<Option<String>> {
    let diff_path = run_dir.join("skill.diff");
    if is_symlink(&diff_path) || !diff_path.is_file() {
        return Ok(None);
    }
    let cap = MAX_SKILL_BYTES
        .checked_mul(2)
        .ok_or_else(|| ReportError::value("size limit overflow"))?;
    let text = read_capped(&diff_path, cap)?;
    let lines = split_lines(&text);
    let total = lines.len();
    let mut output = lines
        .iter()
        .take(max_lines)
        .copied()
        .collect::<Vec<&str>>()
        .join("\n");
    if total > max_lines {
        let remaining = total.saturating_sub(max_lines);
        output.push('\n');
        let _ = write!(output, "... ({remaining} more lines)");
    }
    Ok(Some(output))
}

/// Build the initial run inspection record.
fn new_run_info(run_dir: &Path) -> RunInfo {
    let skill_slug = run_dir
        .parent()
        .and_then(Path::file_name)
        .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
    let timestamp = run_dir
        .file_name()
        .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
    RunInfo {
        run_dir: path_text(run_dir),
        skill_slug,
        timestamp,
        findings: Vec::new(),
        artifacts: RunArtifacts {
            baseline_skill_md: false,
            evolved_skill_md: false,
            evolved_candidate_md: None,
            skill_diff: false,
        },
        status: Value::String("unknown".to_owned()),
        skill_name: None,
        skill_path: None,
        optimizer: None,
        fitness: None,
        baseline_score: None,
        evolved_score: None,
        improvement: None,
        p_value: None,
        holdout_units: None,
        holdout_examples: None,
        constraints_passed: None,
        baseline_size: None,
        evolved_size: None,
        elapsed_seconds: None,
        optimization_seconds: None,
        failed_constraints: None,
        live: None,
    }
}

/// Copy selected metrics keys into the run record.
fn copy_metrics(info: &mut RunInfo, map: &Map<String, Value>) {
    info.status = map
        .get("status")
        .cloned()
        .unwrap_or_else(|| Value::String("unknown".to_owned()));
    info.skill_name = map.get("skill_name").cloned();
    info.skill_path = map.get("skill_path").cloned();
    info.optimizer = map.get("optimizer").cloned();
    info.fitness = map.get("fitness").cloned();
    info.baseline_score = map.get("baseline_score").cloned();
    info.evolved_score = map.get("evolved_score").cloned();
    info.improvement = map.get("improvement").cloned();
    info.p_value = map.get("p_value").cloned();
    info.holdout_units = map.get("holdout_units").cloned();
    info.holdout_examples = map.get("holdout_examples").cloned();
    info.constraints_passed = map.get("constraints_passed").cloned();
    info.baseline_size = map.get("baseline_size").cloned();
    info.evolved_size = map.get("evolved_size").cloned();
    info.elapsed_seconds = map.get("elapsed_seconds").cloned();
    info.optimization_seconds = map.get("optimization_seconds").cloned();
}

/// Check required artifacts and recorded body hashes.
///
/// Budget and optimization-failure runs keep the baseline in
/// `evolved_skill.md` and the hashed candidate in `evolved_candidate.md`; an
/// early budget stop writes only the baseline.
fn inspect_artifacts(info: &mut RunInfo, run_dir: &Path, map: &Map<String, Value>) {
    let candidate_preserved = map.get("candidate_preserved").and_then(Value::as_bool);
    let placeholder = candidate_preserved == Some(true)
        || map.get("failure_stage").and_then(Value::as_str) == Some("optimization");
    let early = candidate_preserved == Some(false) && !map.contains_key("evolved_sha256");
    let mut checks: Vec<(&str, &str)> = vec![("baseline_skill.md", "baseline_sha256")];
    if early {
        if run_dir.join("evolved_skill.md").exists() {
            info.findings
                .push("unexpected evolved_skill.md in a baseline-only budget stop".to_owned());
        }
    } else {
        let evolved_key = if placeholder {
            "baseline_sha256"
        } else {
            "evolved_sha256"
        };
        checks.push(("evolved_skill.md", evolved_key));
        if placeholder {
            let candidate = run_dir.join("evolved_candidate.md");
            info.artifacts.evolved_candidate_md = Some(artifact_present(&candidate));
            checks.push(("evolved_candidate.md", "evolved_sha256"));
        }
        if !info.artifacts.skill_diff {
            info.findings.push("missing artifact skill.diff".to_owned());
        }
    }
    for (name, key) in checks {
        let present = match name {
            "baseline_skill.md" => info.artifacts.baseline_skill_md,
            "evolved_skill.md" => info.artifacts.evolved_skill_md,
            _ => info.artifacts.evolved_candidate_md.unwrap_or(false),
        };
        if !present {
            info.findings.push(format!("missing artifact {name}"));
            continue;
        }
        let Some(digest) = artifact_body_sha(&run_dir.join(name)) else {
            info.findings.push(format!("unreadable artifact {name}"));
            continue;
        };
        match map.get(key).filter(|recorded| value_truthy(recorded)) {
            Some(recorded) if recorded.as_str() == Some(digest.as_str()) => {}
            Some(_) => info
                .findings
                .push(format!("{name} does not match recorded {key}")),
            None => info.findings.push(format!("missing recorded {key}")),
        }
    }
}

/// Read and validate one metrics document.
fn read_metrics(path: &Path) -> Result<Value> {
    let text = read_capped(path, MAX_METRICS_BYTES)?;
    let value: Value = serde_json::from_str(&text)?;
    if !value.is_object() {
        return Err(ReportError::value("not an object"));
    }
    validate_finite_numbers(&value, 0)?;
    Ok(value)
}

/// Reject non-finite numbers and excessive nesting before copying metrics.
fn validate_finite_numbers(value: &Value, depth: usize) -> Result<()> {
    if depth > MAX_METRICS_DEPTH {
        return Err(ReportError::value("metrics nesting exceeds limit"));
    }
    match value {
        Value::Number(number) => {
            if let Some(parsed) = number.as_f64()
                && !parsed.is_finite()
            {
                return Err(ReportError::value("non-finite number in metrics"));
            }
        }
        Value::Array(entries) => {
            for entry in entries {
                validate_finite_numbers(entry, depth.saturating_add(1))?;
            }
        }
        Value::Object(map) => {
            for entry in map.values() {
                validate_finite_numbers(entry, depth.saturating_add(1))?;
            }
        }
        Value::Null | Value::Bool(_) | Value::String(_) => {}
    }
    Ok(())
}

/// Collect names of constraints whose `passed` value is not truthy.
fn failed_constraints(metrics: &Value) -> Vec<Value> {
    let Some(Value::Array(constraint_list)) = metrics.get("constraints") else {
        return Vec::new();
    };
    let mut failed: Vec<Value> = Vec::new();
    for constraint in constraint_list {
        if let Value::Object(entry) = constraint {
            let passed = entry.get("passed").is_some_and(value_truthy);
            if !passed {
                failed.push(entry.get("name").cloned().unwrap_or(Value::Null));
            }
        }
    }
    failed
}

/// Interpret a JSON value with the reference truthiness rules.
fn value_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number
            .as_f64()
            .is_some_and(|parsed| !matches!(parsed.classify(), FpCategory::Zero)),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Render a recorded skill path value for filesystem lookup.
fn value_to_path_string(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Number(number) => number.to_string(),
        Value::Bool(flag) => {
            if *flag {
                "True".to_owned()
            } else {
                "False".to_owned()
            }
        }
        other => other.to_string(),
    }
}

/// Determine whether a live skill matches the baseline, the evolved body, or
/// has drifted.
fn live_state(path: &Path, metrics: &Map<String, Value>, approved: bool) -> String {
    let named_skill = path.file_name().and_then(std::ffi::OsStr::to_str) == Some("SKILL.md");
    let clean_path = !path
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir));
    if !named_skill || !clean_path {
        return "missing".to_owned();
    }
    let regular = std::fs::symlink_metadata(path)
        .is_ok_and(|metadata| metadata.file_type().is_file() && !metadata.file_type().is_symlink());
    if !regular {
        return "missing".to_owned();
    }
    let Ok(raw) = read_capped(path, MAX_SKILL_BYTES) else {
        return "unreadable".to_owned();
    };
    let live = body_sha256(&raw);
    let evolved = metrics.get("evolved_sha256").and_then(Value::as_str);
    let Some(baseline) = metrics
        .get("baseline_sha256")
        .filter(|value| value_truthy(value))
        .and_then(Value::as_str)
    else {
        return "unrecorded".to_owned();
    };
    if evolved == Some(live.as_str()) && baseline != live.as_str() {
        return if approved {
            "evolved_applied".to_owned()
        } else {
            "unapproved_candidate_applied".to_owned()
        };
    }
    if baseline == live.as_str() {
        "baseline".to_owned()
    } else {
        "drifted".to_owned()
    }
}

/// Report whether an artifact is a regular non-symlink file.
fn artifact_present(path: &Path) -> bool {
    !is_symlink(path) && path.is_file()
}

/// Stream directory entries into a sorted list within `entry_budget`.
fn sorted_entries(directory: &Path, entry_budget: &mut usize) -> Result<Vec<PathBuf>> {
    let mut paths: Vec<PathBuf> = Vec::new();
    for item in std::fs::read_dir(directory)? {
        let entry = item?;
        let Some(remaining) = (*entry_budget).checked_sub(1) else {
            return Err(ReportError::value("run directory entry limit exceeded"));
        };
        *entry_budget = remaining;
        paths.push(entry.path());
    }
    paths.sort();
    Ok(paths)
}
