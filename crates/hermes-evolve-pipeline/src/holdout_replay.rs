//! Offline replay of a recorded skill holdout verdict.
//!
//! This module never constructs or calls a model. It consumes the opt-in
//! `holdout_evidence.jsonl` file and recomputes the verdict through the same
//! exact fitness and aggregation paths as the live run. Judge dimensions are
//! replayed from the record; heuristic and literal scores are recomputed from
//! the recorded responses.
//!
//! Error classes mirror the reference command:
//!
//! * [`HoldoutReplayError::Refused`] means evidence is missing, incomplete,
//!   tampered, or internally inconsistent. Exit status: 1.
//! * [`HoldoutReplayError::VerdictMismatch`] means intact evidence recomputes
//!   to a different verdict than `metrics.json`. Exit status: 3.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

use hermes_evolve_core::PyRandom;
use hermes_evolve_core::digest::{sha256_hex, sha256_str};
use hermes_evolve_dataset::types::{DatasetSplit, EvalExample};
use hermes_evolve_gates::{FitnessScore, Fraction, GoldExample, Prediction, SkillMetric};
use hermes_evolve_ingest::dataset_builder::task_vote_key;
use hermes_evolve_stats::permutation::{PairedPermutationOptions, paired_permutation_pvalue_exact};
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Number, Value, json};

use crate::dataset::{HoldoutUnit, exact_unit_means, holdout_units};
use crate::holdout_evidence::{EVIDENCE_FILENAME, EVIDENCE_SCHEMA, MAX_EVIDENCE_BYTES};
use crate::keyword_tail::keyword_tail;
use crate::protected_holdout::{ProtectedRule, ProtectedVerdict};

/// Maximum bytes read from `metrics.json` while replaying.
const MAX_METRICS_BYTES: usize = 16 * 1024 * 1024;
/// Judge dimensions recorded for judge-metric runs.
const JUDGE_DIMENSIONS: [(&str, f64); 4] = [
    ("correctness", 1.0),
    ("procedure_following", 1.0),
    ("conciseness", 1.0),
    ("length_penalty", 0.3),
];
/// Bounded keyword-tail vote count.
const HEURISTIC_TAIL_MAX_N: usize = 512;
/// Bounded keyword-tail state count.
const HEURISTIC_TAIL_MAX_STATES: usize = 20_000;
/// Exact enumeration cutoff for the fallback paired test.
const HEURISTIC_EXACT_MAX_N: usize = 24;

/// A refusal to replay, or a recomputed verdict mismatch.
#[derive(Debug)]
pub enum HoldoutReplayError {
    /// Evidence is missing, incomplete, tampered, or inconsistent.
    Refused(String),
    /// Intact evidence reproduces a different verdict than `metrics.json`.
    VerdictMismatch(String),
}

impl HoldoutReplayError {
    /// Return the reference process exit status for this class.
    pub const fn exit_code(&self) -> u8 {
        match self {
            Self::Refused(_) => 1,
            Self::VerdictMismatch(_) => 3,
        }
    }
}

impl fmt::Display for HoldoutReplayError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(message) | Self::VerdictMismatch(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for HoldoutReplayError {}

/// Successful replay report rendered by the CLI.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ReplayReport {
    /// Always true for a completed replay.
    pub replayed: bool,
    /// Number of holdout examples.
    pub examples: usize,
    /// Number of recorded example/arm rows.
    pub rows: usize,
    /// Number of independent inference units.
    pub units: usize,
    /// Fitness metric used by the run.
    pub fitness: String,
    /// Recomputed run status.
    pub status: String,
    /// Mean baseline score.
    pub baseline_score: f64,
    /// Mean evolved score.
    pub evolved_score: f64,
    /// Exact mean difference rendered as a float.
    pub improvement: f64,
    /// One-sided paired p-value.
    pub p_value: f64,
    /// Complete model description copied from the header.
    pub models: Value,
}

/// Recompute a recorded holdout verdict offline, refusing tampered evidence.
#[allow(clippy::too_many_lines)]
pub fn replay(run_dir: &Path) -> std::result::Result<ReplayReport, HoldoutReplayError> {
    let metrics_value = load_json(&run_dir.join("metrics.json"), "metrics.json")?;
    let metrics = metrics_value
        .as_object()
        .ok_or_else(|| refuse("Unreadable metrics.json"))?;
    let Some(block) = metrics.get("holdout_evidence").and_then(Value::as_object) else {
        return Err(refuse(
            "Run recorded no holdout evidence; re-run with --record-holdout",
        ));
    };
    if block.get("complete") != Some(&Value::Bool(true)) {
        return Err(refuse(
            "Evidence is incomplete (cap hit or interrupted holdout); no verdict to replay",
        ));
    }
    let raw = read_bounded(&run_dir.join(EVIDENCE_FILENAME), "Evidence file is missing")?;
    let digest = sha256_hex(&raw);
    let byte_count = u64::try_from(raw.len()).unwrap_or(u64::MAX);
    if block.get("sha256").and_then(Value::as_str) != Some(digest.as_str())
        || integer_value(block.get("bytes")) != Some(i128::from(byte_count))
    {
        return Err(refuse(
            "Evidence digest mismatch: the file changed after the run \
             (edited score, deleted row or truncated response)",
        ));
    }
    let text = String::from_utf8(raw).map_err(|_| refuse("Unreadable evidence file"))?;
    let mut records = Vec::new();
    for line in text.split('\n') {
        if line.trim().is_empty() {
            continue;
        }
        records.push(strict_json(line).map_err(|_| refuse("Unreadable evidence file"))?);
    }
    let Some(header_value) = records.first() else {
        return Err(refuse("Evidence has no header record"));
    };
    let header = header_value
        .as_object()
        .ok_or_else(|| refuse("Evidence has no header record"))?;
    if header.get("record").and_then(Value::as_str) != Some("header") {
        return Err(refuse("Evidence has no header record"));
    }
    let schema = header.get("schema").and_then(Value::as_u64);
    if schema != Some(EVIDENCE_SCHEMA) {
        return Err(refuse("Unsupported evidence schema version"));
    }
    for key in [
        "seed",
        "timestamp",
        "trial_id",
        "baseline_sha256",
        "evolved_sha256",
        "models",
        "holdout_examples",
    ] {
        let matches = if matches!(key, "seed" | "holdout_examples") {
            integer_value(header.get(key)) == integer_value(metrics.get(key))
        } else {
            header.get(key) == metrics.get(key)
        };
        if !matches {
            return Err(refuse(format!(
                "Evidence header {key} does not match metrics.json"
            )));
        }
    }
    let metric = header
        .get("metric")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse("Invalid fitness or seed in the evidence header"))?;
    if Some(metric) != metrics.get("fitness").and_then(Value::as_str) {
        return Err(refuse("Evidence header metric does not match metrics.json"));
    }
    if !matches!(metric, "judge" | "heuristic" | "exact")
        || integer_value(header.get("seed"))
            .and_then(|value| i64::try_from(value).ok())
            .is_none()
    {
        return Err(refuse("Invalid fitness or seed in the evidence header"));
    }
    let seed = integer_value(header.get("seed"))
        .and_then(|value| i64::try_from(value).ok())
        .ok_or_else(|| refuse("Invalid fitness or seed in the evidence header"))?;
    let alpha = header
        .get("alpha")
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite() && *value > 0.0 && *value < 1.0)
        .ok_or_else(|| refuse("Invalid significance alpha in the evidence header"))?;
    let n = metrics
        .get("holdout_examples")
        .and_then(|value| integer_value(Some(value)))
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| *value >= 1)
        .ok_or_else(|| refuse("metrics.json has no valid holdout_examples count"))?;
    let rows = records.get(1..).unwrap_or(&[]);
    let expected_rows = n.saturating_mul(2);
    if rows.len() != expected_rows
        || integer_value(block.get("rows"))
            != integer_value(Some(&Value::from(
                u64::try_from(rows.len()).unwrap_or(u64::MAX),
            )))
    {
        return Err(refuse(
            "Evidence row count does not match the recorded holdout (deleted or extra rows)",
        ));
    }

    let mut by_example: BTreeMap<(usize, usize), &Map<String, Value>> = BTreeMap::new();
    for row in rows {
        let object = row
            .as_object()
            .ok_or_else(|| refuse("Expected one evidence object per line"))?;
        let example = object
            .get("example")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| refuse("Invalid example/arm index in evidence"))?;
        let arm = object
            .get("arm")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| refuse("Invalid example/arm index in evidence"))?;
        if by_example.insert((example, arm), object).is_some() {
            return Err(refuse("Duplicate evidence row"));
        }
    }
    let expected_pairs: BTreeSet<(usize, usize)> = (0..n)
        .flat_map(|example| [(example, 0), (example, 1)])
        .collect();
    if by_example.keys().copied().collect::<BTreeSet<_>>() != expected_pairs {
        return Err(refuse("Missing or unexpected example/arm rows"));
    }

    let mut unit_ids = Vec::with_capacity(n);
    let mut order = Vec::with_capacity(n);
    let mut scores: [Vec<Fraction>; 2] = [Vec::with_capacity(n), Vec::with_capacity(n)];
    for example in 0..n {
        let first = by_example
            .get(&(example, 0))
            .copied()
            .ok_or_else(|| refuse("Missing or unexpected example/arm rows"))?;
        let second = by_example
            .get(&(example, 1))
            .copied()
            .ok_or_else(|| refuse("Missing or unexpected example/arm rows"))?;
        check_row(first, header, metric)?;
        check_row(second, header, metric)?;
        let first_unit = first
            .get("unit")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok());
        let second_unit = second
            .get("unit")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok());
        let (Some(first_unit), Some(second_unit)) = (first_unit, second_unit) else {
            return Err(refuse(format!(
                "Example {example}: arms disagree on the inference unit"
            )));
        };
        if first_unit != second_unit {
            return Err(refuse(format!(
                "Example {example}: arms disagree on the inference unit"
            )));
        }
        if first.get("task_input") != second.get("task_input")
            || first.get("expected_behavior") != second.get("expected_behavior")
        {
            return Err(refuse(format!(
                "Example {example}: arms disagree on the task or rubric"
            )));
        }
        if first.get("example_fields") != second.get("example_fields") {
            return Err(refuse(format!(
                "Example {example}: arms disagree on the example fields"
            )));
        }
        let first_order = first.get("first").and_then(Value::as_bool);
        let second_order = second.get("first").and_then(Value::as_bool);
        let (Some(first_order), Some(second_order)) = (first_order, second_order) else {
            return Err(refuse("Invalid example/arm/order field in evidence"));
        };
        if first_order == second_order {
            return Err(refuse(format!(
                "Example {example}: arm order flags are inconsistent"
            )));
        }
        unit_ids.push(first_unit);
        order.push(u8::from(!first_order));
        scores[0].push(recompute_row(first, metric)?);
        scores[1].push(recompute_row(second, metric)?);
    }

    let examples = evidence_examples(&by_example, n)?;
    let dataset = DatasetSplit {
        train: Vec::new(),
        val: Vec::new(),
        holdout: examples,
    };
    let units = holdout_units(&dataset).map_err(|error| refuse(error.to_string()))?;
    let mut indices: BTreeMap<HoldoutUnit, usize> = BTreeMap::new();
    let mut computed_units = Vec::with_capacity(units.len());
    for unit in &units {
        let next = indices.len();
        let index = *indices.entry(unit.clone()).or_insert(next);
        computed_units.push(index);
    }
    if unit_ids != computed_units {
        return Err(refuse(
            "Inference units do not match the recorded conversation groups",
        ));
    }
    let expected_order = expected_arm_order(&unit_ids, seed)?;
    if order != expected_order {
        return Err(refuse(
            "Arm order does not reproduce from the recorded seed",
        ));
    }
    let Some(recorded_order) = metrics.get("holdout_first_arm") else {
        return Err(refuse(
            "metrics.json recorded no holdout verdict fields (the run ended before a verdict, \
             e.g. source_changed); arm order cannot be verified against the run",
        ));
    };
    if recorded_order != &arm_order_value(&expected_order) {
        return Err(refuse(
            "Arm order does not reproduce from the recorded seed",
        ));
    }

    let vetoed = check_protected(header, metrics, &dataset, &units, &scores[0], &scores[1])?;
    let baseline_units =
        exact_unit_means(&units, &scores[0]).map_err(|error| refuse(error.to_string()))?;
    let evolved_units =
        exact_unit_means(&units, &scores[1]).map_err(|error| refuse(error.to_string()))?;
    let avg_baseline = Fraction::mean(&baseline_units)
        .ok_or_else(|| refuse("cannot average an empty score list"))?;
    let avg_evolved = Fraction::mean(&evolved_units)
        .ok_or_else(|| refuse("cannot average an empty score list"))?;
    let improvement_exact = avg_evolved.subtract(&avg_baseline);
    let (p_value, histogram_used) = p_value(metric, &baseline_units, &evolved_units, seed, alpha)?;
    let significant = improvement_exact > Fraction::zero() && p_value < alpha;
    let status = if !significant {
        "not_improved"
    } else if vetoed {
        "protected_veto"
    } else if metric == "heuristic" {
        "proxy_gain"
    } else {
        "improved"
    };

    let baseline_float = floats(&scores[0])?;
    let evolved_float = floats(&scores[1])?;
    let baseline_unit_float = floats(&baseline_units)?;
    let evolved_unit_float = floats(&evolved_units)?;
    let baseline_score = fraction_float(&avg_baseline, "baseline_score")?;
    let evolved_score = fraction_float(&avg_evolved, "evolved_score")?;
    let improvement = fraction_float(&improvement_exact, "improvement")?;
    require_metric(metrics, "baseline_scores", &float_array(&baseline_float))?;
    require_metric(metrics, "evolved_scores", &float_array(&evolved_float))?;
    require_metric(
        metrics,
        "baseline_unit_scores",
        &float_array(&baseline_unit_float),
    )?;
    require_metric(
        metrics,
        "evolved_unit_scores",
        &float_array(&evolved_unit_float),
    )?;
    require_metric(metrics, "baseline_score", &number_value(baseline_score)?)?;
    require_metric(metrics, "evolved_score", &number_value(evolved_score)?)?;
    require_metric(metrics, "improvement", &number_value(improvement)?)?;
    require_metric(metrics, "p_value", &number_value(p_value)?)?;
    require_metric(
        metrics,
        "holdout_units",
        &Value::from(u64::try_from(baseline_units.len()).unwrap_or(u64::MAX)),
    )?;
    require_metric(metrics, "status", &Value::String(status.to_owned()))?;
    if metric == "judge" {
        require_metric(
            metrics,
            "judge_unit_ratios",
            &ratio_pairs(&baseline_units, &evolved_units),
        )?;
    }
    if metric == "heuristic" {
        require_metric(
            metrics,
            "heuristic_unit_ratios",
            &ratio_pairs(&baseline_units, &evolved_units),
        )?;
        require_metric(
            metrics,
            "heuristic_exact_max_n",
            &Value::from(u64::try_from(HEURISTIC_EXACT_MAX_N).unwrap_or(u64::MAX)),
        )?;
        require_metric(
            metrics,
            "heuristic_histogram",
            &json!({
                "max_n": HEURISTIC_TAIL_MAX_N,
                "max_states": HEURISTIC_TAIL_MAX_STATES,
                "used": histogram_used,
            }),
        )?;
    }
    Ok(ReplayReport {
        replayed: true,
        examples: n,
        rows: rows.len(),
        units: baseline_units.len(),
        fitness: metric.to_owned(),
        status: status.to_owned(),
        baseline_score,
        evolved_score,
        improvement,
        p_value,
        models: header.get("models").cloned().unwrap_or(Value::Null),
    })
}

/// Validate one evidence row's static fields against the run header.
fn check_row(
    row: &Map<String, Value>,
    header: &Map<String, Value>,
    metric: &str,
) -> std::result::Result<(), HoldoutReplayError> {
    let example = row.get("example").and_then(Value::as_u64).unwrap_or(0);
    let arm = row.get("arm").and_then(Value::as_u64).unwrap_or(0);
    if row.get("first").and_then(Value::as_bool).is_none() {
        return Err(refuse("Invalid example/arm/order field in evidence"));
    }
    let Some(task_input) = row.get("task_input").and_then(Value::as_str) else {
        return Err(refuse(format!(
            "Example {example} arm {arm}: missing or non-text task_input"
        )));
    };
    let Some(expected_behavior) = row.get("expected_behavior").and_then(Value::as_str) else {
        return Err(refuse(format!(
            "Example {example} arm {arm}: missing or non-text expected_behavior"
        )));
    };
    let Some(response) = row.get("response").and_then(Value::as_str) else {
        return Err(refuse(format!(
            "Example {example} arm {arm}: missing or non-text response"
        )));
    };
    let Some(response_sha256) = row.get("response_sha256").and_then(Value::as_str) else {
        return Err(refuse(format!(
            "Example {example} arm {arm}: missing or non-text response_sha256"
        )));
    };
    if response_sha256 != sha256_str(response).as_str() {
        return Err(refuse(format!(
            "Example {example} arm {arm}: response does not match its recorded hash \
             (truncated or edited)"
        )));
    }
    let Some(task_key) = row.get("task_key").and_then(Value::as_str) else {
        return Err(refuse(format!(
            "Example {example} arm {arm}: missing or non-text task_key"
        )));
    };
    if task_key != task_vote_key(task_input).as_str() {
        return Err(refuse(format!(
            "Example {example} arm {arm}: task reference does not match the task text"
        )));
    }
    let Some(fields) = row.get("example_fields").and_then(Value::as_object) else {
        return Err(refuse(format!(
            "Example {example} arm {arm}: example fields do not match the recorded task"
        )));
    };
    if fields.get("task_input").and_then(Value::as_str) != Some(task_input)
        || fields.get("expected_behavior").and_then(Value::as_str) != Some(expected_behavior)
    {
        return Err(refuse(format!(
            "Example {example} arm {arm}: example fields do not match the recorded task"
        )));
    }
    for key in ["difficulty", "category", "source"] {
        if fields.get(key).and_then(Value::as_str).is_none() {
            return Err(refuse(format!(
                "Example {example} arm {arm}: missing or non-text example {key}"
            )));
        }
    }
    let roles = header
        .get("models")
        .and_then(Value::as_object)
        .and_then(|models| models.get("roles"))
        .and_then(Value::as_object)
        .ok_or_else(|| refuse("Evidence header models are malformed"))?;
    let task_model = roles
        .get("task")
        .and_then(Value::as_object)
        .and_then(|role| role.get("model"))
        .and_then(Value::as_str)
        .ok_or_else(|| refuse("Evidence header task model is malformed"))?;
    let judge_model = if metric == "judge" {
        Some(
            roles
                .get("judge")
                .and_then(Value::as_object)
                .and_then(|role| role.get("model"))
                .and_then(Value::as_str)
                .ok_or_else(|| refuse("Evidence header judge model is malformed"))?,
        )
    } else {
        None
    };
    let expected_models = json!({
        "task": task_model,
        "judge": judge_model,
    });
    if row.get("models") != Some(&expected_models) {
        return Err(refuse(format!(
            "Example {example} arm {arm}: model IDs do not match the run header"
        )));
    }
    if metric == "judge" {
        let Some(judge) = row.get("judge").and_then(Value::as_object) else {
            return Err(refuse(format!(
                "Example {example} arm {arm}: missing judge dimensions or feedback"
            )));
        };
        if judge.get("feedback").and_then(Value::as_str).is_none() {
            return Err(refuse(format!(
                "Example {example} arm {arm}: missing judge dimensions or feedback"
            )));
        }
        for (key, limit) in JUDGE_DIMENSIONS {
            let value = judge.get(key).and_then(Value::as_f64);
            if value.is_none_or(|value| !value.is_finite() || !(0.0..=limit).contains(&value)) {
                return Err(refuse(format!(
                    "Example {example} arm {arm}: invalid recorded judge {key}"
                )));
            }
        }
    } else if row
        .get("detail")
        .and_then(Value::as_object)
        .and_then(|detail| detail.get("feedback"))
        .and_then(Value::as_str)
        .is_none()
    {
        return Err(refuse(format!(
            "Example {example} arm {arm}: missing score detail"
        )));
    }
    if row.get("score").and_then(Value::as_str).is_none() {
        return Err(refuse(format!(
            "Example {example} arm {arm}: missing or non-text score"
        )));
    }
    Ok(())
}

/// Recompute one recorded response through the live fitness code path.
fn recompute_row(
    row: &Map<String, Value>,
    metric: &str,
) -> std::result::Result<Fraction, HoldoutReplayError> {
    let example = row.get("example").and_then(Value::as_u64).unwrap_or(0);
    let arm = row.get("arm").and_then(Value::as_u64).unwrap_or(0);
    let task_input = row
        .get("task_input")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse(format!("Example {example} arm {arm}: missing task text")))?;
    let expected_behavior = row
        .get("expected_behavior")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse(format!("Example {example} arm {arm}: missing rubric")))?;
    let response = row
        .get("response")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse(format!("Example {example} arm {arm}: missing response")))?;
    if response.trim().is_empty() {
        return Err(refuse(format!(
            "Example {example} arm {arm}: response does not score (missing or blank output)"
        )));
    }
    let recorded = row
        .get("score")
        .and_then(Value::as_str)
        .and_then(Fraction::parse)
        .ok_or_else(|| {
            refuse(format!(
                "Example {example} arm {arm}: unreadable recorded score"
            ))
        })?;
    let gold = GoldExample::new(task_input, expected_behavior);
    let prediction = Prediction::new(response);
    let score = match metric {
        "judge" => {
            let judge = row.get("judge").and_then(Value::as_object).ok_or_else(|| {
                refuse(format!("Example {example} arm {arm}: missing judge record"))
            })?;
            let number = |key: &str| {
                judge.get(key).and_then(Value::as_f64).ok_or_else(|| {
                    refuse(format!(
                        "Example {example} arm {arm}: invalid recorded judge {key}"
                    ))
                })
            };
            let feedback = judge
                .get("feedback")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    refuse(format!(
                        "Example {example} arm {arm}: missing judge feedback"
                    ))
                })?;
            let fitness = FitnessScore {
                correctness: number("correctness")?,
                procedure_following: number("procedure_following")?,
                conciseness: number("conciseness")?,
                length_penalty: number("length_penalty")?,
                feedback: feedback.to_owned(),
            };
            fitness.holdout_composite().map_err(|error| {
                refuse(format!(
                    "Example {example} arm {arm}: response does not score ({error})"
                ))
            })?
        }
        "heuristic" => {
            let detail = SkillMetric::heuristic()
                .evaluate(&gold, &prediction)
                .map_err(|error| {
                    refuse(format!(
                        "Example {example} arm {arm}: response does not score ({error})"
                    ))
                })?;
            let recorded_feedback = row
                .get("detail")
                .and_then(Value::as_object)
                .and_then(|detail| detail.get("feedback"))
                .and_then(Value::as_str)
                .unwrap_or_default();
            if detail.feedback != recorded_feedback {
                return Err(refuse(format!(
                    "Example {example} arm {arm}: feedback does not reproduce"
                )));
            }
            SkillMetric::heuristic()
                .with_holdout(true)
                .holdout_score(&gold, &prediction)
                .map_err(|error| {
                    refuse(format!(
                        "Example {example} arm {arm}: response does not score ({error})"
                    ))
                })?
        }
        _ => {
            let detail = SkillMetric::exact()
                .evaluate(&gold, &prediction)
                .map_err(|error| {
                    refuse(format!(
                        "Example {example} arm {arm}: response does not score ({error})"
                    ))
                })?;
            let recorded_feedback = row
                .get("detail")
                .and_then(Value::as_object)
                .and_then(|detail| detail.get("feedback"))
                .and_then(Value::as_str)
                .unwrap_or_default();
            if detail.feedback != recorded_feedback {
                return Err(refuse(format!(
                    "Example {example} arm {arm}: feedback does not reproduce"
                )));
            }
            Fraction::from_f64(detail.score).map_err(|_| {
                refuse(format!(
                    "Example {example} arm {arm}: response does not score"
                ))
            })?
        }
    };
    if score != recorded {
        return Err(refuse(format!(
            "Example {example} arm {arm}: recorded score does not reproduce from the response \
             and judge record"
        )));
    }
    Ok(score)
}

/// Reconstruct the producer's conversation units from recorded example fields.
fn evidence_examples(
    by_example: &BTreeMap<(usize, usize), &Map<String, Value>>,
    n: usize,
) -> std::result::Result<Vec<EvalExample>, HoldoutReplayError> {
    let mut examples = Vec::with_capacity(n);
    for example in 0..n {
        let fields = by_example
            .get(&(example, 0))
            .and_then(|row| row.get("example_fields"))
            .ok_or_else(|| refuse(format!("Example {example}: missing example fields")))?;
        if let Some(group) = fields.get("group")
            && !group.is_string()
        {
            return Err(refuse("Invalid conversation group for inference unit"));
        }
        examples.push(
            serde_json::from_value::<EvalExample>(fields.clone())
                .map_err(|_| refuse(format!("Example {example}: invalid example fields")))?,
        );
    }
    Ok(examples)
}

/// Recompute one order bit per distinct inference unit.
fn expected_arm_order(
    unit_ids: &[usize],
    seed: i64,
) -> std::result::Result<Vec<u8>, HoldoutReplayError> {
    let mut visited = BTreeSet::new();
    let mut distinct = Vec::new();
    for unit in unit_ids {
        if visited.insert(*unit) {
            distinct.push(*unit);
        }
    }
    let mut rng = PyRandom::from_seed_str(&format!("holdout-order:{seed}"));
    let mut bits = BTreeMap::new();
    for unit in &distinct {
        let bit = rng
            .getrandbits_u32(1)
            .map_err(|_| refuse("Inference unit order could not be reproduced"))?;
        bits.insert(*unit, u8::try_from(bit).unwrap_or(0));
    }
    unit_ids
        .iter()
        .map(|unit| {
            bits.get(unit)
                .copied()
                .ok_or_else(|| refuse("Inference unit order could not be reproduced"))
        })
        .collect()
}

/// Verify the protected-row audit, returning whether it vetoes promotion.
#[allow(clippy::too_many_lines)]
fn check_protected(
    header: &Map<String, Value>,
    metrics: &Map<String, Value>,
    dataset: &DatasetSplit,
    units: &[HoldoutUnit],
    baseline: &[Fraction],
    evolved: &[Fraction],
) -> std::result::Result<bool, HoldoutReplayError> {
    let cfg = header.get("protected");
    let audit = metrics.get("protected_holdout");
    let Some(cfg) = cfg.filter(|value| !value.is_null()) else {
        if audit.is_some() {
            return Err(mismatch(
                "metrics.json claims a protected-row audit the evidence did not record",
            ));
        }
        return Ok(false);
    };
    let cfg = cfg
        .as_object()
        .ok_or_else(|| refuse("Invalid protected rule in the evidence header"))?;
    let categories: Vec<String> = cfg
        .get("categories")
        .and_then(Value::as_array)
        .ok_or_else(|| refuse("Invalid protected rule in the evidence header"))?
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| refuse("Invalid protected rule in the evidence header"))
        })
        .collect::<std::result::Result<_, _>>()?;
    let threshold = cfg
        .get("pass_threshold")
        .and_then(Value::as_f64)
        .ok_or_else(|| refuse("Invalid protected rule in the evidence header"))?;
    let min_units = cfg
        .get("min_units")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| refuse("Invalid protected rule in the evidence header"))?;
    let rule = ProtectedRule::build(&categories, Some(threshold), Some(min_units))
        .map_err(|error| {
            refuse(format!(
                "Invalid protected rule in the evidence header ({error})"
            ))
        })?
        .ok_or_else(|| refuse("Invalid protected rule in the evidence header"))?;
    let audit = audit
        .and_then(Value::as_object)
        .ok_or_else(|| mismatch("metrics.json has no protected-row verdict audit to replay"))?;
    if audit.get("rows").and_then(Value::as_array).is_none() {
        return Err(mismatch(
            "metrics.json has no protected-row verdict audit to replay",
        ));
    }
    if audit.get("pass_threshold").and_then(Value::as_f64) != Some(rule.pass_threshold())
        || audit.get("min_units").and_then(Value::as_u64) != u64::try_from(rule.min_units()).ok()
    {
        return Err(mismatch(
            "Protected audit rule does not match the evidence header",
        ));
    }
    let digest = header
        .get("protected_dataset_digest")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse("Invalid protected rule in the evidence header"))?;
    if audit.get("dataset_digest").and_then(Value::as_str) != Some(digest) {
        return Err(mismatch(
            "Protected audit dataset digest does not match the evidence header",
        ));
    }
    let report = rule
        .evaluate(dataset, units, baseline, evolved)
        .map_err(|error| refuse(error.to_string()))?;
    let mut recomputed = report.metrics.clone();
    recomputed.insert(
        "dataset_digest".to_owned(),
        Value::String(digest.to_owned()),
    );
    if Value::Object(recomputed) != Value::Object(audit.clone()) {
        return Err(mismatch(
            "Recomputed protected categories differ from metrics.json",
        ));
    }
    Ok(report.verdict != ProtectedVerdict::Passed)
}

/// Compute the paired p-value and whether the bounded keyword tail was used.
fn p_value(
    metric: &str,
    baseline: &[Fraction],
    evolved: &[Fraction],
    seed: i64,
    _alpha: f64,
) -> std::result::Result<(f64, bool), HoldoutReplayError> {
    if metric == "heuristic" {
        let tail = keyword_tail(
            baseline,
            evolved,
            HEURISTIC_TAIL_MAX_N,
            HEURISTIC_TAIL_MAX_STATES,
        );
        if let Some(tail) = tail {
            return Ok((tail, true));
        }
        let options = PairedPermutationOptions {
            exact_max_n: HEURISTIC_EXACT_MAX_N,
            seed,
            ..PairedPermutationOptions::default()
        };
        let baseline: Vec<_> = baseline.iter().map(|score| score.ratio().clone()).collect();
        let evolved: Vec<_> = evolved.iter().map(|score| score.ratio().clone()).collect();
        return paired_permutation_pvalue_exact(&baseline, &evolved, options)
            .map(|value| (value, false))
            .map_err(|error| refuse(error.to_string()));
    }
    let options = PairedPermutationOptions {
        seed,
        ..PairedPermutationOptions::default()
    };
    let baseline: Vec<_> = baseline.iter().map(|score| score.ratio().clone()).collect();
    let evolved: Vec<_> = evolved.iter().map(|score| score.ratio().clone()).collect();
    paired_permutation_pvalue_exact(&baseline, &evolved, options)
        .map(|value| (value, false))
        .map_err(|error| refuse(error.to_string()))
}

/// Convert exact fractions to reporting floats.
fn floats(values: &[Fraction]) -> std::result::Result<Vec<f64>, HoldoutReplayError> {
    values
        .iter()
        .map(|value| {
            value
                .to_f64()
                .filter(|value| value.is_finite())
                .ok_or_else(|| refuse("recorded score must be finite"))
        })
        .collect()
}

/// Convert one exact fraction to a reporting float.
fn fraction_float(value: &Fraction, label: &str) -> std::result::Result<f64, HoldoutReplayError> {
    value
        .to_f64()
        .filter(|value| value.is_finite())
        .ok_or_else(|| refuse(format!("{label} must be finite")))
}

/// Build a compact JSON float array.
fn float_array(values: &[f64]) -> Value {
    Value::Array(
        values
            .iter()
            .filter_map(|value| Number::from_f64(*value).map(Value::Number))
            .collect(),
    )
}

/// Build a JSON number, refusing non-finite values.
fn number_value(value: f64) -> std::result::Result<Value, HoldoutReplayError> {
    Number::from_f64(value)
        .map(Value::Number)
        .ok_or_else(|| refuse("recorded score must be finite"))
}

/// Build the `{baseline,evolved}` ratio object used by judge and heuristic runs.
fn ratio_pairs(baseline: &[Fraction], evolved: &[Fraction]) -> Value {
    json!({
        "baseline": baseline.iter().map(ToString::to_string).collect::<Vec<_>>(),
        "evolved": evolved.iter().map(ToString::to_string).collect::<Vec<_>>(),
    })
}

/// Require one recomputed metrics field to equal the recorded field.
fn require_metric(
    metrics: &Map<String, Value>,
    key: &str,
    expected: &Value,
) -> std::result::Result<(), HoldoutReplayError> {
    if metrics.get(key) != Some(expected) {
        return Err(mismatch(format!(
            "Recomputed {key} differs from metrics.json"
        )));
    }
    Ok(())
}

/// Build the recorded arm-order array.
fn arm_order_value(order: &[u8]) -> Value {
    Value::Array(
        order
            .iter()
            .map(|arm| Value::from(u64::from(*arm)))
            .collect(),
    )
}

/// Read and strictly parse one JSON file.
fn load_json(path: &Path, name: &str) -> std::result::Result<Value, HoldoutReplayError> {
    let bytes = read_bounded(path, &format!("Missing {name} in the run directory"))?;
    let text = String::from_utf8(bytes).map_err(|_| refuse(format!("Unreadable {name}")))?;
    strict_json(&text).map_err(|_| refuse(format!("Unreadable {name}")))
}

/// Read a regular file with a hard byte cap.
fn read_bounded(path: &Path, missing: &str) -> std::result::Result<Vec<u8>, HoldoutReplayError> {
    let limit = if path
        .file_name()
        .is_some_and(|name| name.to_string_lossy().as_ref() == EVIDENCE_FILENAME)
    {
        MAX_EVIDENCE_BYTES
    } else {
        MAX_METRICS_BYTES
    };
    let metadata = std::fs::symlink_metadata(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            refuse(missing)
        } else {
            refuse(format!("Unreadable {}", path.display()))
        }
    })?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(refuse(format!("Unreadable {}", path.display())));
    }
    if metadata.len() > u64::try_from(limit).unwrap_or(u64::MAX) {
        return Err(refuse(format!("Unreadable {}", path.display())));
    }
    std::fs::read(path).map_err(|_| refuse(format!("Unreadable {}", path.display())))
}

/// Strict JSON parser that rejects duplicate object keys and non-finite numbers.
fn strict_json(text: &str) -> std::result::Result<Value, serde_json::Error> {
    let mut deserializer = serde_json::Deserializer::from_str(text);
    let StrictValue(value) = StrictValue::deserialize(&mut deserializer)?;
    deserializer.end()?;
    Ok(value)
}

struct StrictValue(Value);

impl<'de> Deserialize<'de> for StrictValue {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(StrictVisitor)
    }
}

struct StrictVisitor;

impl<'de> Visitor<'de> for StrictVisitor {
    type Value = StrictValue;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value with unique object keys")
    }

    fn visit_bool<E>(self, value: bool) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(StrictValue(Value::Bool(value)))
    }

    fn visit_i64<E>(self, value: i64) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(StrictValue(Value::Number(value.into())))
    }

    fn visit_u64<E>(self, value: u64) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(StrictValue(Value::Number(value.into())))
    }

    fn visit_f64<E>(self, value: f64) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        Number::from_f64(value)
            .map(|number| StrictValue(Value::Number(number)))
            .ok_or_else(|| E::custom("non-finite JSON number"))
    }

    fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(StrictValue(Value::String(value.to_owned())))
    }

    fn visit_string<E>(self, value: String) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(StrictValue(Value::String(value)))
    }

    fn visit_unit<E>(self) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(StrictValue(Value::Null))
    }

    fn visit_seq<A>(self, mut sequence: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut values = Vec::new();
        while let Some(StrictValue(value)) = sequence.next_element::<StrictValue>()? {
            values.push(value);
        }
        Ok(StrictValue(Value::Array(values)))
    }

    fn visit_map<A>(self, mut access: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut object = Map::new();
        while let Some(key) = access.next_key::<String>()? {
            if object.contains_key(&key) {
                return Err(de::Error::custom("duplicate JSON key"));
            }
            let StrictValue(value) = access.next_value::<StrictValue>()?;
            object.insert(key, value);
        }
        Ok(StrictValue(Value::Object(object)))
    }
}

/// Read an integer JSON number as a signed wide value.
fn integer_value(value: Option<&Value>) -> Option<i128> {
    value.and_then(|value| {
        value
            .as_i64()
            .map(i128::from)
            .or_else(|| value.as_u64().map(i128::from))
    })
}

/// Build a refusal error.
fn refuse(message: impl Into<String>) -> HoldoutReplayError {
    HoldoutReplayError::Refused(message.into())
}

/// Build a verdict-mismatch error.
fn mismatch(message: impl Into<String>) -> HoldoutReplayError {
    HoldoutReplayError::VerdictMismatch(message.into())
}
