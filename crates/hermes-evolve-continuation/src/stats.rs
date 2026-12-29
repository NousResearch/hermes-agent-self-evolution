//! Paired, per-family statistics.
//!
//! Success is compared against the reference arm on identical instances:
//! exact two-sided McNemar on discordant pairs, plus Wilson 95% intervals for
//! each arm's rate and the mean paired difference in turns on instances both
//! arms finished. No pooling across families is used for tests; pooled numbers
//! are descriptive only.
//!
//! The core computation and Markdown layout are re-exported from
//! `hermes_evolve_stats`; this module adapts record rows and preserves the
//! reference JSON field layout.

use std::collections::BTreeSet;

use hermes_evolve_stats::continuation::{
    Episode as StatsEpisode, PairedReport as StatsPairedReport, markdown as stats_markdown,
    paired_report as stats_paired_report, wilson as stats_wilson,
};
use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};
use serde_json::{Map, Number, Value};

use crate::error::{ContinuationError, Result};
use crate::pyjson::PyJson;
use crate::runner::{Episode, validate_num_predict};

pub use hermes_evolve_stats::continuation::{
    DEFAULT_WILSON_Z, FamilyReport, PolicyRow, mcnemar_exact,
};

/// Wilson score interval for `k` successes out of `n` trials (95%).
pub fn wilson(k: u64, n: u64) -> (f64, f64) {
    stats_wilson(k, n, DEFAULT_WILSON_Z)
}

/// Wilson score interval with an explicit z-score.
pub fn wilson_with_z(k: u64, n: u64, z: f64) -> (f64, f64) {
    stats_wilson(k, n, z)
}

/// Paired, per-family report that serializes with the reference field layout.
#[derive(Clone, Debug)]
pub struct PairedReport {
    inner: StatsPairedReport,
}

impl PairedReport {
    /// Borrow the shared report structure.
    pub fn inner(&self) -> &StatsPairedReport {
        &self.inner
    }

    /// Return the reference arm label.
    pub fn reference(&self) -> &str {
        &self.inner.reference
    }

    /// Return family reports in sorted family order.
    pub fn families(&self) -> &[(String, FamilyReport)] {
        &self.inner.families
    }

    /// Return the shared generation limit when present.
    pub fn num_predict(&self) -> Option<&Number> {
        self.inner.num_predict.as_ref()
    }
}

/// Canonical model key used to compare per-row model identifiers.
fn model_key(object: &Map<String, Value>) -> String {
    match object.get("model") {
        None | Some(Value::Null) => "null".to_owned(),
        Some(value) => PyJson::from_value(value).to_string_sorted(),
    }
}

/// Validate and convert one row generation limit.
fn num_predict_value(object: &Map<String, Value>) -> Result<Option<Number>> {
    match object.get("num_predict") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let limit = validate_num_predict(value)?;
            Ok(Some(Number::from(u64::from(limit))))
        }
    }
}

/// Extract a string field required by a scored row.
fn row_string(object: &Map<String, Value>, key: &str) -> Result<String> {
    object
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| ContinuationError::value(format!("missing or invalid {key} field")))
}

/// Extract a boolean field that may also be encoded as 0 or 1.
fn row_bool(object: &Map<String, Value>, key: &str) -> Result<bool> {
    match object.get(key) {
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(Value::Number(number)) => match number.as_i64() {
            Some(0) => Ok(false),
            Some(1) => Ok(true),
            _ => Err(ContinuationError::value(format!("invalid {key} field"))),
        },
        _ => Err(ContinuationError::value(format!(
            "missing or invalid {key} field"
        ))),
    }
}

/// Extract an unsigned counter field that may also be encoded as a boolean.
fn row_u64(object: &Map<String, Value>, key: &str) -> Result<u64> {
    match object.get(key) {
        Some(Value::Bool(flag)) => Ok(u64::from(*flag)),
        Some(Value::Number(number)) => number
            .as_u64()
            .ok_or_else(|| ContinuationError::value(format!("invalid {key} field"))),
        _ => Err(ContinuationError::value(format!(
            "missing or invalid {key} field"
        ))),
    }
}

/// Extract an optional unsigned counter, distinguishing absence from zero.
fn row_optional_u64(object: &Map<String, Value>, key: &str) -> Result<Option<u64>> {
    match object.get(key) {
        None => Ok(None),
        Some(Value::Bool(flag)) => Ok(Some(u64::from(*flag))),
        Some(Value::Number(number)) => number
            .as_u64()
            .map(Some)
            .ok_or_else(|| ContinuationError::value(format!("invalid {key} field"))),
        Some(_) => Err(ContinuationError::value(format!(
            "missing or invalid {key} field"
        ))),
    }
}

/// Extract the violation counter field.
fn row_violation(object: &Map<String, Value>) -> Result<u64> {
    match object.get("violation") {
        Some(Value::Bool(flag)) => Ok(u64::from(*flag)),
        Some(Value::Number(number)) => number
            .as_u64()
            .ok_or_else(|| ContinuationError::value("invalid violation field")),
        _ => Err(ContinuationError::value(
            "missing or invalid violation field",
        )),
    }
}

/// Extract recorded action labels, ignoring non-string markers.
fn row_actions(object: &Map<String, Value>) -> Result<Vec<String>> {
    match object.get("actions") {
        None => Ok(Vec::new()),
        Some(Value::Array(items)) => Ok(items
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect()),
        Some(_) => Err(ContinuationError::value("invalid actions field")),
    }
}

/// Convert one active row into the shared statistics episode type.
fn row_to_stats(object: &Map<String, Value>, num_predict: Option<Number>) -> Result<StatsEpisode> {
    Ok(StatsEpisode {
        status: "ran".to_owned(),
        family: row_string(object, "family")?,
        policy: row_string(object, "policy")?,
        instance: row_string(object, "instance")?,
        model: object
            .get("model")
            .and_then(Value::as_str)
            .map(str::to_owned),
        num_predict,
        success: row_bool(object, "success")?,
        violation: row_violation(object)?,
        parse_errors: row_u64(object, "parse_errors")?,
        actions: row_actions(object)?,
        calls: row_u64(object, "calls")?,
        turns: row_u64(object, "turns")?,
        checkpoint_chars: row_u64(object, "checkpoint_chars")?,
        prompt_tokens: row_u64(object, "prompt_tokens")?,
        output_tokens: row_u64(object, "output_tokens")?,
        rejected_actions: row_optional_u64(object, "rejected_actions")?,
    })
}

/// Paired, per-family report over continuation episode rows.
///
/// Only rows whose `status` is `ran` (or absent) are scored; all of them must
/// share one generation limit and model, and instances must be unique within a
/// policy. Every policy is compared to `reference` on instances both arms
/// completed.
pub fn paired_report(rows: &[Value], reference: &str) -> Result<PairedReport> {
    let mut active: Vec<&Map<String, Value>> = Vec::new();
    for row in rows {
        let object = row
            .as_object()
            .ok_or_else(|| ContinuationError::value("expected a continuation record"))?;
        match object.get("status") {
            None => active.push(object),
            Some(Value::String(status)) if status == "ran" => active.push(object),
            Some(_) => {}
        }
    }
    let mut limits: Vec<Option<Number>> = Vec::with_capacity(active.len());
    let mut first_limit: Option<Number> = None;
    for (index, object) in active.iter().enumerate() {
        let limit = num_predict_value(object)?;
        if index == 0 {
            first_limit.clone_from(&limit);
        }
        if limit != first_limit {
            return Err(ContinuationError::value("mixed num_predict limits"));
        }
        limits.push(limit);
    }
    let models: BTreeSet<String> = active.iter().copied().map(model_key).collect();
    if models.len() > 1 {
        return Err(ContinuationError::value("mixed model results"));
    }
    let mut episodes = Vec::with_capacity(active.len());
    for (object, limit) in active.iter().copied().zip(limits) {
        episodes.push(row_to_stats(object, limit)?);
    }
    let inner = stats_paired_report(&episodes, reference).map_err(ContinuationError::from_stats)?;
    Ok(PairedReport { inner })
}

/// Paired report over typed episode values.
pub fn paired_report_episodes(episodes: &[Episode], reference: &str) -> Result<PairedReport> {
    let mut rows = Vec::with_capacity(episodes.len());
    for episode in episodes {
        rows.push(episode.to_value()?);
    }
    paired_report(&rows, reference)
}

/// Render a paired report as a Markdown document.
pub fn markdown(report: &PairedReport) -> String {
    stats_markdown(&report.inner)
}

/// Convert an optional float into an ordered JSON value.
fn opt_float(value: Option<f64>) -> PyJson {
    value.map_or(PyJson::Null, PyJson::Float)
}

/// Convert an optional unsigned value into an ordered JSON value.
fn opt_uint(value: Option<u64>) -> PyJson {
    value.map_or(PyJson::Null, |number| PyJson::Int(i128::from(number)))
}

/// Build the ordered JSON tree for one policy row.
fn row_pyjson(row: &PolicyRow) -> PyJson {
    let mut entries = vec![
        ("n".to_owned(), PyJson::Int(i128::from(row.n))),
        ("success".to_owned(), PyJson::Int(i128::from(row.success))),
        ("rate".to_owned(), opt_float(row.rate)),
        (
            "wilson95".to_owned(),
            PyJson::Array(vec![
                PyJson::Float(row.wilson95[0]),
                PyJson::Float(row.wilson95[1]),
            ]),
        ),
        (
            "violations".to_owned(),
            PyJson::Int(i128::from(row.violations)),
        ),
        (
            "parse_errors".to_owned(),
            PyJson::Int(i128::from(row.parse_errors)),
        ),
        (
            "length_stops".to_owned(),
            PyJson::Int(i128::from(row.length_stops)),
        ),
        (
            "empty_stops".to_owned(),
            PyJson::Int(i128::from(row.empty_stops)),
        ),
        ("calls".to_owned(), PyJson::Int(i128::from(row.calls))),
        ("turns".to_owned(), PyJson::Int(i128::from(row.turns))),
        (
            "checkpoint_chars_mean".to_owned(),
            opt_float(row.checkpoint_chars_mean),
        ),
        (
            "prompt_tokens".to_owned(),
            PyJson::Int(i128::from(row.prompt_tokens)),
        ),
        (
            "output_tokens".to_owned(),
            PyJson::Int(i128::from(row.output_tokens)),
        ),
        (
            "rejected_actions".to_owned(),
            opt_uint(row.rejected_actions),
        ),
        ("invalid_actions".to_owned(), opt_uint(row.invalid_actions)),
        ("clean_success".to_owned(), opt_uint(row.clean_success)),
        ("clean_rate".to_owned(), opt_float(row.clean_rate)),
    ];
    if row.breaks_vs_ref.is_some() {
        entries.push(("breaks_vs_ref".to_owned(), opt_uint(row.breaks_vs_ref)));
        entries.push(("fixes_vs_ref".to_owned(), opt_uint(row.fixes_vs_ref)));
        entries.push(("mcnemar_p".to_owned(), opt_float(row.mcnemar_p)));
        entries.push(("delta_rate".to_owned(), opt_float(row.delta_rate)));
        entries.push((
            "mean_turn_delta_both_success".to_owned(),
            opt_float(row.mean_turn_delta_both_success),
        ));
    }
    PyJson::Object(entries)
}

/// Build the ordered JSON tree for one family report.
fn family_pyjson(family_report: &FamilyReport) -> PyJson {
    let mut entries: Vec<(String, PyJson)> = family_report
        .rows
        .iter()
        .map(|(policy, row)| (policy.clone(), row_pyjson(row)))
        .collect();
    entries.push((
        "_validity".to_owned(),
        PyJson::Object(vec![(
            "history_needed".to_owned(),
            family_report
                .history_needed
                .map_or(PyJson::Null, PyJson::Bool),
        )]),
    ));
    PyJson::Object(entries)
}

/// Build the ordered top-level report fields used by document writers.
pub(crate) fn report_fields(report: &PairedReport) -> Vec<(String, PyJson)> {
    let mut entries = vec![(
        "reference".to_owned(),
        PyJson::Str(report.inner.reference.clone()),
    )];
    let families: Vec<(String, PyJson)> = report
        .inner
        .families
        .iter()
        .map(|(family, family_report)| (family.clone(), family_pyjson(family_report)))
        .collect();
    entries.push(("families".to_owned(), PyJson::Object(families)));
    if let Some(limit) = &report.inner.num_predict {
        entries.push((
            "num_predict".to_owned(),
            PyJson::from_value(&Value::Number(limit.clone())),
        ));
    }
    entries
}

/// JSON view over a list of family reports.
struct FamiliesView<'a>(&'a [(String, FamilyReport)]);

impl Serialize for FamiliesView<'_> {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (family, report) in self.0 {
            map.serialize_entry(family, &FamilyView(report))?;
        }
        map.end()
    }
}

/// JSON view over one family report.
struct FamilyView<'a>(&'a FamilyReport);

impl Serialize for FamilyView<'_> {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map = serializer.serialize_map(Some(self.0.rows.len() + 1))?;
        for (policy, row) in &self.0.rows {
            map.serialize_entry(policy, &RowView(row))?;
        }
        map.serialize_entry(
            "_validity",
            &ValidityView {
                history_needed: self.0.history_needed,
            },
        )?;
        map.end()
    }
}

/// JSON view over one policy row.
struct RowView<'a>(&'a PolicyRow);

impl Serialize for RowView<'_> {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let row = self.0;
        let reference = row.breaks_vs_ref.is_none();
        let mut map = serializer.serialize_map(Some(if reference { 17 } else { 22 }))?;
        map.serialize_entry("n", &row.n)?;
        map.serialize_entry("success", &row.success)?;
        map.serialize_entry("rate", &row.rate)?;
        map.serialize_entry("wilson95", &row.wilson95)?;
        map.serialize_entry("violations", &row.violations)?;
        map.serialize_entry("parse_errors", &row.parse_errors)?;
        map.serialize_entry("length_stops", &row.length_stops)?;
        map.serialize_entry("empty_stops", &row.empty_stops)?;
        map.serialize_entry("calls", &row.calls)?;
        map.serialize_entry("turns", &row.turns)?;
        map.serialize_entry("checkpoint_chars_mean", &row.checkpoint_chars_mean)?;
        map.serialize_entry("prompt_tokens", &row.prompt_tokens)?;
        map.serialize_entry("output_tokens", &row.output_tokens)?;
        map.serialize_entry("rejected_actions", &row.rejected_actions)?;
        map.serialize_entry("invalid_actions", &row.invalid_actions)?;
        map.serialize_entry("clean_success", &row.clean_success)?;
        map.serialize_entry("clean_rate", &row.clean_rate)?;
        if !reference {
            map.serialize_entry("breaks_vs_ref", &row.breaks_vs_ref)?;
            map.serialize_entry("fixes_vs_ref", &row.fixes_vs_ref)?;
            map.serialize_entry("mcnemar_p", &row.mcnemar_p)?;
            map.serialize_entry("delta_rate", &row.delta_rate)?;
            map.serialize_entry(
                "mean_turn_delta_both_success",
                &row.mean_turn_delta_both_success,
            )?;
        }
        map.end()
    }
}

/// JSON view over the history-validity marker.
#[derive(Serialize)]
struct ValidityView {
    history_needed: Option<bool>,
}

impl Serialize for PairedReport {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let entries = if self.inner.num_predict.is_some() {
            3
        } else {
            2
        };
        let mut map = serializer.serialize_map(Some(entries))?;
        map.serialize_entry("reference", &self.inner.reference)?;
        map.serialize_entry("families", &FamiliesView(&self.inner.families))?;
        if let Some(limit) = &self.inner.num_predict {
            map.serialize_entry("num_predict", limit)?;
        }
        map.end()
    }
}
