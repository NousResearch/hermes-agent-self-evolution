//! Opt-in protected-holdout audits for existing paired scores.
//!
//! The audit compares individual protected rows and never requests another
//! model call, redraws a score, or changes the paired significance test.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use hermes_evolve_core::digest::{canonical_json_value, sha256_str};
use hermes_evolve_dataset::types::{DatasetSplit, EvalExample};
use hermes_evolve_gates::Fraction;
use serde_json::{Map, Value};

use crate::dataset::HoldoutUnit;
use crate::{PipelineError, Result};

/// Outcome of a protected-holdout audit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProtectedVerdict {
    /// Every required baseline-passing unit is covered and no protected row regressed.
    Passed,
    /// At least one baseline-passing protected row fails after the edit.
    Regression,
    /// Too few independent baseline-passing units exist in a protected category.
    InsufficientCoverage,
    /// Planning found enough raw units, but paired scores have not been evaluated.
    NotEvaluated,
}

impl ProtectedVerdict {
    /// Exact audit string used by the reference metrics document.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::Regression => "regression",
            Self::InsufficientCoverage => "insufficient_coverage",
            Self::NotEvaluated => "not_evaluated",
        }
    }
}

impl fmt::Display for ProtectedVerdict {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Protected categories and their row-level passing rule.
#[derive(Clone, Debug)]
pub struct ProtectedRule {
    categories: Vec<String>,
    pass_threshold: f64,
    min_units: usize,
    exact_threshold: Fraction,
}

impl ProtectedRule {
    /// Build a rule, returning `None` only when no protection was requested.
    ///
    /// Category names are trimmed. A partial rule, blank or duplicate name,
    /// non-finite or out-of-range threshold, and zero minimum are rejected.
    pub fn build(
        categories: &[String],
        pass_threshold: Option<f64>,
        min_units: Option<usize>,
    ) -> Result<Option<Self>> {
        if categories.is_empty() && pass_threshold.is_none() && min_units.is_none() {
            return Ok(None);
        }
        let (pass_threshold, min_units) = match (pass_threshold, min_units) {
            (Some(threshold), Some(minimum)) if !categories.is_empty() => (threshold, minimum),
            _ => {
                return Err(PipelineError::Value(
                    "Protected rows need --protect-category, --protect-pass-threshold and \
                     --protect-min-units together"
                        .to_owned(),
                ));
            }
        };

        let mut names = Vec::with_capacity(categories.len());
        let mut seen = BTreeSet::new();
        for category in categories {
            let name = category.trim();
            if name.is_empty() {
                return Err(PipelineError::Value(
                    "--protect-category must be a nonblank name".to_owned(),
                ));
            }
            if !seen.insert(name) {
                return Err(PipelineError::Value(
                    "--protect-category names must be unique".to_owned(),
                ));
            }
            names.push(name.to_owned());
        }
        if !pass_threshold.is_finite() || pass_threshold <= 0.0 || pass_threshold > 1.0 {
            return Err(PipelineError::Value(
                "--protect-pass-threshold must be above 0 and at most 1".to_owned(),
            ));
        }
        if min_units < 1 {
            return Err(PipelineError::Value(
                "--protect-min-units must be a positive integer".to_owned(),
            ));
        }
        let exact_threshold = Fraction::from_f64(pass_threshold)
            .map_err(|error| PipelineError::Value(error.to_string()))?;
        Ok(Some(Self {
            categories: names,
            pass_threshold,
            min_units,
            exact_threshold,
        }))
    }

    /// Trimmed protected category names in configuration order.
    pub fn categories(&self) -> &[String] {
        &self.categories
    }

    /// Reporting form of the row pass threshold.
    pub const fn pass_threshold(&self) -> f64 {
        self.pass_threshold
    }

    /// Minimum independent baseline-passing units required in every category.
    pub const fn min_units(&self) -> usize {
        self.min_units
    }

    /// Audit raw holdout coverage before any paired scores are produced.
    pub fn plan(&self, dataset: &DatasetSplit, units: &[HoldoutUnit]) -> Result<ProtectedReport> {
        if dataset.holdout.len() != units.len() {
            return Err(PipelineError::Value(
                "holdout rows and units must have the same length".to_owned(),
            ));
        }
        let mut totals = self.empty_totals();
        for (row, unit) in dataset.holdout.iter().zip(units) {
            if let Some(total) = totals.get_mut(&row.category) {
                total.rows += 1;
                total.units.insert(unit.clone());
            }
        }
        let short = totals
            .values()
            .any(|total| total.units.len() < self.min_units);
        let verdict = if short {
            ProtectedVerdict::InsufficientCoverage
        } else {
            ProtectedVerdict::NotEvaluated
        };
        let mut metrics = self.base_metrics(dataset, verdict)?;
        let categories = totals
            .iter()
            .map(|(name, total)| (name.clone(), total.plan_value()))
            .collect::<Map<String, Value>>();
        metrics.insert("categories".to_owned(), Value::Object(categories));
        Ok(ProtectedReport { verdict, metrics })
    }

    /// Compare protected rows using the exact scores used by the paired test.
    ///
    /// Only baseline-passing rows establish coverage. Any such row that fails
    /// in the evolved arm causes a regression, even when another category lacks
    /// sufficient coverage.
    pub fn evaluate(
        &self,
        dataset: &DatasetSplit,
        units: &[HoldoutUnit],
        baseline_scores: &[Fraction],
        evolved_scores: &[Fraction],
    ) -> Result<ProtectedReport> {
        if dataset.holdout.len() != units.len()
            || dataset.holdout.len() != baseline_scores.len()
            || dataset.holdout.len() != evolved_scores.len()
        {
            return Err(PipelineError::Value(
                "holdout rows, units, baseline scores, and evolved scores must have the same length"
                    .to_owned(),
            ));
        }

        let mut totals = self.empty_totals();
        let mut audit_rows = Vec::new();
        for (case, (((row, unit), baseline), evolved)) in dataset
            .holdout
            .iter()
            .zip(units)
            .zip(baseline_scores)
            .zip(evolved_scores)
            .enumerate()
        {
            let Some(total) = totals.get_mut(&row.category) else {
                continue;
            };
            let baseline_passed = baseline >= &self.exact_threshold;
            let evolved_passed = evolved >= &self.exact_threshold;
            total.rows += 1;
            total.units.insert(unit.clone());
            if baseline_passed {
                total.baseline_passing_units.insert(unit.clone());
                total.baseline_passing_rows += 1;
                if !evolved_passed {
                    total.regressed_rows += 1;
                }
            }
            let mut audit = Map::new();
            audit.insert("ref".to_owned(), Value::String(row_ref(row)?));
            audit.insert("case".to_owned(), Value::from(case.saturating_add(1)));
            audit.insert("category".to_owned(), Value::String(row.category.clone()));
            audit.insert("baseline_passed".to_owned(), Value::Bool(baseline_passed));
            audit.insert("evolved_passed".to_owned(), Value::Bool(evolved_passed));
            audit_rows.push(Value::Object(audit));
        }

        let regressed = totals.values().any(|total| total.regressed_rows > 0);
        let covered = totals
            .values()
            .all(|total| total.baseline_passing_units.len() >= self.min_units);
        let verdict = if regressed {
            ProtectedVerdict::Regression
        } else if !covered {
            ProtectedVerdict::InsufficientCoverage
        } else {
            ProtectedVerdict::Passed
        };
        let mut metrics = self.base_metrics(dataset, verdict)?;
        let categories = totals
            .iter()
            .map(|(name, total)| (name.clone(), total.evaluation_value(self.min_units)))
            .collect::<Map<String, Value>>();
        metrics.insert("categories".to_owned(), Value::Object(categories));
        metrics.insert("rows".to_owned(), Value::Array(audit_rows));
        Ok(ProtectedReport { verdict, metrics })
    }

    fn empty_totals(&self) -> BTreeMap<String, CategoryTotals> {
        self.categories
            .iter()
            .map(|name| (name.clone(), CategoryTotals::default()))
            .collect()
    }

    fn base_metrics(
        &self,
        dataset: &DatasetSplit,
        verdict: ProtectedVerdict,
    ) -> Result<Map<String, Value>> {
        let threshold = serde_json::Number::from_f64(self.pass_threshold)
            .map(Value::Number)
            .ok_or_else(|| {
                PipelineError::Value("protected pass threshold must be finite".to_owned())
            })?;
        let mut metrics = Map::new();
        metrics.insert(
            "verdict".to_owned(),
            Value::String(verdict.as_str().to_owned()),
        );
        metrics.insert("pass_threshold".to_owned(), threshold);
        metrics.insert("min_units".to_owned(), Value::from(self.min_units));
        metrics.insert(
            "dataset_digest".to_owned(),
            Value::String(dataset_digest(dataset)?),
        );
        Ok(metrics)
    }
}

/// One protected-holdout metrics object and its machine-readable verdict.
#[derive(Clone, Debug, PartialEq)]
pub struct ProtectedReport {
    /// Verdict duplicated by the exact `verdict` string in `metrics`.
    pub verdict: ProtectedVerdict,
    /// Complete object suitable for insertion under `protected_holdout`.
    pub metrics: Map<String, Value>,
}

impl ProtectedReport {
    /// Clone the complete metrics object as a JSON value.
    pub fn to_value(&self) -> Value {
        Value::Object(self.metrics.clone())
    }

    /// Consume the report and return its complete metrics object.
    pub fn into_value(self) -> Value {
        Value::Object(self.metrics)
    }
}

#[derive(Default)]
struct CategoryTotals {
    rows: usize,
    units: BTreeSet<HoldoutUnit>,
    baseline_passing_rows: usize,
    baseline_passing_units: BTreeSet<HoldoutUnit>,
    regressed_rows: usize,
}

impl CategoryTotals {
    fn plan_value(&self) -> Value {
        let mut audit = Map::new();
        audit.insert("rows".to_owned(), Value::from(self.rows));
        audit.insert("units".to_owned(), Value::from(self.units.len()));
        Value::Object(audit)
    }

    fn evaluation_value(&self, min_units: usize) -> Value {
        let mut audit = Map::new();
        audit.insert("rows".to_owned(), Value::from(self.rows));
        audit.insert("units".to_owned(), Value::from(self.units.len()));
        audit.insert(
            "baseline_passing_rows".to_owned(),
            Value::from(self.baseline_passing_rows),
        );
        audit.insert(
            "baseline_passing_units".to_owned(),
            Value::from(self.baseline_passing_units.len()),
        );
        audit.insert(
            "regressed_rows".to_owned(),
            Value::from(self.regressed_rows),
        );
        audit.insert(
            "covered".to_owned(),
            Value::Bool(self.baseline_passing_units.len() >= min_units),
        );
        Value::Object(audit)
    }
}

/// Hash a row's complete public content except its inferred `group` label.
///
/// Optional empty `group`, `case_id`, and `skill` fields follow `EvalExample`'s
/// Python-compatible serialization and are omitted before hashing.
pub fn row_ref(example: &EvalExample) -> Result<String> {
    let value = example_value(example)?;
    let Value::Object(mut object) = value else {
        return Err(PipelineError::Value(
            "evaluation example did not encode as a JSON object".to_owned(),
        ));
    };
    object.remove("group");
    digest_value(&Value::Object(object))
}

/// Hash every row and retained field in train, validation, and holdout splits.
pub fn dataset_digest(dataset: &DatasetSplit) -> Result<String> {
    let mut value = Map::new();
    value.insert("train".to_owned(), examples_value(&dataset.train)?);
    value.insert("val".to_owned(), examples_value(&dataset.val)?);
    value.insert("holdout".to_owned(), examples_value(&dataset.holdout)?);
    digest_value(&Value::Object(value))
}

fn examples_value(examples: &[EvalExample]) -> Result<Value> {
    examples
        .iter()
        .map(example_value)
        .collect::<Result<Vec<_>>>()
        .map(Value::Array)
}

fn example_value(example: &EvalExample) -> Result<Value> {
    serde_json::to_value(example).map_err(|error| PipelineError::Value(error.to_string()))
}

fn digest_value(value: &Value) -> Result<String> {
    let canonical =
        canonical_json_value(value).map_err(|error| PipelineError::Value(error.to_string()))?;
    let digest = sha256_str(&canonical);
    Ok(format!("sha256:{digest}"))
}
