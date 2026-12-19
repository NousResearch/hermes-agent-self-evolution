//! Fail-closed selection gate for an evolved target text.

use std::collections::BTreeMap;

use hermes_evolve_stats::permutation::paired_permutation_pvalue_default;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::contract::{DecisionExample, Splits, Suite, assert_disjoint, normalize_request};
use crate::error::{Result, TargetsError};
use crate::policy::Policy;
use crate::search::{Scored, score_text, target_problems};
use crate::util::{collapse_ws, py_float_str, py_format_fixed, py_mean, py_round};

/// Exit code for a deployable improvement.
pub const IMPROVED: i32 = 0;
/// Exit code for a completed run with no deployable improvement.
pub const NO_IMPROVEMENT: i32 = 1;
/// Exit code for an invalid suite or incomplete evaluation.
pub const INVALID: i32 = 2;

/// Outcome document of the selection gate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GateReport {
    /// `improved` or `no_improvement`.
    pub decision: String,
    /// Process exit code matching the decision.
    pub exit_code: i32,
    /// Human-readable rejection reasons.
    #[serde(default)]
    pub reasons: Vec<String>,
    /// Contender selected on validation.
    #[serde(default)]
    pub selected_on_val: String,
    /// Validation means rounded to four decimals.
    #[serde(default)]
    pub val: BTreeMap<String, f64>,
    /// Test means for contenders plus controls when selection reached test.
    #[serde(default)]
    pub test: BTreeMap<String, f64>,
    /// Paired permutation p-value against the baseline.
    #[serde(default = "default_one")]
    pub p_vs_baseline: f64,
    /// Paired permutation p-values against each fixed alternative.
    #[serde(default)]
    pub p_vs_alternatives: BTreeMap<String, f64>,
    /// Number of training examples.
    #[serde(default)]
    pub n_train: usize,
    /// Number of validation examples.
    #[serde(default)]
    pub n_val: usize,
    /// Number of test examples.
    #[serde(default)]
    pub n_test: usize,
    /// Evaluated candidate text.
    #[serde(default)]
    pub evolved_text: String,
}

fn default_one() -> f64 {
    1.0
}

impl GateReport {
    /// Render the report as a JSON object with reference field names.
    pub fn to_dict(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

fn unit_key(example: &DecisionExample) -> (u8, String) {
    if example.group.is_empty() {
        (1, normalize_request(&example.request))
    } else {
        (0, example.group.clone())
    }
}

/// Average scores within independent groups, preserving first-seen ordering.
pub fn group_scores(examples: &[DecisionExample], scores: &[f64]) -> Result<Vec<f64>> {
    if examples.len() != scores.len() {
        let message = if scores.len() < examples.len() {
            "zip() argument 2 is shorter than argument 1"
        } else {
            "zip() argument 2 is longer than argument 1"
        };
        return Err(TargetsError::Contract(message.to_owned()));
    }
    let mut index: BTreeMap<(u8, String), usize> = BTreeMap::new();
    let mut groups: Vec<Vec<f64>> = Vec::new();
    for (example, score) in examples.iter().zip(scores) {
        let key = unit_key(example);
        let slot = if let Some(&slot) = index.get(&key) {
            slot
        } else {
            let slot = groups.len();
            groups.push(Vec::new());
            index.insert(key, slot);
            slot
        };
        groups[slot].push(*score);
    }
    Ok(groups.iter().map(|values| py_mean(values)).collect())
}

/// Select a constant label on train, weighted by rows or independent groups.
pub fn majority_score(splits: &Splits, test_golds: &[String], grouped: bool) -> Result<f64> {
    let mut sizes: BTreeMap<(u8, String), usize> = BTreeMap::new();
    if grouped {
        for example in &splits.train {
            *sizes.entry(unit_key(example)).or_insert(0) += 1;
        }
    }
    let mut counts: BTreeMap<String, BigRational> = BTreeMap::new();
    for example in &splits.train {
        let denominator = if grouped {
            sizes.get(&unit_key(example)).copied().unwrap_or(1)
        } else {
            1
        };
        let weight = BigRational::new(BigInt::from(1_u32), BigInt::from(denominator));
        *counts
            .entry(example.gold.clone())
            .or_insert_with(BigRational::zero) += weight;
    }
    let mut top: Option<(&String, &BigRational)> = None;
    for (label, count) in &counts {
        let replace = match top {
            Some((_, best)) => count > best,
            None => true,
        };
        if replace {
            top = Some((label, count));
        }
    }
    let Some((top_label, _)) = top else {
        return Err(TargetsError::Contract(
            "majority_score requires at least one training example".to_owned(),
        ));
    };
    let scores: Vec<f64> = test_golds
        .iter()
        .map(|gold| if gold == top_label { 1.0 } else { 0.0 })
        .collect();
    let grouped_scores = group_scores(&splits.test, &scores)?;
    Ok(py_mean(&grouped_scores))
}

fn build_contenders(
    report: &mut GateReport,
    suite: &Suite,
    evolved_text: &str,
) -> Vec<(String, String)> {
    let baseline = suite.target.text.clone();
    let mut problems = target_problems(evolved_text, suite);
    if collapse_ws(evolved_text) == collapse_ws(&baseline) {
        problems.push("evolved text equals baseline".to_owned());
    }
    let mut contenders: Vec<(String, String)> = vec![("baseline".to_owned(), baseline)];
    for (name, text) in suite.alternative_entries() {
        contenders.push((format!("alt:{name}"), text.to_owned()));
    }
    if problems.is_empty() {
        contenders.push(("evolved".to_owned(), evolved_text.to_owned()));
    } else {
        for problem in problems {
            report.reasons.push(format!("evolved rejected: {problem}"));
        }
    }
    contenders
}

fn score_arms(
    policy: &dyn Policy,
    suite: &Suite,
    contenders: &[(String, String)],
    examples: &[DecisionExample],
) -> Result<BTreeMap<String, Scored>> {
    let mut arms: BTreeMap<String, Scored> = BTreeMap::new();
    for (name, text) in contenders {
        let scored = score_text(policy, suite, text, examples)?;
        arms.insert(name.clone(), scored);
    }
    for arm in arms.values_mut() {
        arm.scores = group_scores(examples, &arm.scores)?;
    }
    Ok(arms)
}

fn rounded_means(arms: &BTreeMap<String, Scored>) -> BTreeMap<String, f64> {
    arms.iter()
        .map(|(name, arm)| (name.clone(), py_round(arm.mean(), 4)))
        .collect()
}

fn select_on_validation(
    report: &mut GateReport,
    contenders: &[(String, String)],
    val_arms: &BTreeMap<String, Scored>,
) -> String {
    let mut best_name = String::new();
    let mut best_mean = f64::NEG_INFINITY;
    for (name, _) in contenders {
        let mean = val_arms.get(name).map_or(f64::NEG_INFINITY, Scored::mean);
        if best_name.is_empty() || mean > best_mean {
            best_name.clone_from(name);
            best_mean = mean;
        }
    }
    report.selected_on_val.clone_from(&best_name);
    if best_name != "evolved"
        && let Some(evolved_arm) = val_arms.get("evolved")
    {
        report.reasons.push(format!(
            "{best_name} wins or ties on val ({} >= {})",
            py_format_fixed(best_mean, 3),
            py_format_fixed(evolved_arm.mean(), 3)
        ));
    }
    best_name
}

fn insert_test_controls(report: &mut GateReport, splits: &Splits) -> Result<(f64, f64)> {
    let golds: Vec<String> = splits
        .test
        .iter()
        .map(|example| example.gold.clone())
        .collect();
    let majority = majority_score(splits, &golds, false)?;
    let group_majority = majority_score(splits, &golds, true)?;
    report.test.insert("control:majority".to_owned(), majority);
    report
        .test
        .insert("control:group_majority".to_owned(), group_majority);
    Ok((majority, group_majority))
}

fn check_alternatives(
    report: &mut GateReport,
    contenders: &[(String, String)],
    test_arms: &BTreeMap<String, Scored>,
    evolved_arm: &Scored,
    evolved_mean: f64,
) -> Result<()> {
    for (name, _) in contenders {
        if !name.starts_with("alt:") {
            continue;
        }
        let Some(alternative_arm) = test_arms.get(name) else {
            continue;
        };
        let p_value =
            paired_permutation_pvalue_default(&alternative_arm.scores, &evolved_arm.scores)?;
        report.p_vs_alternatives.insert(name.clone(), p_value);
        if evolved_mean <= alternative_arm.mean() {
            report.reasons.push(format!(
                "test: evolved {} does not beat {name} {}",
                py_format_fixed(evolved_mean, 3),
                py_format_fixed(alternative_arm.mean(), 3)
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_controls_and_power(
    report: &mut GateReport,
    evolved_mean: f64,
    baseline_mean: f64,
    majority: f64,
    group_majority: f64,
    group_count: usize,
    alpha: f64,
) {
    if evolved_mean <= majority {
        report
            .reasons
            .push("test: evolved does not beat the majority-label control".to_owned());
    } else if evolved_mean <= group_majority {
        report
            .reasons
            .push("test: evolved does not beat the group-weighted training majority".to_owned());
    }
    if evolved_mean <= baseline_mean {
        report
            .reasons
            .push("test: evolved does not beat baseline".to_owned());
    }
    let minimum_p = if group_count > 1023 {
        0.0
    } else {
        2.0_f64.powi(-i32::try_from(group_count).unwrap_or(1023))
    };
    if minimum_p >= alpha {
        report.reasons.push(format!(
            "underpowered: {group_count} independent test groups cannot reach p < {}",
            py_float_str(alpha)
        ));
    } else if report.p_vs_baseline >= alpha {
        report.reasons.push(format!(
            "test gain not significant (p={} >= {})",
            py_format_fixed(report.p_vs_baseline, 4),
            py_float_str(alpha)
        ));
    }
}

/// Score contenders on validation, freeze a winner, and gate it on test.
pub fn gate(
    suite: &Suite,
    splits: &Splits,
    policy: &dyn Policy,
    evolved_text: &str,
    alpha: f64,
) -> Result<GateReport> {
    if !(alpha > 0.0 && alpha < 1.0) {
        return Err(TargetsError::Contract("alpha must be in (0, 1)".to_owned()));
    }
    assert_disjoint(splits)?;
    let mut report = GateReport {
        decision: "no_improvement".to_owned(),
        exit_code: NO_IMPROVEMENT,
        reasons: Vec::new(),
        selected_on_val: String::new(),
        val: BTreeMap::new(),
        test: BTreeMap::new(),
        p_vs_baseline: 1.0,
        p_vs_alternatives: BTreeMap::new(),
        n_train: splits.train.len(),
        n_val: splits.val.len(),
        n_test: splits.test.len(),
        evolved_text: evolved_text.to_owned(),
    };
    let contenders = build_contenders(&mut report, suite, evolved_text);
    let val_arms = score_arms(policy, suite, &contenders, &splits.val)?;
    report.val = rounded_means(&val_arms);
    let best_name = select_on_validation(&mut report, &contenders, &val_arms);
    if best_name != "evolved" {
        return Ok(report);
    }
    let test_arms = score_arms(policy, suite, &contenders, &splits.test)?;
    report.test = rounded_means(&test_arms);
    let (majority, group_majority) = insert_test_controls(&mut report, splits)?;
    let evolved_arm = test_arms.get("evolved").ok_or_else(|| {
        TargetsError::Contract("evolved arm is missing from test results".to_owned())
    })?;
    let baseline_arm = test_arms.get("baseline").ok_or_else(|| {
        TargetsError::Contract("baseline arm is missing from test results".to_owned())
    })?;
    let evolved_mean = evolved_arm.mean();
    report.p_vs_baseline =
        paired_permutation_pvalue_default(&baseline_arm.scores, &evolved_arm.scores)?;
    check_alternatives(
        &mut report,
        &contenders,
        &test_arms,
        evolved_arm,
        evolved_mean,
    )?;
    check_controls_and_power(
        &mut report,
        evolved_mean,
        baseline_arm.mean(),
        majority,
        group_majority,
        evolved_arm.scores.len(),
        alpha,
    );
    if report.reasons.is_empty() {
        "improved".clone_into(&mut report.decision);
        report.exit_code = IMPROVED;
    }
    Ok(report)
}
