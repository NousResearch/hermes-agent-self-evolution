//! Fail-closed selection gate for an evolved target text.

use std::collections::BTreeMap;

use hermes_evolve_stats::permutation::{PairedPermutationOptions, paired_permutation_pvalue_exact};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::contract::{DecisionExample, Splits, Suite, assert_disjoint, normalize_request};
use crate::error::{Result, TargetsError};
use crate::policy::Policy;
use crate::search::{score_text, target_problems};
use crate::util::{collapse_ws, py_float_str, py_format_fixed, py_round};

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

/// Parse a plain decimal string (`[-]digits[.digits]`) into an exact rational.
fn rational_from_decimal(text: &str) -> Option<BigRational> {
    let (negative, body) = match text.as_bytes().first() {
        Some(b'-') => (true, &text[1..]),
        Some(b'+') => (false, &text[1..]),
        _ => (false, text),
    };
    let (integer_part, fraction_part) = match body.split_once('.') {
        Some((left, right)) => (left, right),
        None => (body, ""),
    };
    if integer_part.is_empty() && fraction_part.is_empty() {
        return None;
    }
    if !integer_part.as_bytes().iter().all(u8::is_ascii_digit)
        || !fraction_part.as_bytes().iter().all(u8::is_ascii_digit)
    {
        return None;
    }
    let mut digits = String::with_capacity(integer_part.len() + fraction_part.len());
    digits.push_str(integer_part);
    digits.push_str(fraction_part);
    let numer: BigInt = digits.parse().ok()?;
    let scale = u32::try_from(fraction_part.len()).ok()?;
    let denominator = BigInt::from(10_u32).pow(scale);
    let value = BigRational::new(numer, denominator);
    Some(if negative { -value } else { value })
}

/// Convert one score to an exact rational, reading the float through its
/// shortest decimal form the way `Fraction(str(score))` does.
fn score_fraction(score: f64) -> Result<BigRational> {
    if !score.is_finite() {
        return Err(TargetsError::Contract(
            "group scores must be finite numbers".to_owned(),
        ));
    }
    rational_from_decimal(&py_float_str(score))
        .ok_or_else(|| TargetsError::Contract("group scores must be finite numbers".to_owned()))
}

/// Exact mean over rational scores; an empty list is zero.
fn rational_mean(values: &[BigRational]) -> BigRational {
    if values.is_empty() {
        return BigRational::zero();
    }
    let mut total = BigRational::zero();
    for value in values {
        total += value;
    }
    total / BigRational::from(BigInt::from(values.len()))
}

/// Round an exact rational to a float for reported summaries only.
fn rational_f64(value: &BigRational) -> f64 {
    value.to_f64().unwrap_or(0.0)
}

/// Average scores within independent groups as exact rationals, preserving
/// first-seen ordering.
pub fn group_scores(examples: &[DecisionExample], scores: &[f64]) -> Result<Vec<BigRational>> {
    if examples.len() != scores.len() {
        let message = if scores.len() < examples.len() {
            "zip() argument 2 is shorter than argument 1"
        } else {
            "zip() argument 2 is longer than argument 1"
        };
        return Err(TargetsError::Contract(message.to_owned()));
    }
    let mut index: BTreeMap<(u8, String), usize> = BTreeMap::new();
    let mut groups: Vec<Vec<BigRational>> = Vec::new();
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
        groups[slot].push(score_fraction(*score)?);
    }
    Ok(groups.iter().map(|values| rational_mean(values)).collect())
}

/// Select a constant label on train, weighting rows or independent groups.
fn majority_mean(splits: &Splits, test_golds: &[String], grouped: bool) -> Result<BigRational> {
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
    Ok(rational_mean(&grouped_scores))
}

/// Select a constant label on train, weighted by rows or independent groups.
pub fn majority_score(splits: &Splits, test_golds: &[String], grouped: bool) -> Result<f64> {
    Ok(rational_f64(&majority_mean(splits, test_golds, grouped)?))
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

/// One contender arm scored over one split with exact rational group averages.
struct Arm {
    /// Exact per-group score averages.
    groups: Vec<BigRational>,
    /// Exact mean of the group averages.
    mean: BigRational,
}

fn score_arms(
    policy: &dyn Policy,
    suite: &Suite,
    contenders: &[(String, String)],
    examples: &[DecisionExample],
) -> Result<BTreeMap<String, Arm>> {
    let mut arms: BTreeMap<String, Arm> = BTreeMap::new();
    for (name, text) in contenders {
        let scored = score_text(policy, suite, text, examples)?;
        let groups = group_scores(examples, &scored.scores)?;
        let mean = rational_mean(&groups);
        arms.insert(name.clone(), Arm { groups, mean });
    }
    Ok(arms)
}

fn rounded_means(arms: &BTreeMap<String, Arm>) -> BTreeMap<String, f64> {
    arms.iter()
        .map(|(name, arm)| (name.clone(), py_round(rational_f64(&arm.mean), 4)))
        .collect()
}

fn select_on_validation(
    report: &mut GateReport,
    contenders: &[(String, String)],
    val_arms: &BTreeMap<String, Arm>,
) -> String {
    let mut best_name = String::new();
    let mut best_mean: Option<BigRational> = None;
    for (name, _) in contenders {
        let Some(mean) = val_arms.get(name).map(|arm| &arm.mean) else {
            continue;
        };
        if best_mean.as_ref().is_none_or(|best| mean > best) {
            best_name.clone_from(name);
            best_mean = Some(mean.clone());
        }
    }
    report.selected_on_val.clone_from(&best_name);
    if best_name != "evolved"
        && let (Some(evolved_arm), Some(best)) = (val_arms.get("evolved"), best_mean.as_ref())
    {
        report.reasons.push(format!(
            "{best_name} wins or ties on val ({} >= {})",
            py_format_fixed(rational_f64(best), 3),
            py_format_fixed(rational_f64(&evolved_arm.mean), 3)
        ));
    }
    best_name
}

fn insert_test_controls(
    report: &mut GateReport,
    splits: &Splits,
) -> Result<(BigRational, BigRational)> {
    let golds: Vec<String> = splits
        .test
        .iter()
        .map(|example| example.gold.clone())
        .collect();
    let majority = majority_mean(splits, &golds, false)?;
    let group_majority = majority_mean(splits, &golds, true)?;
    report
        .test
        .insert("control:majority".to_owned(), rational_f64(&majority));
    report.test.insert(
        "control:group_majority".to_owned(),
        rational_f64(&group_majority),
    );
    Ok((majority, group_majority))
}

fn check_alternatives(
    report: &mut GateReport,
    contenders: &[(String, String)],
    test_arms: &BTreeMap<String, Arm>,
    evolved_arm: &Arm,
) -> Result<()> {
    for (name, _) in contenders {
        if !name.starts_with("alt:") {
            continue;
        }
        let Some(alternative_arm) = test_arms.get(name) else {
            continue;
        };
        let p_value = paired_permutation_pvalue_exact(
            &alternative_arm.groups,
            &evolved_arm.groups,
            PairedPermutationOptions::default(),
        )?;
        report.p_vs_alternatives.insert(name.clone(), p_value);
        if evolved_arm.mean <= alternative_arm.mean {
            report.reasons.push(format!(
                "test: evolved {} does not beat {name} {}",
                py_format_fixed(rational_f64(&evolved_arm.mean), 3),
                py_format_fixed(rational_f64(&alternative_arm.mean), 3)
            ));
        }
    }
    Ok(())
}

fn check_controls_and_power(
    report: &mut GateReport,
    evolved_arm: &Arm,
    baseline_mean: &BigRational,
    majority: &BigRational,
    group_majority: &BigRational,
    alpha: f64,
) {
    if evolved_arm.mean <= *majority {
        report
            .reasons
            .push("test: evolved does not beat the majority-label control".to_owned());
    } else if evolved_arm.mean <= *group_majority {
        report
            .reasons
            .push("test: evolved does not beat the group-weighted training majority".to_owned());
    }
    if evolved_arm.mean <= *baseline_mean {
        report
            .reasons
            .push("test: evolved does not beat baseline".to_owned());
    }
    let group_count = evolved_arm.groups.len();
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
    report.p_vs_baseline = paired_permutation_pvalue_exact(
        &baseline_arm.groups,
        &evolved_arm.groups,
        PairedPermutationOptions::default(),
    )?;
    check_alternatives(&mut report, &contenders, &test_arms, evolved_arm)?;
    check_controls_and_power(
        &mut report,
        evolved_arm,
        &baseline_arm.mean,
        &majority,
        &group_majority,
        alpha,
    );
    if report.reasons.is_empty() {
        "improved".clone_into(&mut report.decision);
        report.exit_code = IMPROVED;
    }
    Ok(report)
}
