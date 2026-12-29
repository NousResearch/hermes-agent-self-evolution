//! Fail-closed selection gate for an evolved target text.

use std::collections::{BTreeMap, BTreeSet};

use hermes_evolve_stats::permutation::{PairedPermutationOptions, paired_permutation_pvalue_exact};
use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::contract::{
    DecisionExample, Splits, Suite, assert_disjoint, complete_scenarios, normalize_request,
    same_example_multiset, validate_variants,
};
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

/// Complete-scenario evidence collected when variants are declared.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CompleteReport {
    /// Conditions every scenario covers.
    pub required_variants: Vec<String>,
    /// Validation complete-scenario shares.
    #[serde(default)]
    pub val: BTreeMap<String, f64>,
    /// Test complete-scenario shares when test evaluation was reached.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub test: BTreeMap<String, f64>,
    /// Paired sign-flip p-value for the complete-scenario gain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_vs_baseline: Option<f64>,
    /// Number of test scenarios.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_test_scenarios: Option<usize>,
    /// Scenarios completed before the change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_before: Option<usize>,
    /// Scenarios completed after the change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_after: Option<usize>,
    /// Test scenarios gained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gained: Option<Vec<String>>,
    /// Test scenarios lost.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lost: Option<Vec<String>>,
}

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
    /// Complete-scenario evidence; absent unless variants were declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub complete: Option<CompleteReport>,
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

/// Count exact sign-flip tails for bounded panels of paired scenario means.
pub fn mean_tail(before: &[BigRational], after: &[BigRational]) -> Result<f64> {
    if before.len() != after.len() {
        return Err(TargetsError::Contract(
            "baseline and evolved must be the same length".to_owned(),
        ));
    }
    let mut changes = Vec::new();
    for (previous, current) in before.iter().zip(after) {
        let change = current - previous;
        if !change.is_zero() {
            changes.push(change);
        }
    }
    if changes.len() > 1 && changes.len() <= 512 {
        let mut counts: BTreeMap<BigRational, usize> = BTreeMap::new();
        for change in &changes {
            *counts.entry(change.abs()).or_insert(0) += 1;
        }
        if counts.len() == 2 {
            let mut magnitudes = counts.keys();
            let (Some(small), Some(large)) = (magnitudes.next(), magnitudes.next()) else {
                return fallback_mean_tail(before, after);
            };
            let doubled = small.clone() * BigRational::from_integer(BigInt::from(2_u32));
            if large == &doubled {
                let observed: usize = changes
                    .iter()
                    .filter(|change| change.is_positive())
                    .map(|change| usize::from(change.abs() != *small) + 1)
                    .sum();
                let partial = counts.get(small).copied().unwrap_or(0);
                let full = counts.get(large).copied().unwrap_or(0);
                return two_condition_tail(partial, full, observed);
            }
        }
        if changes.len() > 16 && counts.len() > 1 {
            let mut scale = BigInt::one();
            for change in &changes {
                scale = scale.lcm(change.denom());
            }
            let mut integers = Vec::with_capacity(changes.len());
            for change in &changes {
                let scaled = &scale / change.denom();
                integers.push(change.numer().clone() * scaled);
            }
            let mut unit = BigInt::zero();
            for integer in &integers {
                unit = unit.gcd(integer);
            }
            if !unit.is_zero() {
                let weights: Vec<BigInt> = integers
                    .iter()
                    .map(|integer| integer.clone() / &unit)
                    .collect();
                let losses: BigInt = weights
                    .iter()
                    .filter(|weight| weight.is_negative())
                    .map(num_traits::Signed::abs)
                    .sum();
                let wins: BigInt = weights
                    .iter()
                    .filter(|weight| weight.is_positive())
                    .cloned()
                    .sum();
                let budget = losses.clone().min(wins.clone()) * BigInt::from(weights.len());
                if wins.is_positive() && losses.is_positive() && budget <= BigInt::from(100_000_u32)
                {
                    let limit_value = losses.clone().min(wins.clone() - BigInt::one());
                    if let Some(limit) = limit_value.to_usize() {
                        let mut ways = vec![BigInt::zero(); limit.saturating_add(1)];
                        if let Some(first) = ways.first_mut() {
                            *first = BigInt::one();
                        }
                        for weight in &weights {
                            let Some(cost) = weight.abs().to_usize() else {
                                continue;
                            };
                            if cost == 0 || cost > limit {
                                continue;
                            }
                            for target in (cost..=limit).rev() {
                                let Some(source) = ways.get(target - cost).cloned() else {
                                    continue;
                                };
                                if let Some(slot) = ways.get_mut(target) {
                                    *slot += source;
                                }
                            }
                        }
                        let hits: BigInt = ways.into_iter().sum();
                        let total = BigInt::one() << weights.len();
                        let numerator = if wins <= losses {
                            total.clone() - hits
                        } else {
                            hits
                        };
                        return Ok(BigRational::new(numerator, total).to_f64().unwrap_or(0.0));
                    }
                }
            }
        }
    }
    fallback_mean_tail(before, after)
}

fn fallback_mean_tail(before: &[BigRational], after: &[BigRational]) -> Result<f64> {
    Ok(paired_permutation_pvalue_exact(
        before,
        after,
        PairedPermutationOptions::default(),
    )?)
}

/// Exact `P(X + 2Y >= observed)` for independent fair binomial counts.
pub fn two_condition_tail(partial: usize, full: usize, observed_wins: usize) -> Result<f64> {
    let total_changes = partial
        .checked_add(full)
        .filter(|total| *total <= 512)
        .ok_or_else(|| {
            TargetsError::Contract(
                "two_condition_tail supports at most 512 changed units".to_owned(),
            )
        })?;
    let mut tails = Vec::with_capacity(partial.saturating_add(2));
    tails.push(BigInt::one() << partial);
    let mut term = BigInt::one();
    for k in 0..=partial {
        let last = tails.last().cloned().unwrap_or_else(BigInt::zero);
        tails.push(last - term.clone());
        let numerator = term.clone() * BigInt::from(partial - k);
        term = numerator / BigInt::from(k + 1);
    }
    let mut hits = BigInt::zero();
    term = BigInt::one();
    for y in 0..=full {
        let needed = partial
            .saturating_add(1)
            .min(observed_wins.saturating_sub(y.saturating_mul(2)));
        let tail = tails.get(needed).cloned().unwrap_or_else(BigInt::zero);
        hits += term.clone() * tail;
        let numerator = term.clone() * BigInt::from(full - y);
        term = numerator / BigInt::from(y + 1);
    }
    let total = BigInt::one() << total_changes;
    Ok(BigRational::new(hits, total).to_f64().unwrap_or(0.0))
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

/// Complete share as an exact rational in `[0, 1]`.
fn complete_share(done: &BTreeMap<String, bool>) -> BigRational {
    if done.is_empty() {
        return BigRational::zero();
    }
    let completed = BigInt::from(done.values().filter(|value| **value).count());
    BigRational::new(completed, BigInt::from(done.len()))
}

/// Test scenarios completed by the constant label with the most complete training scenarios.
fn complete_majority(splits: &Splits) -> Result<BTreeMap<String, bool>> {
    let labels: BTreeSet<&str> = splits
        .train
        .iter()
        .map(|example| example.gold.as_str())
        .collect();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for label in labels {
        let scores: Vec<f64> = splits
            .train
            .iter()
            .map(|example| if example.gold == label { 1.0 } else { 0.0 })
            .collect();
        let done = complete_scenarios(&splits.train, &scores)?;
        counts.insert(label, done.values().filter(|value| **value).count());
    }
    let Some((top, _)) =
        counts
            .iter()
            .max_by(|(left_label, left_count), (right_label, right_count)| {
                left_count
                    .cmp(right_count)
                    .then_with(|| right_label.cmp(left_label))
            })
    else {
        return Err(TargetsError::Contract(
            "complete majority requires at least one training example".to_owned(),
        ));
    };
    let scores: Vec<f64> = splits
        .test
        .iter()
        .map(|example| if example.gold == *top { 1.0 } else { 0.0 })
        .collect();
    complete_scenarios(&splits.test, &scores)
}

fn compare_complete(
    report: &mut GateReport,
    splits: &Splits,
    done: &[(String, BTreeMap<String, bool>)],
    alpha: f64,
) -> Result<()> {
    let baseline = done
        .iter()
        .find(|(name, _)| name == "baseline")
        .map(|(_, values)| values)
        .ok_or_else(|| TargetsError::Contract("baseline arm is missing".to_owned()))?;
    let evolved = done
        .iter()
        .find(|(name, _)| name == "evolved")
        .map(|(_, values)| values)
        .ok_or_else(|| TargetsError::Contract("evolved arm is missing".to_owned()))?;
    let control = complete_majority(splits)?;
    let baseline_scores: Vec<BigRational> = baseline
        .values()
        .map(|value| BigRational::from_integer(BigInt::from(u8::from(*value))))
        .collect();
    let evolved_scores: Vec<BigRational> = evolved
        .values()
        .map(|value| BigRational::from_integer(BigInt::from(u8::from(*value))))
        .collect();
    let p_value = paired_permutation_pvalue_exact(
        &baseline_scores,
        &evolved_scores,
        PairedPermutationOptions::default(),
    )?;
    let evolved_share = complete_share(evolved);
    let mut test: BTreeMap<String, f64> = BTreeMap::new();
    for (name, values) in done {
        test.insert(
            name.clone(),
            py_round(rational_f64(&complete_share(values)), 4),
        );
    }
    test.insert(
        "control:complete_majority".to_owned(),
        py_round(rational_f64(&complete_share(&control)), 4),
    );
    let gained: Vec<String> = evolved
        .iter()
        .filter(|(name, value)| **value && !baseline.get(name.as_str()).copied().unwrap_or(false))
        .map(|(name, _)| name.as_str().to_owned())
        .collect();
    let lost: Vec<String> = evolved
        .iter()
        .filter(|(name, value)| !**value && baseline.get(name.as_str()).copied().unwrap_or(false))
        .map(|(name, _)| name.as_str().to_owned())
        .collect();
    if let Some(complete) = report.complete.as_mut() {
        complete.test = test;
        complete.p_vs_baseline = Some(p_value);
        complete.n_test_scenarios = Some(evolved.len());
        complete.n_before = Some(baseline.values().filter(|value| **value).count());
        complete.n_after = Some(evolved.values().filter(|value| **value).count());
        complete.gained = Some(gained);
        complete.lost = Some(lost);
    }
    for (name, values) in done {
        if name != "evolved" && evolved_share <= complete_share(values) {
            report.reasons.push(format!(
                "test: evolved does not complete more scenarios than {name}"
            ));
        }
    }
    if evolved_share <= complete_share(&control) {
        report.reasons.push(
            "test: evolved does not complete more scenarios than control:complete_majority"
                .to_owned(),
        );
    }
    if p_value >= alpha {
        report.reasons.push(format!(
            "test complete-scenario gain not significant (p={} >= {})",
            py_format_fixed(p_value, 4),
            py_float_str(alpha)
        ));
    }
    Ok(())
}

/// One contender arm scored over one split with exact rational group averages.
struct Arm {
    /// Raw per-example exact-match scores.
    raw_scores: Vec<f64>,
    /// Exact per-group score averages.
    groups: Vec<BigRational>,
    /// Exact mean of the group averages.
    mean: BigRational,
}

fn score_arm(
    policy: &dyn Policy,
    suite: &Suite,
    text: &str,
    examples: &[DecisionExample],
) -> Result<Arm> {
    let scored = score_text(policy, suite, text, examples)?;
    let groups = group_scores(examples, &scored.scores)?;
    let mean = rational_mean(&groups);
    Ok(Arm {
        raw_scores: scored.scores,
        groups,
        mean,
    })
}

fn score_arms(
    policy: &dyn Policy,
    suite: &Suite,
    contenders: &[(String, String)],
    examples: &[DecisionExample],
) -> Result<BTreeMap<String, Arm>> {
    let mut arms: BTreeMap<String, Arm> = BTreeMap::new();
    for (name, text) in contenders {
        arms.insert(name.clone(), score_arm(policy, suite, text, examples)?);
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
        let p_value = mean_tail(&alternative_arm.groups, &evolved_arm.groups)?;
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
    gate_internal(suite, splits, policy, evolved_text, alpha, None)
}

/// Gate with one final candidate choice after alternatives have been scored.
///
/// The repick callback only names a text: whatever it returns is
/// constraint-checked and scored here like any other contender, so outdated
/// search scores can cost a promotion but never supply evidence. Every arm
/// (baseline, alternatives, and the evolved text) is therefore scored fresh
/// on validation inside this gate, mirroring the reference implementation.
pub fn gate_with_repick<F>(
    suite: &Suite,
    splits: &Splits,
    policy: &dyn Policy,
    evolved_text: &str,
    alpha: f64,
    repick: F,
) -> Result<GateReport>
where
    F: FnMut(&[Vec<f64>]) -> Result<String>,
{
    let mut repick = repick;
    let callback: Repick<'_> = &mut repick;
    gate_internal(suite, splits, policy, evolved_text, alpha, Some(callback))
}

fn populate_val_complete(
    report: &mut GateReport,
    required: &[String],
    contenders: &[(String, String)],
    val_arms: &BTreeMap<String, Arm>,
    val_examples: &[DecisionExample],
) -> Result<Vec<(String, BTreeMap<String, bool>)>> {
    let mut ordered = Vec::new();
    for (name, _) in contenders {
        let Some(arm) = val_arms.get(name) else {
            continue;
        };
        ordered.push((
            name.clone(),
            complete_scenarios(val_examples, &arm.raw_scores)?,
        ));
    }
    let val = ordered
        .iter()
        .map(|(name, done)| {
            (
                name.clone(),
                py_round(rational_f64(&complete_share(done)), 4),
            )
        })
        .collect();
    report.complete = Some(CompleteReport {
        required_variants: required.to_vec(),
        val,
        ..CompleteReport::default()
    });
    Ok(ordered)
}

fn check_val_complete_evolved(
    report: &mut GateReport,
    ordered: &[(String, BTreeMap<String, bool>)],
) -> Result<()> {
    let evolved = ordered
        .iter()
        .find(|(name, _)| name == "evolved")
        .map(|(_, done)| done)
        .ok_or_else(|| TargetsError::Contract("evolved arm is missing".to_owned()))?;
    let evolved_share = complete_share(evolved);
    for (name, done) in ordered {
        if name != "evolved" && evolved_share <= complete_share(done) {
            report.reasons.push(format!(
                "val: evolved does not complete more scenarios than {name}"
            ));
        }
    }
    Ok(())
}

type Repick<'a> = &'a mut dyn FnMut(&[Vec<f64>]) -> Result<String>;

fn gate_internal(
    suite: &Suite,
    splits: &Splits,
    policy: &dyn Policy,
    evolved_text: &str,
    alpha: f64,
    mut repick: Option<Repick<'_>>,
) -> Result<GateReport> {
    if !(alpha > 0.0 && alpha < 1.0) {
        return Err(TargetsError::Contract("alpha must be in (0, 1)".to_owned()));
    }
    assert_disjoint(splits)?;
    if let Some(required) = suite.required_variants.as_deref() {
        let rows: Vec<DecisionExample> = splits
            .train
            .iter()
            .chain(&splits.val)
            .chain(&splits.test)
            .cloned()
            .collect();
        validate_variants(Some(required), &rows)?;
        if !same_example_multiset(&rows, &suite.examples) {
            return Err(TargetsError::Contract(
                "split rows must match the declared suite examples exactly".to_owned(),
            ));
        }
    }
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
        complete: None,
    };
    let mut evolved_text = evolved_text.to_owned();
    let mut contenders: Vec<(String, String)> =
        vec![("baseline".to_owned(), suite.target.text.clone())];
    for (name, text) in suite.alternative_entries() {
        contenders.push((format!("alt:{name}"), text.to_owned()));
    }
    let mut val_arms = score_arms(policy, suite, &contenders, &splits.val)?;
    if let Some(callback) = repick.as_mut() {
        let rivals: Vec<Vec<f64>> = suite
            .alternative_entries()
            .into_iter()
            .filter_map(|(name, _)| {
                val_arms
                    .get(&format!("alt:{name}"))
                    .map(|arm| arm.raw_scores.clone())
            })
            .collect();
        evolved_text = callback(&rivals)?;
        report.evolved_text.clone_from(&evolved_text);
    }
    let mut problems = target_problems(&evolved_text, suite);
    if collapse_ws(&evolved_text) == collapse_ws(&suite.target.text) {
        problems.push("evolved text equals baseline".to_owned());
    }
    if problems.is_empty() {
        let evolved_for_arm = evolved_text.clone();
        contenders.push(("evolved".to_owned(), evolved_text));
        let evolved_arm = score_arm(policy, suite, &evolved_for_arm, &splits.val)?;
        val_arms.insert("evolved".to_owned(), evolved_arm);
    } else {
        for problem in problems {
            report.reasons.push(format!("evolved rejected: {problem}"));
        }
    }
    let val_done = if let Some(required) = suite.required_variants.as_deref() {
        Some(populate_val_complete(
            &mut report,
            required,
            &contenders,
            &val_arms,
            &splits.val,
        )?)
    } else {
        None
    };
    report.val = rounded_means(&val_arms);
    let best_name = select_on_validation(&mut report, &contenders, &val_arms);
    if best_name != "evolved" {
        return Ok(report);
    }
    if let Some(ordered) = &val_done {
        check_val_complete_evolved(&mut report, ordered)?;
        if !report.reasons.is_empty() {
            return Ok(report);
        }
    }

    let test_arms = score_arms(policy, suite, &contenders, &splits.test)?;
    if report.complete.is_some() {
        let mut done = Vec::new();
        for (name, _) in &contenders {
            let Some(arm) = test_arms.get(name) else {
                continue;
            };
            done.push((
                name.clone(),
                complete_scenarios(&splits.test, &arm.raw_scores)?,
            ));
        }
        compare_complete(&mut report, splits, &done, alpha)?;
    }
    report.test = rounded_means(&test_arms);
    let (majority, group_majority) = insert_test_controls(&mut report, splits)?;
    let evolved_arm = test_arms.get("evolved").ok_or_else(|| {
        TargetsError::Contract("evolved arm is missing from test results".to_owned())
    })?;
    let baseline_arm = test_arms.get("baseline").ok_or_else(|| {
        TargetsError::Contract("baseline arm is missing from test results".to_owned())
    })?;
    report.p_vs_baseline = mean_tail(&baseline_arm.groups, &evolved_arm.groups)?;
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
