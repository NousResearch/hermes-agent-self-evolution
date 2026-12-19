//! Confirm a frozen performance candidate on independent workload clusters.
//!
//! Lower is better: this tests a typical-cluster speedup, not a fleet mean.
//! Plans are commitment-pinned with a digest over the canonical compact
//! JSON encoding of their specification, and every decision fails closed on
//! missing, unmatched or inequivalent evidence.

use std::collections::HashSet;
use std::fmt::Write as _;

use hermes_evolve_core::digest::sha256_hex;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use serde::{Deserialize, Serialize};
use serde_json::{Number, Value};

use crate::error::{Result, StatsError};
use crate::numeric::{number_to_rational, repr_f64};

/// Spending rule used to adjust the significance level per look.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Spending {
    /// Bonferroni-adjusted per-look significance (default).
    #[default]
    Bonferroni,
    /// Exact boundary crossing probabilities.
    Exact,
}

/// Validated request for a confirmation plan.
#[derive(Clone, Debug)]
pub struct PlanInput {
    /// (case ID, cluster ID) pairs in scheduled acquisition order.
    pub cases: Vec<(String, String)>,
    /// Label of the baseline revision.
    pub baseline: String,
    /// Label of the candidate revision (must differ from the baseline).
    pub candidate: String,
    /// Label of the measurement environment.
    pub environment: String,
    /// Label of the measured metric.
    pub metric: String,
    /// Required minimum speedup as a number of at least one.
    pub minimum: Number,
    /// Number of comparisons in the family (at least one).
    pub family: u64,
    /// Cumulative cluster counts at each scheduled look.
    pub looks: Vec<u64>,
    /// Spending rule for the schedule.
    pub spending: Spending,
    /// Names of the equivalence checks required from every pair; `None`
    /// leaves the checks unspecified.
    pub checks: Option<Vec<String>>,
}

/// A commitment-pinned acquisition plan for a confirmation run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GatePlan {
    /// (case ID, cluster ID) pairs in scheduled acquisition order.
    pub cases: Vec<(String, String)>,
    /// Label of the baseline revision.
    pub baseline: String,
    /// Label of the candidate revision.
    pub candidate: String,
    /// Label of the measurement environment.
    pub environment: String,
    /// Label of the measured metric.
    pub metric: String,
    /// Required minimum speedup.
    pub minimum: Number,
    /// Number of comparisons in the family.
    pub family: u64,
    /// Cumulative cluster counts at each scheduled look.
    pub looks: Vec<u64>,
    /// Names of the required equivalence checks, when specified.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checks: Option<Vec<String>>,
    /// Spending rule, present only for exact spending.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spending: Option<Spending>,
    /// Digest pinning the plan before any acquisition.
    pub commitment: String,
}

impl GatePlan {
    /// Canonical plan document without the commitment digest.
    fn unsigned_value(&self) -> Result<Value> {
        let mut value = serde_json::to_value(self)
            .map_err(|_| StatsError::Value("plan serialization failed".to_owned()))?;
        if let Some(map) = value.as_object_mut() {
            map.remove("commitment");
        }
        Ok(value)
    }
}

/// Cumulative spending boundary at one scheduled look.
#[derive(Clone, Debug, Serialize)]
pub struct LookBoundary {
    /// Wins required at this look to cross the boundary.
    pub required_wins: u64,
    /// Cumulative fair-coin probability of crossing by this look.
    pub cumulative_null_crossing: f64,
}

/// Verdict of a scored look.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    /// Evidence crossed the spending boundary.
    Pass,
    /// More scheduled looks remain.
    Continue,
    /// The schedule is exhausted without a crossing.
    Inconclusive,
}

/// Scoring outcome of a confirmation look.
#[derive(Clone, Debug, Serialize)]
pub struct Decision {
    /// Clusters contributing to this look.
    pub clusters: u64,
    /// Acquired pairs scored at this look.
    pub pairs: u64,
    /// Clusters whose median ratio clears the minimum.
    pub wins: u64,
    /// Sign-test p-value of the observed wins.
    pub p: f64,
    /// Median of the per-cluster median ratios.
    pub median_ratio: f64,
    /// Clusters whose median ratio is below one.
    pub slowdowns: u64,
    /// Smallest per-cluster median ratio.
    pub worst_ratio: f64,
    /// Clusters below the required minimum.
    pub below_minimum: u64,
    /// Commitment the evidence was pinned to.
    pub commitment: String,
    /// Digest of the scored evidence rows.
    pub evidence: String,
    /// Verdict for this look.
    pub status: Status,
    /// Required wins at this look (exact spending only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub required_wins: Option<u64>,
    /// Cumulative null crossing probability (exact spending only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cumulative_null_crossing: Option<f64>,
    /// Per-look significance level (Bonferroni spending only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    /// Lowest passing ratio, integer zero when no ratio qualifies.
    pub lower: Number,
}

/// Digest over the canonical compact JSON encoding with sorted keys.
fn digest(value: &Value) -> Result<String> {
    let mut text = String::new();
    write_canonical(value, &mut text)?;
    Ok(sha256_hex(text.as_bytes()))
}

/// Write the canonical JSON encoding: sorted keys, compact separators,
/// reference float formatting, and ASCII-only string escaping.
fn write_canonical(value: &Value, out: &mut String) -> Result<()> {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(number) => {
            if let Some(unsigned) = number.as_u64() {
                out.push_str(&unsigned.to_string());
            } else if let Some(signed) = number.as_i64() {
                out.push_str(&signed.to_string());
            } else {
                let float = number.as_f64().unwrap_or(f64::NAN);
                if !float.is_finite() {
                    return Err(StatsError::Value(
                        "Out of range float values are not JSON compliant".to_owned(),
                    ));
                }
                out.push_str(&repr_f64(float));
            }
        }
        Value::String(text) => write_json_string(text, out),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_canonical(item, out)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (index, key) in keys.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_json_string(key, out);
                out.push(':');
                if let Some(value) = map.get(*key) {
                    write_canonical(value, out)?;
                }
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Write an ASCII-escaped JSON string with lowercase hex escapes and
/// surrogate pairs for astral characters.
fn write_json_string(text: &str, out: &mut String) {
    out.push('"');
    for character in text.chars() {
        let code = u32::from(character);
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ if code < 0x20 || code == 0x7f || code > 0x7f && code <= 0xffff => {
                let _ = write!(out, "\\u{code:04x}");
            }
            _ if code < 0x80 => out.push(character),
            _ => {
                let astral = code - 0x10000;
                let high = 0xd800 + (astral >> 10);
                let low = 0xdc00 + (astral & 0x3ff);
                let _ = write!(out, "\\u{high:04x}\\u{low:04x}");
            }
        }
    }
    out.push('"');
}

/// Whether a value is a finite positive number.
fn is_positive_number(value: Option<&Value>) -> bool {
    value
        .and_then(Value::as_number)
        .and_then(Number::as_f64)
        .is_some_and(|float| float.is_finite() && float > 0.0)
}

/// Whether a JSON value is truthy under the reference semantics.
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(number)) => number.as_f64().is_none_or(|float| float != 0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
    }
}

/// Exact median of rational values (mean of the middle pair when even).
fn median(values: &[BigRational]) -> BigRational {
    let mut sorted = values.to_vec();
    sorted.sort();
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2].clone()
    } else {
        (&sorted[n / 2 - 1] + &sorted[n / 2]) / BigRational::from(BigInt::from(2))
    }
}

/// Exact rational for the required minimum speedup.
fn spec_minimum(number: &Number) -> Result<BigRational> {
    let error =
        || StatsError::Value("specify number of comparisons and minimum speedup >= 1".to_owned());
    let rational = number_to_rational(number).ok_or_else(error)?;
    let float = rational.to_f64().unwrap_or(f64::NAN);
    if !float.is_finite() || float < 1.0 {
        return Err(error());
    }
    Ok(rational)
}

/// List (case ID, independent cluster ID) pairs in scheduled acquisition
/// order, pinned by a commitment digest computed over the canonical plan.
///
/// # Errors
///
/// Returns [`StatsError::Value`] with the reference messages when labels
/// are missing or identical, a case repeats, clusters are not contiguous,
/// the look schedule is invalid, the family or minimum is invalid, the
/// checks list is malformed, or the spending rule is unknown.
pub fn plan(input: PlanInput) -> Result<GatePlan> {
    let labels_error = || StatsError::Value("missing labels or identical revisions".to_owned());
    let labels = [
        &input.baseline,
        &input.candidate,
        &input.environment,
        &input.metric,
    ];
    if labels.iter().any(|label| label.trim().is_empty())
        || input
            .cases
            .iter()
            .any(|(case, cluster)| case.trim().is_empty() || cluster.trim().is_empty())
        || input.baseline == input.candidate
    {
        return Err(labels_error());
    }
    let mut seen_cases: HashSet<&str> = HashSet::new();
    if input
        .cases
        .iter()
        .any(|(case, _)| !seen_cases.insert(case.as_str()))
    {
        return Err(StatsError::Value("duplicate case".to_owned()));
    }
    let mut groups: Vec<&str> = Vec::new();
    for (_, cluster) in &input.cases {
        if groups.last().is_none_or(|last| *last != cluster) {
            groups.push(cluster);
        }
    }
    if HashSet::<&str>::from_iter(groups.iter().copied()).len() != groups.len() {
        return Err(StatsError::Value("clusters must be contiguous".to_owned()));
    }
    if input.looks.is_empty()
        || input.looks.iter().any(|look| *look < 1)
        || !input.looks.windows(2).all(|pair| pair[0] < pair[1])
        || input
            .looks
            .last()
            .is_none_or(|last| *last != groups.len() as u64)
    {
        return Err(StatsError::Value("invalid look schedule".to_owned()));
    }
    let _ = spec_minimum(&input.minimum)?;
    if input.family < 1 {
        return Err(StatsError::Value(
            "specify number of comparisons and minimum speedup >= 1".to_owned(),
        ));
    }
    if let Some(checks) = &input.checks {
        let unique =
            HashSet::<&str>::from_iter(checks.iter().map(String::as_str)).len() == checks.len();
        if checks.is_empty()
            || !unique
            || checks
                .iter()
                .any(|name| name.is_empty() || name.trim() != name.as_str())
        {
            return Err(StatsError::Value(
                "checks must be a nonempty list of unique names".to_owned(),
            ));
        }
    }
    let mut spending = None;
    if input.spending == Spending::Exact {
        if input.looks.last().is_some_and(|look| *look > 1024) {
            return Err(StatsError::Value(
                "exact spending supports at most 1024 clusters".to_owned(),
            ));
        }
        spending = Some(Spending::Exact);
    }
    let gate = GatePlan {
        cases: input.cases,
        baseline: input.baseline,
        candidate: input.candidate,
        environment: input.environment,
        metric: input.metric,
        minimum: input.minimum,
        family: input.family,
        looks: input.looks,
        checks: input.checks,
        spending,
        commitment: String::new(),
    };
    let unsigned = gate.unsigned_value()?;
    let commitment = digest(&unsigned)?;
    Ok(GatePlan { commitment, ..gate })
}

/// Maximum exact binomial/convolution sample count accepted before rejecting
/// to avoid unbounded shift or memory allocation on hostile inputs.
pub const MAX_EXACT_COUNT: u64 = 10_000;

/// Yield (required wins, cumulative fair-coin crossing probability) per look.
///
/// # Errors
///
/// Returns [`StatsError::Value`] when `family == 0`, `looks` is not strictly
/// increasing, or any look exceeds [`MAX_EXACT_COUNT`].
pub fn boundaries(looks: &[u64], family: u64) -> Result<Vec<LookBoundary>> {
    if family == 0 {
        return Err(StatsError::Value(
            "specify number of comparisons and minimum speedup >= 1".to_owned(),
        ));
    }
    let mut surviving: Vec<BigInt> = vec![BigInt::one()];
    let mut crossed = BigInt::zero();
    let mut previous: u64 = 0;
    let denominator = BigInt::from(20u32) * BigInt::from(family) * BigInt::from(looks.len());
    let mut out = Vec::with_capacity(looks.len());
    for (index, &n) in looks.iter().enumerate() {
        if n <= previous || n > MAX_EXACT_COUNT {
            return Err(StatsError::Value(
                "invalid look schedule or count exceeds supported exact limit".to_owned(),
            ));
        }
        let n_usize =
            usize::try_from(n).map_err(|_| StatsError::Value("invalid count".to_owned()))?;
        let delta = usize::try_from(n - previous)
            .map_err(|_| StatsError::Value("invalid count".to_owned()))?;
        let j = BigInt::from(index + 1);
        for _ in previous..n {
            let mut convolved = Vec::with_capacity(surviving.len() + 1);
            for k in 0..=surviving.len() {
                let low = if k == 0 {
                    BigInt::zero()
                } else {
                    surviving[k - 1].clone()
                };
                let high = if k == surviving.len() {
                    BigInt::zero()
                } else {
                    surviving[k].clone()
                };
                convolved.push(low + high);
            }
            surviving = convolved;
        }
        crossed <<= delta;
        previous = n;
        // Count first crossings only. A cutoff of n+1 disables this look.
        let mut k = n_usize + 1;
        let threshold = &j << n_usize;
        while k > 0 && (&crossed + &surviving[k - 1]) * &denominator <= threshold {
            k -= 1;
            crossed += &surviving[k];
            surviving[k] = BigInt::zero();
        }
        let crossing = BigRational::new(crossed.clone(), BigInt::one() << n_usize)
            .to_f64()
            .unwrap_or(0.0);
        out.push(LookBoundary {
            required_wins: k as u64,
            cumulative_null_crossing: crossing,
        });
    }
    Ok(out)
}

/// P(Binomial(n, 1/2) >= k), accumulating integers before division.
///
/// # Errors
///
/// Returns [`StatsError::Value`] ("invalid count") when `k` exceeds `n` or
/// `n` exceeds [`MAX_EXACT_COUNT`].
pub fn tail(n: u64, k: u64) -> Result<f64> {
    if k > n || n > MAX_EXACT_COUNT {
        return Err(StatsError::Value("invalid count".to_owned()));
    }
    let n_usize = usize::try_from(n).map_err(|_| StatsError::Value("invalid count".to_owned()))?;
    let mut term = BigInt::one();
    let mut total = BigInt::one();
    for i in 0..(n - k) {
        term = term * BigInt::from(n - i) / BigInt::from(i + 1);
        total += &term;
    }
    Ok(BigRational::new(total, BigInt::one() << n_usize)
        .to_f64()
        .unwrap_or(0.0))
}

/// Fail closed on missing, unmatched or inequivalent evidence.
///
/// # Errors
///
/// Returns [`StatsError::Value`] when the plan does not round-trip through
/// [`plan`], the sample size is invalid, a pair is invalid, checks fail, the
/// look is unscheduled, or a float is out of the JSON range.
pub fn decide(spec: &Value, rows: &[Value]) -> Result<Decision> {
    let input = extract_spec(spec)?;
    let gate = plan(input)?;
    let canonical =
        serde_json::to_value(&gate).map_err(|_| StatsError::Value("plan changed".to_owned()))?;
    if canonical != *spec {
        return Err(StatsError::Value("plan changed".to_owned()));
    }
    if rows.is_empty() || rows.len() > gate.cases.len() {
        return Err(StatsError::Value("invalid sample size".to_owned()));
    }
    let commitment_value = Value::String(gate.commitment.clone());
    let mut paired: Vec<(String, Vec<BigRational>)> = Vec::new();
    for ((case, cluster), row) in gate.cases.iter().zip(rows) {
        let Some(object) = row.as_object() else {
            return Err(StatsError::Value(format!("invalid pair: {case}")));
        };
        let baseline = object.get("baseline");
        let candidate = object.get("candidate");
        if object.get("commitment") != Some(&commitment_value)
            || object.get("case").and_then(Value::as_str) != Some(case.as_str())
            || object.get("cluster").and_then(Value::as_str) != Some(cluster.as_str())
            || object.get("equivalent") != Some(&Value::Bool(true))
            || truthy(object.get("error"))
            || !is_positive_number(baseline)
            || !is_positive_number(candidate)
        {
            return Err(StatsError::Value(format!("invalid pair: {case}")));
        }
        if let Some(names) = &gate.checks {
            require_checks(case, names, object.get("checks"))?;
        }
        let (Some(base_float), Some(cand_float)) = (
            baseline.and_then(Value::as_f64),
            candidate.and_then(Value::as_f64),
        ) else {
            return Err(StatsError::Value("invalid ratio".to_owned()));
        };
        let ratio = base_float / cand_float;
        if !(ratio.is_finite() && ratio > 0.0) {
            return Err(StatsError::Value("invalid ratio".to_owned()));
        }
        // Compare decimal measurements before rounding ratios for display.
        let (Some(base_exact), Some(cand_exact)) = (
            baseline
                .and_then(Value::as_number)
                .and_then(number_to_rational),
            candidate
                .and_then(Value::as_number)
                .and_then(number_to_rational),
        ) else {
            return Err(StatsError::Value(format!("invalid pair: {case}")));
        };
        let value = base_exact / cand_exact;
        match paired.iter_mut().find(|(name, _)| name == cluster) {
            Some((_, values)) => values.push(value),
            None => paired.push((cluster.clone(), vec![value])),
        }
    }
    let n = paired.len() as u64;
    let partial_cluster = rows.len() < gate.cases.len()
        && paired
            .iter()
            .any(|(name, _)| *name == gate.cases[rows.len()].1);
    if !gate.looks.contains(&n) || partial_cluster {
        return Err(StatsError::Value(
            "unscheduled look or partial cluster".to_owned(),
        ));
    }
    let mut ratios: Vec<BigRational> = paired.iter().map(|(_, values)| median(values)).collect();
    ratios.sort();
    let minimum = spec_minimum(&gate.minimum)?;
    let wins = ratios.iter().filter(|ratio| **ratio > minimum).count() as u64;
    let p = tail(n, wins)?;
    let slowdowns = ratios
        .iter()
        .filter(|ratio| **ratio < BigRational::one())
        .count() as u64;
    let below_minimum = ratios.iter().filter(|ratio| **ratio < minimum).count() as u64;
    let evidence = digest(&Value::Array(rows.to_vec()))?;
    let fallback = if gate.looks.last().is_some_and(|look| n < *look) {
        Status::Continue
    } else {
        Status::Inconclusive
    };
    let median_ratio = median(&ratios).to_f64().unwrap_or(0.0);
    let worst_ratio = ratios[0].to_f64().unwrap_or(0.0);
    let (status, required_wins, cumulative_null_crossing, alpha, lower) =
        resolve_spending_outcome(&gate, &ratios, n, wins, p, fallback)?;
    Ok(Decision {
        clusters: n,
        pairs: rows.len() as u64,
        wins,
        p,
        median_ratio,
        slowdowns,
        worst_ratio,
        below_minimum,
        commitment: gate.commitment,
        evidence,
        status,
        required_wins,
        cumulative_null_crossing,
        alpha,
        lower,
    })
}

type SpendingOutcome = (Status, Option<u64>, Option<f64>, Option<f64>, Number);

fn resolve_spending_outcome(
    gate: &GatePlan,
    ratios: &[BigRational],
    n: u64,
    wins: u64,
    p: f64,
    fallback: Status,
) -> Result<SpendingOutcome> {
    if gate.spending == Some(Spending::Exact) {
        let schedule = boundaries(&gate.looks, gate.family)?;
        let entry = gate
            .looks
            .iter()
            .position(|look| *look == n)
            .and_then(|position| schedule.get(position));
        let Some(boundary) = entry else {
            return Err(StatsError::Value(
                "unscheduled look or partial cluster".to_owned(),
            ));
        };
        let required = boundary.required_wins;
        let status = if wins >= required {
            Status::Pass
        } else {
            fallback
        };
        let lower = if required >= 1 && required <= n {
            let idx = usize::try_from(n - required)
                .map_err(|_| StatsError::Value("invalid count".to_owned()))?;
            lower_number(&ratios[idx])?
        } else {
            Number::from(0u64)
        };
        return Ok((
            status,
            Some(required),
            Some(boundary.cumulative_null_crossing),
            None,
            lower,
        ));
    }
    #[allow(clippy::cast_precision_loss)]
    let comparisons = (u128::from(gate.family) * u128::from(looks_width(gate))) as f64;
    let alpha = 0.05 / comparisons;
    // Invert the sign test to get a simultaneous one-sided lower bound.
    let mut lo: u64 = 0;
    let mut hi: u64 = n;
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if tail(n, n - mid + 1)? <= alpha {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let status = if p <= alpha { Status::Pass } else { fallback };
    let lower = if lo > 0 {
        let idx =
            usize::try_from(lo - 1).map_err(|_| StatsError::Value("invalid count".to_owned()))?;
        lower_number(&ratios[idx])?
    } else {
        Number::from(0u64)
    };
    Ok((status, None, None, Some(alpha), lower))
}

/// Look count as a widening-free unsigned value.
fn looks_width(gate: &GatePlan) -> u64 {
    u64::try_from(gate.looks.len()).unwrap_or(u64::MAX)
}

/// Lowest passing ratio as a JSON number, rejecting out-of-range floats.
fn lower_number(ratio: &BigRational) -> Result<Number> {
    let float = ratio.to_f64().unwrap_or(f64::INFINITY);
    Number::from_f64(float).ok_or_else(|| {
        StatsError::Value("Out of range float values are not JSON compliant".to_owned())
    })
}

/// Validate the equivalence checks recorded for one evidence pair.
fn require_checks(case: &str, names: &[String], evidence: Option<&Value>) -> Result<()> {
    let both_arms = || StatsError::Value(format!("{case}: expected check results for both arms"));
    let Some(map) = evidence.and_then(Value::as_object) else {
        return Err(both_arms());
    };
    if map.len() != 2 || !map.contains_key("baseline") || !map.contains_key("candidate") {
        return Err(both_arms());
    }
    for (arm, results) in map {
        let differ = StatsError::Value(format!("{case}: {arm} checks differ from plan"));
        let Some(checks) = results.as_object() else {
            return Err(differ);
        };
        if checks.len() != names.len() || !names.iter().all(|name| checks.contains_key(name)) {
            return Err(differ);
        }
        let failed: Vec<&str> = names
            .iter()
            .filter(|name| checks.get(*name) != Some(&Value::Bool(true)))
            .map(String::as_str)
            .collect();
        if !failed.is_empty() {
            return Err(StatsError::Value(format!(
                "{case}: {arm} failed checks: {}",
                failed.join(", ")
            )));
        }
    }
    Ok(())
}

/// Extract and validate the fields of a plan document.
fn extract_spec(spec: &Value) -> Result<PlanInput> {
    let labels_error = || StatsError::Value("missing labels or identical revisions".to_owned());
    let schedule_error = || StatsError::Value("invalid look schedule".to_owned());
    let family_error =
        || StatsError::Value("specify number of comparisons and minimum speedup >= 1".to_owned());
    let checks_error =
        || StatsError::Value("checks must be a nonempty list of unique names".to_owned());
    let Some(map) = spec.as_object() else {
        return Err(StatsError::Value("plan changed".to_owned()));
    };
    for key in map.keys() {
        if !matches!(
            key.as_str(),
            "cases"
                | "baseline"
                | "candidate"
                | "environment"
                | "metric"
                | "minimum"
                | "family"
                | "looks"
                | "spending"
                | "checks"
                | "commitment"
        ) {
            return Err(StatsError::Value(format!(
                "plan() got an unexpected keyword argument '{key}'"
            )));
        }
    }
    let missing =
        |name: &str| StatsError::Value(format!("plan() missing required argument '{name}'"));
    let text_field = |name: &str| -> Result<String> {
        map.get(name)
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(labels_error)
    };
    let baseline = text_field("baseline")?;
    let candidate = text_field("candidate")?;
    let environment = text_field("environment")?;
    let metric = text_field("metric")?;
    let cases_value = map.get("cases").ok_or_else(|| missing("cases"))?;
    let mut cases = Vec::new();
    let Some(rows) = cases_value.as_array() else {
        return Err(labels_error());
    };
    for row in rows {
        let valid = matches!(
            row.as_array(),
            Some(pair) if pair.len() == 2
        ) && matches!((row[0].as_str(), row[1].as_str()), (Some(_), Some(_)));
        if !valid {
            return Err(labels_error());
        }
        if let (Some(case), Some(cluster)) = (row[0].as_str(), row[1].as_str()) {
            cases.push((case.to_owned(), cluster.to_owned()));
        }
    }
    let minimum = map
        .get("minimum")
        .and_then(Value::as_number)
        .cloned()
        .ok_or_else(family_error)?;
    let family = map
        .get("family")
        .and_then(Value::as_u64)
        .ok_or_else(family_error)?;
    let looks_value = map.get("looks").ok_or_else(|| missing("looks"))?;
    let Some(entries) = looks_value.as_array() else {
        return Err(schedule_error());
    };
    let mut looks = Vec::with_capacity(entries.len());
    for entry in entries {
        looks.push(
            entry
                .as_u64()
                .filter(|look| *look >= 1)
                .ok_or_else(schedule_error)?,
        );
    }
    let spending = match map.get("spending") {
        None => Spending::Bonferroni,
        Some(Value::String(rule)) if rule == "exact" => Spending::Exact,
        Some(Value::String(rule)) if rule == "bonferroni" => Spending::Bonferroni,
        Some(_) => return Err(StatsError::Value("unknown spending rule".to_owned())),
    };
    let checks = match map.get("checks") {
        None => None,
        Some(value) => {
            let Some(entries) = value.as_array() else {
                return Err(checks_error());
            };
            let mut names = Vec::with_capacity(entries.len());
            for entry in entries {
                names.push(entry.as_str().map(str::to_owned).ok_or_else(checks_error)?);
            }
            Some(names)
        }
    };
    Ok(PlanInput {
        cases,
        baseline,
        candidate,
        environment,
        metric,
        minimum,
        family,
        looks,
        spending,
        checks,
    })
}
