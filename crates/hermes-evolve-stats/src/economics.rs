//! Descriptive economics for one model, provider and experimental arm.

use std::collections::HashSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use serde::Serialize;
use serde_json::{Number, Value};

use crate::error::{Result, StatsError};
use crate::numeric::{narrow_u64, number_to_rational};

/// Verified-usage summary for one model.
#[derive(Clone, Debug, Serialize)]
pub struct UsageSummary {
    /// The model the receipts were metered for.
    pub model: String,
    /// Number of metered attempts.
    pub attempts: u64,
    /// Number of verified attempts.
    pub verified: u64,
    /// Number of metered requests, including retries.
    pub requests: u64,
    /// Prompt tokens across all requests.
    pub prompt: u64,
    /// Output tokens across all requests.
    pub output: u64,
    /// Correctly rounded total reported cost.
    pub cost: f64,
    /// Cost per verified attempt, when any are verified.
    pub cost_per_verified: Option<f64>,
    /// Requests reporting cached prompt tokens.
    pub cache_reports: u64,
    /// Cached prompt tokens, when every request reported them.
    pub cached: Option<u64>,
    /// Prompt tokens minus cached tokens, when every request reported them.
    pub prompt_minus_cached: Option<u64>,
    /// Requests reporting cache write tokens.
    pub cache_write_reports: u64,
    /// Cache write tokens, when every request reported them.
    pub cache_writes: Option<u64>,
}

/// Objective of a projected generation budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Objective {
    /// Net-saving projection carrying an automatic verdict.
    Efficiency,
    /// Quality-first projection requiring review.
    Quality,
    /// Research projection requiring review.
    Research,
}

/// Inputs for a projected scenario.
#[derive(Clone, Debug)]
pub struct GenerationBudgetInput<'a> {
    /// The model the receipts were metered for.
    pub model: &'a str,
    /// The baseline provider every receipt must report.
    pub provider: &'a str,
    /// Metered attempts keyed by attempt ID.
    pub attempts: &'a Value,
    /// Distinct verified attempt IDs.
    pub verified: &'a [String],
    /// Objective of the projection.
    pub objective: Objective,
    /// Uses within the horizon (at least one).
    pub uses: u64,
    /// Fraction of the baseline cost saved per use (at most one).
    pub saving_fraction: Number,
    /// One-off cost of generating the candidate.
    pub generation_cost: Number,
    /// Additional cost per use of the candidate.
    pub per_use_cost: Number,
}

/// Projected net saving of a candidate generation.
#[derive(Clone, Debug, Serialize)]
pub struct BudgetProjection {
    /// "feasible", "reject", or "review".
    pub decision: String,
    /// Baseline cost per verified attempt.
    pub baseline_per_verified: f64,
    /// Projected net saving across the horizon.
    pub net_saving: f64,
    /// Uses required to amortize the fixed cost, when the gain is positive.
    pub minimum_uses: Option<u64>,
    /// Whether full saving would amortize within the horizon.
    pub possible_at_full_saving: bool,
}

/// Inputs for a cache cost sensitivity comparison.
#[derive(Clone, Debug)]
pub struct CacheSensitivityInput<'a> {
    /// The model the receipts were metered for.
    pub model: &'a str,
    /// The single provider both arms must report.
    pub provider: &'a str,
    /// Control-arm receipts.
    pub control: &'a Value,
    /// Variant-arm receipts.
    pub variant: &'a Value,
    /// Nonnegative token offset shared by both arms.
    pub residual_tokens: u64,
    /// Write-minus-read price per million tokens (positive).
    pub write_premium_per_million: Number,
}

/// Bounded cost delta of the variant arm against the control.
#[derive(Clone, Debug, Serialize)]
pub struct CacheBounds {
    /// "variant", "control", or "replicate".
    pub decision: String,
    /// Excess cached reads in the control arm.
    pub control_excess: u64,
    /// Excess cached reads in the variant arm.
    pub variant_excess: u64,
    /// Observed cost delta.
    pub observed_delta: f64,
    /// Delta adjusted for both arms' excesses.
    pub both_adjusted_delta: f64,
    /// Lower bound of the cost delta.
    pub minimum_delta: f64,
    /// Upper bound of the cost delta.
    pub maximum_delta: f64,
}

/// Accumulators for one summarization pass.
#[derive(Default)]
struct UsageTotals {
    prompt: u128,
    output: u128,
    reports: u128,
    cached: u128,
    write_reports: u128,
    writes: u128,
    costs: Vec<f64>,
}

/// Charge every metered attempt; verification comes from an external grader.
///
/// Each attempt contains one normalized row per request, including retries.
/// Use inclusive prompts with disjoint cache reads/writes. No rate-card
/// inference. Costs are summed exactly and rounded once, and totals beyond
/// the 64-bit range fail closed.
///
/// # Errors
///
/// Returns [`StatsError::Value`] with the reference messages for every
/// rejected input, and [`StatsError::Overflow`] when the exact cost total
/// leaves the floating point range.
#[allow(clippy::cast_precision_loss)]
pub fn summarize(model: &str, attempts: &Value, verified: &[String]) -> Result<UsageSummary> {
    if model.trim().is_empty() {
        return Err(StatsError::Value("expected one model".to_owned()));
    }
    let Some(attempt_map) = attempts.as_object() else {
        return Err(StatsError::Value("expected metered attempts".to_owned()));
    };
    if attempt_map.is_empty() {
        return Err(StatsError::Value("expected metered attempts".to_owned()));
    }
    if HashSet::<&str>::from_iter(verified.iter().map(String::as_str)).len() != verified.len() {
        return Err(StatsError::Value(
            "expected distinct verified attempt IDs".to_owned(),
        ));
    }
    if !verified.iter().all(|id| attempt_map.contains_key(id)) {
        return Err(StatsError::Value(
            "verified IDs must be a subset of attempt IDs".to_owned(),
        ));
    }
    let receipt_error =
        StatsError::Value("each attempt needs an ID and at least one receipt".to_owned());
    let mut totals = UsageTotals::default();
    for (key, rows) in attempt_map {
        if key.trim().is_empty() {
            return Err(receipt_error);
        }
        let Some(list) = rows.as_array() else {
            return Err(receipt_error);
        };
        if list.is_empty() {
            return Err(receipt_error);
        }
        for row in list {
            charge_row(row, model, &mut totals)?;
        }
    }
    let UsageTotals {
        prompt,
        output,
        reports,
        cached,
        write_reports,
        writes,
        costs,
    } = totals;
    let cost = fsum(&costs)?;
    let requests = costs.len() as u64;
    let complete = reports == u128::from(requests);
    let cost_per_verified = if verified.is_empty() {
        None
    } else {
        Some(cost / verified.len() as f64)
    };
    Ok(UsageSummary {
        model: model.to_owned(),
        attempts: attempt_map.len() as u64,
        verified: verified.len() as u64,
        requests,
        prompt: narrow_u64(prompt)?,
        output: narrow_u64(output)?,
        cost,
        cost_per_verified,
        cache_reports: narrow_u64(reports)?,
        cached: if complete {
            Some(narrow_u64(cached)?)
        } else {
            None
        },
        prompt_minus_cached: if complete {
            Some(narrow_u64(prompt - cached)?)
        } else {
            None
        },
        cache_write_reports: narrow_u64(write_reports)?,
        cache_writes: if u128::from(requests) == write_reports {
            Some(narrow_u64(writes)?)
        } else {
            None
        },
    })
}

/// Validate and accumulate one metered request row.
fn charge_row(row: &Value, model: &str, totals: &mut UsageTotals) -> Result<()> {
    let Some(object) = row.as_object() else {
        return Err(StatsError::Value(
            "missing or mismatched request model".to_owned(),
        ));
    };
    let models_match = matches!(
        object.get("models"),
        Some(Value::Array(items)) if items.len() == 1 && items[0].as_str() == Some(model)
    );
    if !models_match {
        return Err(StatsError::Value(
            "missing or mismatched request model".to_owned(),
        ));
    }
    let row_prompt = unsigned_field(object.get("prompt"))?;
    let row_output = unsigned_field(object.get("output"))?;
    let Some(cost) = object
        .get("cost")
        .and_then(Value::as_number)
        .and_then(Number::as_f64)
    else {
        return Err(StatsError::Value("invalid reported cost".to_owned()));
    };
    if !(cost.is_finite() && cost >= 0.0) {
        return Err(StatsError::Value("invalid reported cost".to_owned()));
    }
    totals.prompt += u128::from(row_prompt);
    totals.output += u128::from(row_output);
    totals.costs.push(cost);
    let empty = Value::Object(serde_json::Map::new());
    let cache = object.get("cache").unwrap_or(&empty);
    let Some(cache) = cache.as_object() else {
        return Err(StatsError::Value("invalid cache details".to_owned()));
    };
    if let Some(count_value) = cache.get("cached_tokens") {
        let Some(count) = count_value.as_u64() else {
            return Err(StatsError::Value("invalid cached prompt count".to_owned()));
        };
        if count > row_prompt {
            return Err(StatsError::Value("invalid cached prompt count".to_owned()));
        }
        totals.reports += 1;
        totals.cached += u128::from(count);
    }
    if let Some(written_value) = cache.get("cache_write_tokens") {
        let Some(written) = written_value.as_u64() else {
            return Err(StatsError::Value("invalid cache writes".to_owned()));
        };
        let existing = cache
            .get("cached_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if u128::from(written) + u128::from(existing) > u128::from(row_prompt) {
            return Err(StatsError::Value("invalid cache writes".to_owned()));
        }
        totals.write_reports += 1;
        totals.writes += u128::from(written);
    }
    Ok(())
}

/// Unsigned integer field ("invalid token count" on any mismatch).
fn unsigned_field(value: Option<&Value>) -> Result<u64> {
    value
        .and_then(Value::as_u64)
        .ok_or_else(|| StatsError::Value("invalid token count".to_owned()))
}

/// Correctly rounded sum of floats, rejecting out-of-range totals.
fn fsum(values: &[f64]) -> Result<f64> {
    let overflow = || StatsError::Overflow("intermediate overflow in fsum".to_owned());
    let mut total = BigRational::zero();
    for value in values {
        match BigRational::from_float(*value) {
            Some(rational) => total += rational,
            None => return Err(overflow()),
        }
    }
    match total.to_f64() {
        Some(sum) if sum.is_finite() => Ok(sum),
        _ => Err(overflow()),
    }
}

/// Project a scenario; never authorize spend or infer a quality improvement.
///
/// # Errors
///
/// Returns [`StatsError::Value`] with the reference messages for rejected
/// inputs, or propagated from [`summarize`].
pub fn generation_budget(input: &GenerationBudgetInput<'_>) -> Result<BudgetProjection> {
    if input.verified.is_empty()
        || HashSet::<&str>::from_iter(input.verified.iter().map(String::as_str)).len()
            != input.verified.len()
    {
        return Err(StatsError::Value(
            "expected distinct verified attempt IDs".to_owned(),
        ));
    }
    if input.uses < 1 {
        return Err(StatsError::Value("invalid horizon or objective".to_owned()));
    }
    let scenario_error =
        || StatsError::Value("expected finite nonnegative scenario inputs".to_owned());
    scenario_number(&input.generation_cost)?;
    scenario_number(&input.per_use_cost)?;
    let saving = scenario_number(&input.saving_fraction)?;
    if saving > 1.0 {
        return Err(StatsError::Value("saving fraction exceeds one".to_owned()));
    }
    summarize(input.model, input.attempts, input.verified)?;
    let mut rows: Vec<&Value> = Vec::new();
    if let Some(map) = input.attempts.as_object() {
        for group in map.values() {
            if let Some(list) = group.as_array() {
                rows.extend(list.iter());
            }
        }
    }
    let provider_error = StatsError::Value("missing or mismatched baseline provider".to_owned());
    if input.provider.trim().is_empty()
        || rows
            .iter()
            .any(|row| row.get("provider").and_then(Value::as_str) != Some(input.provider))
    {
        return Err(provider_error);
    }
    let baseline = average_cost(&rows, input.verified.len() as u64)?;
    let fixed = number_to_rational(&input.generation_cost).ok_or_else(scenario_error)?;
    let marginal = number_to_rational(&input.per_use_cost).ok_or_else(scenario_error)?;
    let saving_rational = number_to_rational(&input.saving_fraction).ok_or_else(scenario_error)?;
    let gain = &baseline * saving_rational - &marginal;
    let net = BigRational::from(BigInt::from(input.uses)) * &gain - &fixed;
    let verdict = if net > BigRational::zero() {
        "feasible"
    } else {
        "reject"
    };
    let decision = if input.objective == Objective::Efficiency {
        verdict
    } else {
        "review"
    };
    let minimum_uses =
        if gain > BigRational::zero() {
            let floored = (&fixed / &gain).floor().to_integer() + BigInt::one();
            Some(u64::try_from(floored).map_err(|_| {
                StatsError::Value("minimum uses exceed the supported range".to_owned())
            })?)
        } else {
            None
        };
    Ok(BudgetProjection {
        decision: decision.to_owned(),
        baseline_per_verified: rational_to_finite_f64(&baseline)?,
        net_saving: rational_to_finite_f64(&net)?,
        minimum_uses,
        possible_at_full_saving: BigRational::from_integer(BigInt::from(input.uses))
            * (&baseline - &marginal)
            > fixed,
    })
}

/// Converts an exact rational to a finite `f64`, failing closed on overflow.
fn rational_to_finite_f64(value: &BigRational) -> Result<f64> {
    let float = value
        .to_f64()
        .ok_or_else(|| StatsError::Overflow("decimal result overflows float".to_owned()))?;
    if !float.is_finite() {
        return Err(StatsError::Overflow(
            "decimal result overflows float".to_owned(),
        ));
    }
    Ok(float)
}

/// Finite nonnegative scenario number.
fn scenario_number(number: &Number) -> Result<f64> {
    let float = number.as_f64().ok_or_else(|| {
        StatsError::Value("expected finite nonnegative scenario inputs".to_owned())
    })?;
    if !float.is_finite() || float < 0.0 {
        return Err(StatsError::Value(
            "expected finite nonnegative scenario inputs".to_owned(),
        ));
    }
    Ok(float)
}

/// Exact mean of the decimal receipt costs over the verified attempts.
fn average_cost(rows: &[&Value], count: u64) -> Result<BigRational> {
    let mut total = BigRational::zero();
    for row in rows {
        let rational = row
            .get("cost")
            .and_then(Value::as_number)
            .and_then(number_to_rational)
            .ok_or_else(|| StatsError::Value("invalid reported cost".to_owned()))?;
        total += rational;
    }
    if count == 0 {
        return Err(StatsError::Value(
            "expected distinct verified attempt IDs".to_owned(),
        ));
    }
    Ok(total / BigRational::from(BigInt::from(count)))
}

/// Bound variant minus control cost under independent loss of excess reads.
///
/// # Errors
///
/// Returns [`StatsError::Value`] with the reference messages for rejected
/// inputs, or propagated from [`summarize`].
pub fn cache_sensitivity(input: &CacheSensitivityInput<'_>) -> Result<CacheBounds> {
    if input.provider.trim().is_empty() {
        return Err(StatsError::Value("expected one provider".to_owned()));
    }
    let premium_value = input.write_premium_per_million.as_f64().ok_or_else(|| {
        StatsError::Value("expected a positive write minus read price".to_owned())
    })?;
    if !(premium_value > 0.0 && premium_value.is_finite()) {
        return Err(StatsError::Value(
            "expected a positive write minus read price".to_owned(),
        ));
    }
    let mut attempts = serde_json::Map::new();
    attempts.insert("control".to_owned(), input.control.clone());
    attempts.insert("variant".to_owned(), input.variant.clone());
    summarize(input.model, &Value::Object(attempts), &[])?;
    let premium = number_to_rational(&input.write_premium_per_million).ok_or_else(|| {
        StatsError::Value("expected a positive write minus read price".to_owned())
    })? / BigRational::from(BigInt::from(1_000_000u64));
    let (control_cost, left) = arm_cost(input.control, input.provider, input.residual_tokens)?;
    let (variant_cost, right) = arm_cost(input.variant, input.provider, input.residual_tokens)?;
    let delta = variant_cost - control_cost;
    let low = &delta - &premium * BigRational::from(BigInt::from(left));
    let high = &delta + &premium * BigRational::from(BigInt::from(right));
    let decision = if high < BigRational::zero() {
        "variant"
    } else if low > BigRational::zero() {
        "control"
    } else {
        "replicate"
    };
    let both_adjusted =
        &delta + &premium * BigRational::from(BigInt::from(right) - BigInt::from(left));
    Ok(CacheBounds {
        decision: decision.to_owned(),
        control_excess: left,
        variant_excess: right,
        observed_delta: rational_to_finite_f64(&delta)?,
        both_adjusted_delta: rational_to_finite_f64(&both_adjusted)?,
        minimum_delta: rational_to_finite_f64(&low)?,
        maximum_delta: rational_to_finite_f64(&high)?,
    })
}

/// Exact cost and excess cached reads of one arm along a single route.
fn arm_cost(rows: &Value, provider: &str, residual: u64) -> Result<(BigRational, u64)> {
    let route_error =
        || StatsError::Value("expected one route and growing, fully accounted prompts".to_owned());
    let Some(list) = rows.as_array() else {
        return Err(route_error());
    };
    let mut previous: i128 = 0;
    let mut excess: u64 = 0;
    let mut total = BigRational::zero();
    for row in list {
        let Some(object) = row.as_object() else {
            return Err(route_error());
        };
        let prompt = object
            .get("prompt")
            .and_then(Value::as_u64)
            .ok_or_else(route_error)?;
        let current = i128::from(prompt) - i128::from(residual);
        let reads = object
            .get("cache")
            .and_then(|cache| cache.get("cached_tokens"))
            .and_then(Value::as_u64);
        let writes = object
            .get("cache")
            .and_then(|cache| cache.get("cache_write_tokens"))
            .and_then(Value::as_u64);
        let (Some(reads), Some(writes)) = (reads, writes) else {
            return Err(route_error());
        };
        if object.get("provider").and_then(Value::as_str) != Some(provider)
            || i128::from(reads) + i128::from(writes) != current
            || current < previous
        {
            return Err(route_error());
        }
        let delta = i128::from(reads) - previous;
        if delta > 0 {
            excess += u64::try_from(delta).unwrap_or(u64::MAX);
        }
        previous = current;
        let cost = object
            .get("cost")
            .and_then(Value::as_number)
            .and_then(number_to_rational)
            .ok_or_else(route_error)?;
        total += cost;
    }
    Ok((total, excess))
}
