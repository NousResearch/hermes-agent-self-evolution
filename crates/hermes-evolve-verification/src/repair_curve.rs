//! Retrospective checkpoints for one trusted, independently graded repair run.

use std::cmp::Ordering;

use serde_json::{Value, json};

use crate::error::{Result, VerificationError};
use crate::json::strict_i64;

/// Default request limits used for retrospective repair curves.
pub const DEFAULT_LIMITS: [i64; 5] = [8, 16, 24, 32, 48];

struct Point {
    requests: i64,
    spent_nano: i64,
    state: String,
    first_pass: Option<i64>,
    first_pass_nano: Option<i64>,
    first_loss: Option<i64>,
}

fn option_i64(value: Option<i64>) -> Value {
    value.map_or(Value::Null, |number| json!(number))
}

fn invalid(request: i64) -> VerificationError {
    VerificationError::Value(format!(
        "invalid receipt or missing observation at request {request}"
    ))
}

fn validate_limits(limits: &[i64]) -> Result<()> {
    let message = "expected strictly increasing positive request limits";
    if limits.is_empty() || limits.iter().any(|limit| *limit < 1) {
        return Err(VerificationError::Value(message.to_owned()));
    }
    if limits.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(VerificationError::Value(message.to_owned()));
    }
    Ok(())
}

#[allow(clippy::cognitive_complexity)]
fn collect_points(rows: &Value, completed: bool) -> Result<Vec<Point>> {
    let Some(items) = rows.as_array().filter(|items| !items.is_empty()) else {
        return Err(VerificationError::Value(
            "expected a nonempty run and explicit completion flag".to_owned(),
        ));
    };
    let length = i64::try_from(items.len()).unwrap_or(i64::MAX);
    let mut points = Vec::with_capacity(items.len());
    let mut spent = 0_i64;
    let mut first_pass: Option<i64> = None;
    let mut first_pass_nano: Option<i64> = None;
    let mut first_loss: Option<i64> = None;
    for (offset, row) in items.iter().enumerate() {
        let request = i64::try_from(offset).unwrap_or(i64::MAX).saturating_add(1);
        let Some(object) = row.as_object() else {
            return Err(invalid(request));
        };
        if object.get("request").and_then(strict_i64) != Some(request) {
            return Err(invalid(request));
        }
        let Some(charge) = object.get("usd_nano").and_then(strict_i64) else {
            return Err(invalid(request));
        };
        if charge < 0 {
            return Err(invalid(request));
        }
        let Some(state) = object
            .get("state")
            .and_then(Value::as_str)
            .filter(|state| matches!(*state, "pass" | "fail" | "ineligible" | "unknown"))
        else {
            return Err(invalid(request));
        };
        if state == "unknown" && (completed || request != length) {
            return Err(invalid(request));
        }
        spent = spent.checked_add(charge).ok_or_else(|| invalid(request))?;
        if state == "pass" && first_pass.is_none() {
            first_pass = Some(request);
            first_pass_nano = Some(spent);
        }
        if first_pass.is_some() && matches!(state, "fail" | "ineligible") && first_loss.is_none() {
            first_loss = Some(request);
        }
        points.push(Point {
            requests: request,
            spent_nano: spent,
            state: state.to_owned(),
            first_pass,
            first_pass_nano,
            first_loss,
        });
    }
    Ok(points)
}

/// Report evidence through each request limit, never simulating another policy.
///
/// Rows are one trusted ledger in request order. A `pass` or `fail` is an
/// independently graded candidate, `ineligible` an observed noncandidate, and
/// `unknown` only a missing final observation on interruption. A limit below
/// the observed cutoff is a `prefix`; the cutoff itself is `interrupted`, and
/// a larger horizon is `censored`. Only a normal completion yields
/// `completed` and a non-null `verified_submission`.
pub fn curve(rows: &Value, completed: bool, limits: &[i64]) -> Result<Value> {
    validate_limits(limits)?;
    let points = collect_points(rows, completed)?;
    let length = i64::try_from(points.len()).unwrap_or(i64::MAX);
    let mut result = Vec::with_capacity(limits.len());
    for limit in limits {
        let clamped = (*limit).min(length);
        let index = usize::try_from(clamped.saturating_sub(1)).unwrap_or(0);
        let Some(point) = points.get(index) else {
            return Err(invalid(*limit));
        };
        let done = completed && *limit >= length;
        let status = match ((*limit).cmp(&length), done) {
            (Ordering::Less, _) => "prefix",
            (_, true) => "completed",
            (Ordering::Equal, false) => "interrupted",
            (Ordering::Greater, false) => "censored",
        };
        let verified = if done {
            Value::Bool(point.state.as_str() == "pass")
        } else {
            Value::Null
        };
        result.push(json!({
            "requests": point.requests,
            "spent_nano": point.spent_nano,
            "state": point.state,
            "first_pass": option_i64(point.first_pass),
            "first_pass_nano": option_i64(point.first_pass_nano),
            "first_loss": option_i64(point.first_loss),
            "limit": limit,
            "status": status,
            "verified_submission": verified,
        }));
    }
    Ok(Value::Array(result))
}

/// Report a repair curve using [`DEFAULT_LIMITS`].
pub fn curve_default(rows: &Value, completed: bool) -> Result<Value> {
    curve(rows, completed, &DEFAULT_LIMITS)
}
