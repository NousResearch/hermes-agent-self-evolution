//! Numeric and JSON helpers shared by the pipeline modules.

use std::time::Instant;

use num_traits::ToPrimitive;
use serde_json::Value;

use crate::{PipelineError, Result};

/// Convert a length or count into `f64` for ratio calculations.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

/// Convert an unsigned run seed into the signed type used by statistics.
pub(crate) fn seed_i64(seed: u64) -> Result<i64> {
    i64::try_from(seed)
        .map_err(|_| PipelineError::Value("seed must fit in a signed 64-bit integer".to_owned()))
}

/// Reject non-finite floats before they enter metrics or calculations.
pub(crate) fn ensure_finite(value: f64, label: &str) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(PipelineError::Value(format!("{label} must be finite")))
    }
}

/// Convert a finite float into a JSON number.
pub(crate) fn json_f64(value: f64, label: &str) -> Result<Value> {
    let finite = ensure_finite(value, label)?;
    let number = serde_json::Number::from_f64(finite)
        .ok_or_else(|| PipelineError::Value(format!("{label} must be finite")))?;
    Ok(Value::Number(number))
}

/// Convert a count into a JSON number using a checked conversion.
pub(crate) fn json_count(value: usize) -> Result<Value> {
    u64::try_from(value)
        .map(Value::from)
        .map_err(|_| PipelineError::Value("count exceeds the JSON integer range".to_owned()))
}

/// Convert a float to a non-negative integer by truncating toward zero.
///
/// Values at or below zero become zero and values beyond the integer range
/// saturate at `usize::MAX`.
pub(crate) fn trunc_to_usize(value: f64, label: &str) -> Result<usize> {
    let finite = ensure_finite(value, label)?;
    if finite <= 0.0 {
        return Ok(0);
    }
    Ok(finite.trunc().to_usize().unwrap_or(usize::MAX))
}

/// Compute the arithmetic mean of a non-empty finite score slice.
pub(crate) fn mean_finite(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(PipelineError::Value(
            "cannot average an empty score list".to_owned(),
        ));
    }
    let mut sum = 0.0_f64;
    for value in values {
        sum += ensure_finite(*value, "score")?;
    }
    let mean = sum / usize_to_f64(values.len());
    ensure_finite(mean, "mean score")
}

/// Return the elapsed seconds since `start`, rejecting non-finite values.
pub(crate) fn elapsed_seconds(start: Instant) -> Result<f64> {
    ensure_finite(start.elapsed().as_secs_f64(), "elapsed_seconds")
}
