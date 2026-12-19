//! Screen observed support for a proposed trial without estimating savings.

use serde_json::{Value, json};

use crate::error::{Result, VerificationError};

/// Decide whether observed reach can support a proposed trial.
#[allow(clippy::too_many_arguments)]
pub fn screen(
    unit: &str,
    total: i64,
    eligible: i64,
    matched: i64,
    families: i64,
    unknown: i64,
    min_bps: i64,
    min_families: i64,
) -> Result<Value> {
    if unit.trim().is_empty() {
        return Err(VerificationError::Value(
            "expected a named sampling unit".to_owned(),
        ));
    }
    let counts = [
        total,
        eligible,
        matched,
        families,
        unknown,
        min_bps,
        min_families,
    ];
    if counts.iter().any(|count| *count < 0) {
        return Err(VerificationError::Value(
            "expected nonnegative integer counts and floors".to_owned(),
        ));
    }
    if total == 0 || !(1..=10_000).contains(&min_bps) || min_families == 0 {
        return Err(VerificationError::Value(
            "expected a population and positive floors (1–10000 bps)".to_owned(),
        ));
    }
    let max_eligible = i128::from(total) - i128::from(unknown);
    let consistent = i128::from(families) <= i128::from(matched)
        && i128::from(matched) <= i128::from(eligible)
        && i128::from(eligible) <= max_eligible
        && (matched == 0) == (families == 0);
    if !consistent {
        return Err(VerificationError::Value(
            "inconsistent reach funnel or family count".to_owned(),
        ));
    }
    let required = (i128::from(total) * i128::from(min_bps) + 9_999) / 10_000;
    let required_i64 = i64::try_from(required).unwrap_or(i64::MAX);
    let missing = (required - i128::from(matched))
        .max(i128::from(min_families) - i128::from(families))
        .max(0);
    let decision = if missing == 0 {
        "trial_candidate"
    } else if missing > i128::from(unknown) {
        "below_floor"
    } else {
        "insufficient_evidence"
    };
    Ok(json!({
        "decision": decision,
        "hold": missing > 0,
        "unit": unit,
        "total": total,
        "eligible": eligible,
        "matched": matched,
        "families": families,
        "unknown": unknown,
        "max_matches": matched.saturating_add(unknown),
        "max_families": families.saturating_add(unknown),
        "required_matches": required_i64,
        "min_bps": min_bps,
        "min_families": min_families,
    }))
}
