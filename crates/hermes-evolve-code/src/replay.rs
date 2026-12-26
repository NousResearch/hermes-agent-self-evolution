//! Paired outcome audit over arrays of summary lengths.
//!
//! Only arrays of positive integer lengths are consumed; session text is
//! never inspected. The pinned search winner is recomputed once per replay
//! and compared against the reported program by canonical digest.

use std::path::Path;

use hermes_evolve_core::PyRandom;
use serde::Serialize;
use serde_json::Value;

use crate::summary::{self, Program, SummaryCase};
use crate::{CodeError, Result, search};

/// Canonical digest helper shared with the search module.
pub use crate::search::digest;

/// Default ceiling used when comparing caps against equal shares.
pub const DEFAULT_CEILING: i64 = 24_000;
/// Default floor used when comparing caps against equal shares.
pub const DEFAULT_FLOOR: i64 = 2_000;
/// Share values reported by the default replay sweep.
pub const DEFAULT_SHARES: [i64; 8] = [2_000, 2_004, 3_000, 4_000, 6_000, 8_000, 12_000, 24_000];
/// Budget used when recomputing the pinned search winner.
pub const SEARCH_BUDGET: i64 = 20_000;

/// Aggregate comparison report for one share value.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PairedReport {
    /// Equal-share baseline compared against.
    pub share: i64,
    /// Number of positions rescued from clipping beyond the equal share.
    pub rescued: i64,
    /// Number of positions that lost full retention relative to equal shares.
    pub regressions: i64,
    /// Number of positions with the same full-retention status.
    pub ties: i64,
    /// Number of batches containing at least one rescued position.
    pub batches_helped: i64,
    /// Number of positions fully retained before the candidate cap.
    pub original_full: i64,
    /// Characters retained under equal shares before formatting.
    pub before: i64,
    /// Characters retained under the candidate cap before formatting.
    pub after: i64,
}

/// Recompute the pinned winner and verify that `report` matches it.
pub fn verified_program(report: &Value) -> Result<Program> {
    verified_program_in(report, &summary::reference_dir())
}

/// Recompute the pinned winner from `directory` and verify `report`.
///
/// The reported program must have status `model_proved_python_sampled`, carry
/// the pinned challenge digest, contain an array program, and match the
/// freshly synthesized winner by canonical digest.
pub fn verified_program_in(report: &Value, directory: &Path) -> Result<Program> {
    let pinned = summary::challenge_sha256_in(directory)?;
    let valid = report.as_object().is_some_and(|object| {
        object.get("status").and_then(Value::as_str) == Some("model_proved_python_sampled")
            && object.get("challenge").and_then(Value::as_str) == Some(pinned.as_str())
            && object.get("program").is_some_and(Value::is_array)
    });
    if !valid {
        return Err(CodeError::Value(
            "expected a matching verified search report".to_owned(),
        ));
    }
    let frozen = summary::contract_in(directory)?;
    let contract = serde_json::to_value(&frozen)?;
    let winner = search::synthesize(
        summary::programs(),
        summary::cases(),
        summary::check,
        &contract,
        &pinned,
        SEARCH_BUDGET,
    )?;
    if winner.status != search::SearchStatus::Candidate {
        return Err(CodeError::Value(
            "report does not match the frozen search winner".to_owned(),
        ));
    }
    let Some(winner_program) = winner.program else {
        return Err(CodeError::Value(
            "report does not match the frozen search winner".to_owned(),
        ));
    };
    let Some(reported) = report.get("program") else {
        return Err(CodeError::Value(
            "report does not match the frozen search winner".to_owned(),
        ));
    };
    if search::digest(reported)? != search::digest(&winner_program)? {
        return Err(CodeError::Value(
            "report does not match the frozen search winner".to_owned(),
        ));
    }
    Ok(winner_program)
}

/// Compare a verified report against equal shares using default bounds.
pub fn paired(report: &Value, batches: &[Vec<i64>], share: i64) -> Result<PairedReport> {
    paired_with(report, batches, share, DEFAULT_CEILING, DEFAULT_FLOOR)
}

/// Compare a verified report against equal shares with explicit bounds.
pub fn paired_with(
    report: &Value,
    batches: &[Vec<i64>],
    share: i64,
    ceiling: i64,
    floor: i64,
) -> Result<PairedReport> {
    let program = verified_program(report)?;
    paired_program(&program, batches, share, ceiling, floor)
}

/// Compare a verified report from `directory` against equal shares.
pub fn paired_in(
    report: &Value,
    batches: &[Vec<i64>],
    share: i64,
    ceiling: i64,
    floor: i64,
    directory: &Path,
) -> Result<PairedReport> {
    let program = verified_program_in(report, directory)?;
    paired_program(&program, batches, share, ceiling, floor)
}

/// Compare an already verified program against equal shares.
pub fn paired_program(
    program: &Program,
    batches: &[Vec<i64>],
    share: i64,
    ceiling: i64,
    floor: i64,
) -> Result<PairedReport> {
    if !(0 < floor && floor <= share && share <= ceiling) {
        return Err(CodeError::Value("invalid share".to_owned()));
    }
    let mut rescued = 0_i128;
    let mut losses = 0_i128;
    let mut ties = 0_i128;
    let mut before = 0_i128;
    let mut after = 0_i128;
    let mut full = 0_i128;
    let mut batches_helped = 0_i128;
    for lengths in batches {
        if lengths.is_empty() || lengths.iter().any(|&length| length < 1) {
            return Err(CodeError::Value(
                "expected positive integer lengths".to_owned(),
            ));
        }
        let max_length = lengths.iter().copied().max().unwrap_or(share);
        let upper = share.max(ceiling.min(max_length));
        let case: SummaryCase = (share, upper, lengths.clone());
        if summary::check(program, &case).is_some() {
            return Err(CodeError::Value("failed replay obligation".to_owned()));
        }
        let cap = if share == floor {
            share
        } else {
            let Some(cap) = summary::run(program, &case) else {
                return Err(CodeError::Value("failed replay obligation".to_owned()));
            };
            cap
        };
        if lengths
            .iter()
            .any(|&length| share < length && length <= cap)
        {
            add_checked(&mut batches_helped, 1)?;
        }
        for &length in lengths {
            add_checked(&mut before, i128::from(length.min(share)))?;
            add_checked(&mut after, i128::from(length.min(cap)))?;
            if length <= share {
                add_checked(&mut full, 1)?;
            }
            if share < length && length <= cap {
                add_checked(&mut rescued, 1)?;
            }
            if cap < length && length <= share {
                add_checked(&mut losses, 1)?;
            }
            if (length <= share) == (length <= cap) {
                add_checked(&mut ties, 1)?;
            }
        }
    }
    if losses != 0 || ties.checked_add(rescued).is_none_or(|total| total == 0) {
        return Err(CodeError::Value("regression or empty replay".to_owned()));
    }
    Ok(PairedReport {
        share,
        rescued: narrow(rescued)?,
        regressions: narrow(losses)?,
        ties: narrow(ties)?,
        batches_helped: narrow(batches_helped)?,
        original_full: narrow(full)?,
        before: narrow(before)?,
        after: narrow(after)?,
    })
}

/// Add a counter increment with overflow checking.
fn add_checked(total: &mut i128, amount: i128) -> Result<()> {
    *total = total
        .checked_add(amount)
        .ok_or_else(|| CodeError::Value("integer overflow".to_owned()))?;
    Ok(())
}

/// Narrow an accumulated total to a signed 64-bit count.
fn narrow(value: i128) -> Result<i64> {
    i64::try_from(value).map_err(|_| CodeError::Value("integer overflow".to_owned()))
}

/// Generate the deterministic default batch array used by the replay sweep.
pub fn default_batches() -> Result<Vec<Vec<i64>>> {
    let mut rng = PyRandom::from_seed_i64(2026);
    let mut batches = Vec::with_capacity(1000);
    for _ in 0..1000 {
        let count_width = rng
            .randbelow(14)
            .map_err(|error| CodeError::Value(error.to_string()))?;
        let count = usize::try_from(count_width + 2)
            .map_err(|_| CodeError::Value("integer overflow".to_owned()))?;
        let mut lengths = Vec::with_capacity(count);
        for _ in 0..count {
            let raw = rng
                .randbelow(30_000)
                .map_err(|error| CodeError::Value(error.to_string()))?;
            let length = i64::try_from(raw + 1)
                .map_err(|_| CodeError::Value("integer overflow".to_owned()))?;
            lengths.push(length);
        }
        batches.push(lengths);
    }
    Ok(batches)
}

/// Run the default replay sweep for a verified report.
pub fn replay_report(report: &Value) -> Result<Vec<PairedReport>> {
    let program = verified_program(report)?;
    let batches = default_batches()?;
    let mut results = Vec::with_capacity(DEFAULT_SHARES.len());
    for share in DEFAULT_SHARES {
        results.push(paired_program(
            &program,
            &batches,
            share,
            DEFAULT_CEILING,
            DEFAULT_FLOOR,
        )?);
    }
    Ok(results)
}
