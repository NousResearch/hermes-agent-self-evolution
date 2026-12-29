//! Finite counterexample-guided synthesis over trusted, in-process functions.
//!
//! Only immutable candidate values and public cases cross the search
//! boundary. The challenge digest binds the contract, candidate order, and
//! case list before any candidate is checked.

use serde::Serialize;
use serde_json::Value;

use crate::json::canonical_digest;
use crate::{CodeError, Result};

/// Outcome status of a synthesis run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchStatus {
    /// The first candidate with no failed obligation was found.
    Candidate,
    /// Every candidate failed at least one case within the budget.
    NoSolution,
    /// The check budget was exhausted before a verdict was reached.
    Exhausted,
}

/// One recorded failed obligation with its replay witness.
#[derive(Clone, Debug, Serialize)]
pub struct SynthesisFailure<C> {
    /// Candidate that failed the obligation.
    pub program: C,
    /// Named failed obligation returned by the checker.
    pub reason: String,
    /// Index of the public case that failed.
    pub case: usize,
    /// Index of an earlier failure that previously revealed this case, if any.
    pub witness_from: Option<usize>,
}

/// Report produced by [`synthesize`].
#[derive(Clone, Debug, Serialize)]
pub struct SynthesisReport<C> {
    /// Outcome status.
    pub status: SearchStatus,
    /// Surviving candidate, present only for [`SearchStatus::Candidate`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub program: Option<C>,
    /// Number of checker calls performed.
    pub calls: u64,
    /// Failed obligations recorded so far, in discovery order.
    pub failures: Vec<SynthesisFailure<C>>,
    /// Witness case indices in discovery order, present only for a candidate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub witnesses: Option<Vec<usize>>,
    /// Expected challenge digest, present only for a candidate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub challenge: Option<String>,
}

/// Return the SHA-256 digest of the reference compact, sorted-key JSON encoding.
pub fn digest<T>(value: &T) -> Result<String>
where
    T: Serialize + ?Sized,
{
    let encoded = serde_json::to_value(value)?;
    canonical_digest(&encoded)
}

/// Check candidates in increasing cost order and return the first survivor.
///
/// The checker returns `None` for a passing case or a named failed obligation.
/// Hard cases previously discovered as witnesses are replayed first. An empty
/// candidate list, an empty case list, or a budget below one raises the
/// reference `empty search` validation error. A challenge digest mismatch
/// raises `challenge changed`. Exhausting the budget is reported as
/// [`SearchStatus::Exhausted`] and never as a successful verdict.
pub fn synthesize<C, K, R, F>(
    candidates: &[C],
    cases: &[K],
    check: F,
    contract: &Value,
    expected: &str,
    budget: i64,
) -> Result<SynthesisReport<C>>
where
    C: Clone + Serialize,
    K: Serialize,
    R: Into<String>,
    F: Fn(&C, &K) -> Option<R>,
{
    if cases.is_empty() || candidates.is_empty() || budget < 1 {
        return Err(CodeError::Value("empty search".to_owned()));
    }
    let payload = serde_json::to_value((contract, candidates, cases))?;
    if digest(&payload)? != expected {
        return Err(CodeError::Value("challenge changed".to_owned()));
    }
    let budget = u64::try_from(budget).map_err(|_| CodeError::Value("empty search".to_owned()))?;
    let mut failures: Vec<SynthesisFailure<C>> = Vec::new();
    let mut witness_order: Vec<usize> = Vec::new();
    let mut witness_at: Vec<Option<usize>> = vec![None; cases.len()];
    let mut calls: u64 = 0;

    for program in candidates {
        let mut order: Vec<usize> = Vec::with_capacity(cases.len());
        order.extend_from_slice(&witness_order);
        for (index, witness) in witness_at.iter().enumerate() {
            if witness.is_none() {
                order.push(index);
            }
        }
        let mut failed = false;
        for index in order {
            if calls >= budget {
                return Ok(SynthesisReport {
                    status: SearchStatus::Exhausted,
                    program: None,
                    calls,
                    failures,
                    witnesses: None,
                    challenge: None,
                });
            }
            calls = calls
                .checked_add(1)
                .ok_or_else(|| CodeError::Value("integer overflow".to_owned()))?;
            if let Some(reason) = check(program, &cases[index]) {
                let witness_from = witness_at[index];
                failures.push(SynthesisFailure {
                    program: program.clone(),
                    reason: reason.into(),
                    case: index,
                    witness_from,
                });
                if witness_from.is_none() {
                    let failure_index = failures
                        .len()
                        .checked_sub(1)
                        .ok_or_else(|| CodeError::Value("integer overflow".to_owned()))?;
                    witness_at[index] = Some(failure_index);
                    witness_order.push(index);
                }
                failed = true;
                break;
            }
        }
        if !failed {
            return Ok(SynthesisReport {
                status: SearchStatus::Candidate,
                program: Some(program.clone()),
                calls,
                failures,
                witnesses: Some(witness_order),
                challenge: Some(expected.to_owned()),
            });
        }
    }
    Ok(SynthesisReport {
        status: SearchStatus::NoSolution,
        program: None,
        calls,
        failures,
        witnesses: None,
        challenge: None,
    })
}
