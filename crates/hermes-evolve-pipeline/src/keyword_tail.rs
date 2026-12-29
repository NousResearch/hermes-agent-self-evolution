//! Exact bounded tail counts for mixed keyword holdout votes.
//!
//! The reference keeps this counter beside the skill pipeline instead of the
//! statistics crate, whose bytes pin sealed verdicts. Keyword ratios repeat
//! few distinct sums, so a bounded subset-sum histogram counts the exact
//! sign-flip tail without enumerating every assignment.

use std::collections::BTreeMap;

use hermes_evolve_gates::Fraction;
use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

/// Exact sign-flip tail for 25 to `max_n` mixed changes, or `None` if out of
/// bounds.
///
/// Keyword ratios repeat few distinct sums. `max_states` limits both work and
/// memory per vote. Unanimous changes, equal-magnitude differences, and vote
/// counts at or below 24 are handled exactly by the shared paired test, so
/// they return `None` for the caller to fall back on.
///
/// The count stays exact: differences are scaled to integers over their
/// least common denominator, and the histogram counts flipped subsets
/// bounded by the smaller side, mirroring the reference implementation.
pub fn keyword_tail(
    baseline: &[Fraction],
    evolved: &[Fraction],
    max_n: usize,
    max_states: usize,
) -> Option<f64> {
    if baseline.len() != evolved.len() {
        return None;
    }
    let diffs: Vec<BigRational> = baseline
        .iter()
        .zip(evolved)
        .filter(|(base, evolved)| *evolved != *base)
        .map(|(base, evolved)| evolved.ratio() - base.ratio())
        .collect();
    let n = diffs.len();
    if !(24 < n && n <= max_n) {
        return None;
    }
    let first = diffs[0].abs();
    if diffs.iter().all(|diff| diff.abs() == first) {
        return None;
    }
    if diffs.iter().all(Signed::is_positive) || diffs.iter().all(Signed::is_negative) {
        return None;
    }
    let mut scale = BigInt::one();
    for diff in &diffs {
        scale = scale.lcm(diff.denom());
    }
    let steps: Vec<BigInt> = diffs
        .iter()
        .map(|diff| diff.numer() * (&scale / diff.denom()))
        .collect();
    let mut losses = BigInt::zero();
    let mut gains = BigInt::zero();
    for step in &steps {
        if step.is_positive() {
            gains += step;
        } else if step.is_negative() {
            losses -= step;
        }
    }
    // Count flipped subsets summing to at most losses, via the smaller side.
    let cap = losses.clone().min(gains - BigInt::one());
    let mut counts: BTreeMap<BigInt, BigInt> = BTreeMap::new();
    counts.insert(BigInt::zero(), BigInt::one());
    let mut weights: Vec<BigInt> = steps.iter().map(Signed::abs).collect();
    weights.sort_by(|left, right| right.cmp(left));
    for weight in weights {
        let mut merged = counts.clone();
        for (value, count) in &counts {
            let target = value + &weight;
            if target <= cap {
                if !merged.contains_key(&target) && merged.len() >= max_states {
                    return None;
                }
                *merged.entry(target).or_default() += count;
            }
        }
        counts = merged;
    }
    let hits: BigInt = counts.values().sum();
    let total = BigInt::one() << n;
    let tail = if cap == losses { hits } else { &total - hits };
    BigRational::new(tail, total).to_f64()
}
