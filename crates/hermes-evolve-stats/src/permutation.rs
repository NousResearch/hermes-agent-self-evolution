//! Small, dependency-free statistics for comparing baseline versus evolved
//! scores.

use hermes_evolve_core::pyrand::PyRandom;
use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use crate::error::{Result, StatsError};

/// Smallest positive float, the floor for reported p-values.
const SMALLEST_POSITIVE: f64 = f64::from_bits(1);

/// Options for the paired permutation test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairedPermutationOptions {
    /// Maximum number of non-zero differences enumerated exhaustively.
    pub exact_max_n: usize,
    /// Monte Carlo sample count used above the exact cutoff.
    pub samples: usize,
    /// Seed for the Monte Carlo generator.
    pub seed: i64,
}

impl Default for PairedPermutationOptions {
    fn default() -> Self {
        Self {
            exact_max_n: 16,
            samples: 20_000,
            seed: 0,
        }
    }
}

const MAX_EXACT_ENUMERATION_N: usize = 26;

fn validate_options(opts: PairedPermutationOptions) -> Result<()> {
    if opts.samples == 0 || opts.samples.checked_add(1).is_none() {
        return Err(StatsError::Value(
            "Monte Carlo sample count must be positive and non-overflowing".to_owned(),
        ));
    }
    Ok(())
}

fn permutation_decision(
    abs_diffs: &[BigInt],
    observed: &BigInt,
    n: usize,
    opts: PairedPermutationOptions,
) -> Result<f64> {
    if n <= opts.exact_max_n {
        if n > MAX_EXACT_ENUMERATION_N {
            return Err(StatsError::Value(format!(
                "exact enumeration supports at most {MAX_EXACT_ENUMERATION_N} differences"
            )));
        }
        Ok(exact_pvalue(abs_diffs, observed, n))
    } else {
        monte_carlo_pvalue(abs_diffs, observed, opts)
    }
}

/// One-sided p-value that `evolved` scores higher than `baseline`.
///
/// Paired sign-flip randomization test on per-example differences: under
/// the null hypothesis each difference is equally likely to have either
/// sign. For up to 8192 nonzero differences of equal magnitude, count
/// the exact binomial tail (floored at the smallest positive float).
/// Otherwise enumerate up to `opts.exact_max_n` non-zero differences and
/// use seeded Monte Carlo above that. Returns 1.0 when there is no
/// evidence (no pairs, or every difference is zero).
///
/// # Errors
///
/// Returns [`StatsError::Value`] when the sequences differ in length,
/// contain non-finite scores, or when the difference magnitudes overflow
/// the floating point range.
///
/// With tiny holdout sets the smallest attainable p-value is 2^-n, so a
/// 3-example holdout can never reach p < 0.05 — that is the honest answer,
/// not a bug: grow the holdout set to make claims.
pub fn paired_permutation_pvalue(
    baseline: &[f64],
    evolved: &[f64],
    opts: PairedPermutationOptions,
) -> Result<f64> {
    validate_options(opts)?;
    if baseline.len() != evolved.len() {
        return Err(StatsError::Value(
            "baseline and evolved must be the same length".to_owned(),
        ));
    }
    if !baseline.iter().chain(evolved).copied().all(f64::is_finite) {
        return Err(StatsError::Value("paired scores must be finite".to_owned()));
    }
    let diffs: Vec<f64> = baseline
        .iter()
        .zip(evolved)
        .map(|(base, evolved)| evolved - base)
        .filter(|diff| *diff != 0.0)
        .collect();
    if diffs.is_empty() {
        return Ok(1.0);
    }
    let mut magnitude = 0.0_f64;
    for diff in &diffs {
        magnitude += diff.abs();
    }
    if !magnitude.is_finite() {
        return Err(StatsError::Value(
            "paired score differences must have finite total magnitude".to_owned(),
        ));
    }
    let n = diffs.len();
    // The observed sum is an endpoint: only the all-positive assignment
    // attains the maximum, and every assignment reaches at least the minimum.
    if diffs.iter().all(|&diff| diff > 0.0) {
        return Ok(neg_pow2_floored(n));
    }
    if diffs.iter().all(|&diff| diff < 0.0) {
        return Ok(1.0);
    }
    let first = diffs[0].abs().to_bits();
    if n <= 8192 && diffs.iter().all(|diff| diff.abs().to_bits() == first) {
        // Equal magnitudes: the sign-flip statistic is binomial.
        return Ok(equal_magnitude_pvalue(&diffs, n));
    }
    let weights = scaled_weights(&diffs);
    let observed: BigInt = weights.iter().sum();
    let abs_diffs: Vec<BigInt> = weights.iter().map(Signed::abs).collect();
    permutation_decision(&abs_diffs, &observed, n, opts)
}

/// One-sided paired sign-flip test over exact rational scores.
///
/// Differences, unit means, and tie detection stay rational until the p-value is
/// converted to `f64` for reporting.
///
/// # Errors
///
/// Returns [`StatsError::Value`] when the sequences differ in length.
pub fn paired_permutation_pvalue_exact(
    baseline: &[BigRational],
    evolved: &[BigRational],
    opts: PairedPermutationOptions,
) -> Result<f64> {
    validate_options(opts)?;
    if baseline.len() != evolved.len() {
        return Err(StatsError::Value(
            "baseline and evolved must be the same length".to_owned(),
        ));
    }
    let diffs: Vec<BigRational> = baseline
        .iter()
        .zip(evolved)
        .map(|(base, evolved)| evolved - base)
        .filter(|diff| !diff.is_zero())
        .collect();
    if diffs.is_empty() {
        return Ok(1.0);
    }
    let n = diffs.len();
    // Exact endpoint: a unanimous gain has a single maximal sign assignment,
    // while a unanimous loss is reached by every assignment.
    if diffs.iter().all(Signed::is_positive) {
        return Ok(neg_pow2_floored(n));
    }
    if diffs.iter().all(Signed::is_negative) {
        return Ok(1.0);
    }
    let first = diffs[0].abs();
    if n <= 8192 && diffs.iter().all(|diff| diff.abs() == first) {
        let directions: Vec<f64> = diffs
            .iter()
            .map(|diff| if diff.is_positive() { 1.0 } else { -1.0 })
            .collect();
        return Ok(equal_magnitude_pvalue(&directions, n));
    }
    let weights = scaled_rational_weights(&diffs);
    let observed: BigInt = weights.iter().sum();
    let abs_diffs: Vec<BigInt> = weights.iter().map(Signed::abs).collect();
    permutation_decision(&abs_diffs, &observed, n, opts)
}

/// Scale signed rational differences to integers over their common denominator.
fn scaled_rational_weights(diffs: &[BigRational]) -> Vec<BigInt> {
    let mut scale = BigInt::one();
    for diff in diffs {
        scale = scale.lcm(diff.denom());
    }
    diffs
        .iter()
        .map(|diff| diff.numer() * (&scale / diff.denom()))
        .collect()
}

/// Convenience wrapper with the default options.
///
/// # Errors
///
/// Mirrors [`paired_permutation_pvalue`].
pub fn paired_permutation_pvalue_default(baseline: &[f64], evolved: &[f64]) -> Result<f64> {
    paired_permutation_pvalue(baseline, evolved, PairedPermutationOptions::default())
}

/// Exact `2^-n`, floored at the smallest positive subnormal.
///
/// Builds the IEEE-754 bit pattern directly because `powi(-n)` computes
/// `1.0 / 2f64.powi(n)` and therefore loses every subnormal from `2^-1023`
/// through `2^-1074` when the positive power overflows.
fn neg_pow2_floored(n: usize) -> f64 {
    if n >= 1074 {
        SMALLEST_POSITIVE
    } else if n >= 1023 {
        f64::from_bits(1_u64 << (1074 - n))
    } else {
        f64::from_bits(((1023 - n) as u64) << 52)
    }
}

/// Exact binomial tail for differences that all share one magnitude.
///
/// k wins score (2k - n) times the magnitude, so the tail is counted by
/// recurrence, bounding bigint work and avoiding float underflow.
fn equal_magnitude_pvalue(diffs: &[f64], n: usize) -> f64 {
    let wins = diffs.iter().filter(|diff| **diff > 0.0).count();
    let total = BigInt::one() << n;
    let mut term = BigInt::one();
    let mut tail = BigInt::zero();
    let count = wins.min(n - wins + 1);
    for i in 0..count {
        tail += &term;
        term = term * BigInt::from(n - i) / BigInt::from(i + 1);
    }
    let hits = if wins > n / 2 { tail } else { &total - tail };
    BigRational::new(hits, total)
        .to_f64()
        .unwrap_or(0.0)
        .max(SMALLEST_POSITIVE)
}

/// Scaled integer weights for the exact sign-flip enumeration.
///
/// Binary floats have power-of-two denominators, so every finite
/// difference converts exactly once a common scale is fixed.
fn scaled_weights(diffs: &[f64]) -> Vec<BigInt> {
    let mut scale = BigInt::one();
    for diff in diffs {
        let ratio = BigRational::from_float(*diff).unwrap_or_else(BigRational::zero);
        scale = scale.lcm(ratio.denom());
    }
    diffs
        .iter()
        .map(|diff| {
            // Finite differences always convert exactly.
            let ratio = BigRational::from_float(*diff).unwrap_or_else(BigRational::zero);
            ratio.numer() * (&scale / ratio.denom())
        })
        .collect()
}

/// Exhaustive sign-flip enumeration with bounded meet-in-the-middle storage.
fn exact_pvalue(abs_diffs: &[BigInt], observed: &BigInt, n: usize) -> f64 {
    // Flipping a subset from all-positive subtracts twice its weight.
    // Count every subset (including ties); the bound is always even because
    // sum(abs) - sum(weights) collapses to twice the negative weights.
    let sum_abs: BigInt = abs_diffs.iter().sum();
    let limit = (sum_abs - observed) >> 1;
    let mid = n / 2;
    let mut right = subset_sums(&abs_diffs[mid..]);
    right.sort();
    let mut hits = BigInt::zero();
    for partial in subset_sums(&abs_diffs[..mid]) {
        let bound = &limit - partial;
        hits += BigInt::from(right.partition_point(|value| value <= &bound));
    }
    BigRational::new(hits, BigInt::one() << n)
        .to_f64()
        .unwrap_or(0.0)
}

/// All subset sums, in enumeration order.
fn subset_sums(weights: &[BigInt]) -> Vec<BigInt> {
    let mut sums = vec![BigInt::zero()];
    for weight in weights {
        let mut grown = Vec::with_capacity(sums.len());
        for sum in &sums {
            grown.push(sum + weight);
        }
        sums.append(&mut grown);
    }
    sums
}

/// Seeded Monte Carlo estimate above the exact cutoff.
fn monte_carlo_pvalue(
    abs_diffs: &[BigInt],
    observed: &BigInt,
    opts: PairedPermutationOptions,
) -> Result<f64> {
    let mut rng = PyRandom::from_seed_i64(opts.seed);
    let mut hits: u64 = 0;
    for _ in 0..opts.samples {
        let mut total = BigInt::zero();
        for weight in abs_diffs {
            if rng.random() < 0.5 {
                total += weight;
            } else {
                total -= weight;
            }
        }
        if total >= *observed {
            hits = hits
                .checked_add(1)
                .ok_or_else(|| StatsError::Value("Monte Carlo hit count overflow".to_owned()))?;
        }
    }
    // +1 smoothing keeps a Monte Carlo estimate from reporting exactly 0.
    let hits = hits
        .checked_add(1)
        .ok_or_else(|| StatsError::Value("Monte Carlo hit count overflow".to_owned()))?;
    let samples = opts
        .samples
        .checked_add(1)
        .ok_or_else(|| StatsError::Value("Monte Carlo sample count overflow".to_owned()))?;
    Ok(smoothed_rate(hits, samples))
}

/// Correctly rounded (hits)/(samples) for counts that convert exactly.
#[allow(clippy::cast_precision_loss)]
fn smoothed_rate(hits: u64, samples: usize) -> f64 {
    (hits as f64) / (samples as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_sampling_and_exact_bounds_fail_closed() {
        let base = vec![0.0; 27];
        let evolved = (0..27)
            .map(|index| {
                if index == 0 {
                    -0.5
                } else {
                    f64::from(index) + 0.25
                }
            })
            .collect::<Vec<_>>();
        for samples in [0, usize::MAX] {
            assert!(
                paired_permutation_pvalue(
                    &base,
                    &evolved,
                    PairedPermutationOptions {
                        samples,
                        ..PairedPermutationOptions::default()
                    }
                )
                .is_err()
            );
        }
        assert!(
            paired_permutation_pvalue(
                &base,
                &evolved,
                PairedPermutationOptions {
                    exact_max_n: usize::MAX,
                    ..PairedPermutationOptions::default()
                }
            )
            .is_err()
        );
    }

    #[test]
    fn exact_twenty_six_pair_contract_remains_bounded() {
        let base: Vec<f64> = (0..26).map(|index| f64::from(index % 7)).collect();
        let evolved: Vec<f64> = (0..26)
            .map(|index| f64::from((index * 3) % 5) * 0.5)
            .collect();
        let result = paired_permutation_pvalue(
            &base,
            &evolved,
            PairedPermutationOptions {
                exact_max_n: 26,
                ..PairedPermutationOptions::default()
            },
        );
        assert_eq!(result.ok(), Some(0.999_942_123_889_923_1));
    }
}
