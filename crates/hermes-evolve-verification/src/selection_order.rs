//! Audit whether labeled example positions explain selection benchmark outcomes.
//!
//! A panel is a JSON object with exactly `examples` and `evaluations`, each one
//! a nonempty array of case objects with exactly `family`, `items`, and
//! `selected` fields:
//!
//! ```json
//! {"examples": [{"family": "pick", "items": ["a", "b"], "selected": ["a"]}],
//!  "evaluations": [{"family": "pick", "items": ["c", "d"], "selected": ["c"]}]}
//! ```
//!
//! Use one preselected example per family, never a best fit on evaluation data.
//! Items are unique opaque IDs in the order visible to the agent. Selection
//! order does not matter, and example positions beyond a shorter evaluation
//! list are skipped. The report contains only aggregate counts. The expected
//! number of hits under a uniform random reorder is not a significance test,
//! and a shortcut is not proof that an agent used it.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use serde_json::{Value, json};

use crate::error::{Result, VerificationError};

/// One validated example or evaluation case.
struct Case {
    family: String,
    items: Vec<String>,
    selected: BTreeSet<String>,
}

fn value_error(message: &str) -> VerificationError {
    VerificationError::Value(message.to_owned())
}

/// Parse and validate a JSON list of unique nonempty string IDs.
fn ids(value: &Value) -> Result<Vec<String>> {
    let Some(values) = value.as_array() else {
        return Err(value_error("IDs must be a list of nonempty strings"));
    };
    let Some(texts) = values.iter().map(Value::as_str).collect::<Option<Vec<_>>>() else {
        return Err(value_error("IDs must be a list of nonempty strings"));
    };
    if texts.iter().any(|text| text.is_empty()) {
        return Err(value_error("IDs must be a list of nonempty strings"));
    }
    let mut seen = BTreeSet::new();
    for text in &texts {
        if !seen.insert(*text) {
            return Err(value_error("IDs must be unique within each list"));
        }
    }
    Ok(texts.into_iter().map(str::to_owned).collect())
}

/// Return a nonempty JSON array of case objects.
fn rows(rows: &Value) -> Result<&[Value]> {
    rows.as_array()
        .filter(|rows| !rows.is_empty())
        .map(Vec::as_slice)
        .ok_or_else(|| value_error("Expected a nonempty list of cases"))
}

/// Parse and validate one JSON case object.
fn parse_case(row: &Value) -> Result<Case> {
    let Some(object) = row.as_object() else {
        return Err(value_error("Each case needs family, items and selected"));
    };
    if object.len() != 3
        || !["family", "items", "selected"]
            .iter()
            .all(|field| object.contains_key(*field))
    {
        return Err(value_error("Each case needs family, items and selected"));
    }
    let (Some(items_value), Some(selected_value), Some(family_value)) = (
        object.get("items"),
        object.get("selected"),
        object.get("family"),
    ) else {
        return Err(value_error("Each case needs family, items and selected"));
    };
    let items = ids(items_value)?;
    let selected = ids(selected_value)?;
    let Some(family) = family_value.as_str() else {
        return Err(value_error(
            "Check the family, item list and selection membership",
        ));
    };
    if family.is_empty() || items.is_empty() {
        return Err(value_error(
            "Check the family, item list and selection membership",
        ));
    }
    let item_set: BTreeSet<&str> = items.iter().map(String::as_str).collect();
    if !selected.iter().all(|id| item_set.contains(id.as_str())) {
        return Err(value_error(
            "Check the family, item list and selection membership",
        ));
    }
    Ok(Case {
        family: family.to_owned(),
        items,
        selected: selected.into_iter().collect(),
    })
}

/// Compute an exact binomial coefficient without external numeric helpers.
fn binomial(n: usize, k: usize) -> BigInt {
    let k = k.min(n.saturating_sub(k));
    let mut result = BigInt::one();
    for step in 0..k {
        result = result * BigInt::from(n - step) / BigInt::from(step + 1);
    }
    result
}

/// Significant bits in a binary64 significand.
const SIGNIFICAND_BITS: u32 = 53;
/// The leading bit a normal binary64 significand carries but does not store.
const HIDDEN_BIT: u64 = 1 << 52;
/// Bias added to the exponent of a normal binary64 value.
const EXPONENT_BIAS: i64 = 1023;
/// Exponent of the largest positive normal binary64 value, `2^1023`.
const MAX_NORMAL_EXPONENT: i64 = EXPONENT_BIAS;
/// Exponent of the smallest positive normal binary64 value, `2^-1022`.
const MIN_NORMAL_EXPONENT: i64 = 1 - EXPONENT_BIAS;
/// Exponent of the smallest positive subnormal binary64 value, `2^-1074`.
const MIN_SUBNORMAL_EXPONENT: i64 = MIN_NORMAL_EXPONENT - 52;

/// Round an exact rational to the nearest `f64`, ties to even.
///
/// Both integers stay exact throughout: one scaled integer division yields a
/// 53-bit significand and a remainder, and only that remainder decides the
/// last bit. No intermediate binary value is rounded first, so this is the
/// IEEE 754 round-to-nearest-even result at every magnitude, including
/// subnormal values whose significand shrinks below 53 bits down to
/// `2^-1074`. A magnitude that rounds to `2^1024` or beyond is infinite.
fn big_rational_to_f64_nearest_even(rational: &BigRational) -> f64 {
    let magnitude =
        ratio_to_f64_nearest_even(rational.numer().magnitude(), rational.denom().magnitude());
    if rational.is_negative() {
        -magnitude
    } else {
        magnitude
    }
}

/// Round the positive ratio `numerator / denominator` to the nearest `f64`.
fn ratio_to_f64_nearest_even(numerator: &BigUint, denominator: &BigUint) -> f64 {
    if numerator.is_zero() {
        return 0.0;
    }
    // The ratio lies in `[2^exponent, 2^(exponent + 1)`.
    #[allow(clippy::cast_possible_wrap)]
    let width = numerator.bits() as i64 - denominator.bits() as i64;
    let mut exponent = if reaches_power(numerator, denominator, width) {
        width
    } else {
        width - 1
    };
    if exponent < MIN_NORMAL_EXPONENT {
        // A subnormal value is a whole multiple of `2^-1074`, and so is its
        // bit pattern: one rounding at that scale gives the nearest one.
        let units = rounded_scaled(numerator, denominator, -MIN_SUBNORMAL_EXPONENT);
        return f64::from_bits(units);
    }
    let places = i64::from(SIGNIFICAND_BITS - 1) - exponent;
    let mut significand = rounded_scaled(numerator, denominator, places);
    if significand == HIDDEN_BIT << 1 {
        // Rounding carried into a new leading bit.
        significand >>= 1;
        exponent += 1;
    }
    if exponent > MAX_NORMAL_EXPONENT {
        return f64::INFINITY;
    }
    #[allow(clippy::cast_sign_loss)]
    let biased = (exponent + EXPONENT_BIAS) as u64;
    f64::from_bits((biased << (SIGNIFICAND_BITS - 1)) | (significand - HIDDEN_BIT))
}

/// Whether `numerator / denominator` is at least `2^exponent`.
fn reaches_power(numerator: &BigUint, denominator: &BigUint, exponent: i64) -> bool {
    let places = shift_places(exponent);
    if exponent >= 0 {
        numerator >= &(denominator << places)
    } else {
        &(numerator << places) >= denominator
    }
}

/// The shift that scales by `2^exponent`, as a nonnegative count.
fn shift_places(exponent: i64) -> usize {
    usize::try_from(exponent.unsigned_abs()).unwrap_or(usize::MAX)
}

/// Round `numerator * 2^places / denominator` to the nearest integer, with
/// halfway cases rounded to the even neighbor.
///
/// The caller keeps the exact value within `[0, 2^53]`, so the result fits a
/// `u64`.
fn rounded_scaled(numerator: &BigUint, denominator: &BigUint, places: i64) -> u64 {
    let places_to_shift = shift_places(places);
    let (dividend, divisor): (Cow<'_, BigUint>, Cow<'_, BigUint>) = if places >= 0 {
        (
            Cow::Owned(numerator << places_to_shift),
            Cow::Borrowed(denominator),
        )
    } else {
        (
            Cow::Borrowed(numerator),
            Cow::Owned(denominator << places_to_shift),
        )
    };
    let quotient = &*dividend / &*divisor;
    let remainder = &*dividend % &*divisor;
    let up = match (remainder << 1u32).cmp(&divisor) {
        Ordering::Greater => true,
        Ordering::Equal => quotient.bit(0),
        Ordering::Less => false,
    };
    let rounded = if up {
        quotient + BigUint::one()
    } else {
        quotient
    };
    u64::try_from(&rounded).unwrap_or(u64::MAX)
}

/// The chance that a uniform reorder keeps exactly the `selected` example
/// positions: `1 / binomial(items, selected)` rounded once, like Python's
/// `1 / math.comb(n, k)`.
fn chance(items: usize, selected: usize) -> f64 {
    big_rational_to_f64_nearest_even(&BigRational::new(BigInt::one(), binomial(items, selected)))
}

/// Sum finite floats exactly, then round once like `math.fsum`.
fn fsum(values: &[f64]) -> Result<f64> {
    let mut total = BigRational::zero();
    for value in values {
        let Some(rational) = BigRational::from_float(*value) else {
            return Err(value_error("selection chance is not finite"));
        };
        total += rational;
    }
    let sum = big_rational_to_f64_nearest_even(&total);
    if sum.is_finite() {
        Ok(sum)
    } else {
        Err(value_error("selection chance total is not finite"))
    }
}

/// Audit labeled example positions against evaluation selections.
///
/// `examples` and `evaluations` must each be a nonempty JSON array of case
/// objects with exactly `family`, `items`, and `selected` fields. Items must be
/// unique nonempty strings in visible order, selected IDs must be a subset of
/// items, and selection order is ignored. Each example family may appear once.
/// Every evaluation family must have exactly one matching example.
///
/// The report holds `cases`, `hits`, `reversed_hits`, `trivial_targets`,
/// `nontrivial_hits`, and `expected_shuffled_hits`. Example positions beyond a
/// shorter evaluation item list are skipped. A chance is counted only when the
/// number of surviving example positions equals the number of selected items,
/// because each `k`-subset is equally likely after a uniform reorder.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for malformed rows, duplicate IDs,
/// an empty item list, an empty or duplicate example family, a selection that
/// is not a subset of its items, or an evaluation family without an example.
/// Error messages never echo item IDs.
pub fn audit(examples: &Value, evaluations: &Value) -> Result<Value> {
    let mut positions: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for row in rows(examples)? {
        let case = parse_case(row)?;
        if positions.contains_key(&case.family) {
            return Err(value_error("Use exactly one example per family"));
        }
        let selected: BTreeSet<&str> = case.selected.iter().map(String::as_str).collect();
        let indices = case
            .items
            .iter()
            .enumerate()
            .filter(|(_, item)| selected.contains(item.as_str()))
            .map(|(index, _)| index)
            .collect();
        positions.insert(case.family, indices);
    }

    let evaluation_rows = rows(evaluations)?;
    let case_count = evaluation_rows.len();
    let mut hits = 0_usize;
    let mut reversed_hits = 0_usize;
    let mut trivial_targets = 0_usize;
    let mut nontrivial_hits = 0_usize;
    let mut chances = Vec::with_capacity(case_count);
    for row in evaluation_rows {
        let case = parse_case(row)?;
        let Some(template) = positions.get(&case.family) else {
            return Err(value_error("Missing example for an evaluation family"));
        };
        let indices: Vec<usize> = template
            .iter()
            .copied()
            .filter(|index| *index < case.items.len())
            .collect();
        let selected: BTreeSet<&str> = case.selected.iter().map(String::as_str).collect();
        let predicted: BTreeSet<&str> = indices
            .iter()
            .filter_map(|index| case.items.get(*index).map(String::as_str))
            .collect();
        let hit = predicted == selected;
        let reversed: BTreeSet<&str> = indices
            .iter()
            .filter_map(|index| {
                let reverse_index = case.items.len().checked_sub(*index + 1)?;
                case.items.get(reverse_index).map(String::as_str)
            })
            .collect();
        hits += usize::from(hit);
        reversed_hits += usize::from(reversed == selected);
        let size = selected.len();
        if case.selected.is_empty() || size == case.items.len() {
            trivial_targets += 1;
        } else {
            nontrivial_hits += usize::from(hit);
        }
        let chance = if indices.len() == size {
            chance(case.items.len(), size)
        } else {
            0.0
        };
        chances.push(chance);
    }
    let expected_shuffled_hits = fsum(&chances)?;
    Ok(json!({
        "cases": case_count,
        "hits": hits,
        "reversed_hits": reversed_hits,
        "trivial_targets": trivial_targets,
        "nontrivial_hits": nontrivial_hits,
        "expected_shuffled_hits": expected_shuffled_hits,
    }))
}

/// Audit a complete panel with exactly `examples` and `evaluations`.
///
/// This is the JSON document entry point used by the command-line surface.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when the panel is not an object with
/// exactly those two fields, or with any error from [`audit`].
pub fn audit_panel(panel: &Value) -> Result<Value> {
    let Some(object) = panel.as_object() else {
        return Err(value_error("Expected examples and evaluations"));
    };
    if object.len() != 2 || !object.contains_key("examples") || !object.contains_key("evaluations")
    {
        return Err(value_error("Expected examples and evaluations"));
    }
    let (Some(examples), Some(evaluations)) = (object.get("examples"), object.get("evaluations"))
    else {
        return Err(value_error("Expected examples and evaluations"));
    };
    audit(examples, evaluations)
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::One;

    use super::{big_rational_to_f64_nearest_even, binomial, chance, fsum};

    /// `significand * 2^exponent` as an exact rational.
    fn scaled(significand: u128, exponent: usize) -> BigRational {
        BigRational::new(BigInt::from(significand) << exponent, BigInt::one())
    }

    /// `numerator / 2^exponent` as an exact rational.
    fn over_power_of_two(numerator: u128, exponent: usize) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::one() << exponent)
    }

    #[test]
    fn binomial_matches_known_values_and_symmetry() {
        assert_eq!(binomial(0, 0), BigInt::from(1));
        assert_eq!(binomial(4, 2), BigInt::from(6));
        assert_eq!(binomial(5, 0), BigInt::from(1));
        assert_eq!(binomial(5, 5), BigInt::from(1));
        assert_eq!(binomial(10, 3), BigInt::from(120));
        for n in 0..20 {
            for k in 0..=n {
                assert_eq!(binomial(n, k), binomial(n, n - k));
            }
        }
    }

    #[test]
    fn reciprocal_rounds_once_like_python_true_division() {
        // `math.fsum([1 / math.comb(57, 25)])` is `1.007102866544004e-16`.
        assert_eq!(chance(57, 25).to_bits(), 0x3c9d_071b_8759_63ed);
        // `math.fsum([1 / math.comb(1075, 537)])` is the subnormal `1.04e-322`.
        assert_eq!(chance(1075, 537).to_bits(), 0x0000_0000_0000_0015);
        assert_eq!(chance(1, 0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(chance(4, 2).to_bits(), 0x3fc5_5555_5555_5555);
    }

    #[test]
    fn nearest_rounding_breaks_ties_to_the_even_significand() {
        // Halfway between 1 and its odd upper neighbor rounds back to 1.
        let below = over_power_of_two((1 << 53) + 1, 53);
        assert_eq!(
            big_rational_to_f64_nearest_even(&below).to_bits(),
            1.0_f64.to_bits()
        );
        // Halfway between the odd `1 + 2^-52` and the even `1 + 2^-51`.
        let above = over_power_of_two((1 << 53) + 3, 53);
        assert_eq!(
            big_rational_to_f64_nearest_even(&above).to_bits(),
            0x3ff0_0000_0000_0002
        );
        // Rounding up may carry into a new leading bit.
        let carry = over_power_of_two((1 << 54) - 1, 53);
        assert_eq!(
            big_rational_to_f64_nearest_even(&carry).to_bits(),
            2.0_f64.to_bits()
        );
        // The sign is applied after the magnitude is rounded.
        let negative = BigRational::new(
            -BigInt::from((1_u128 << 53) + 3),
            BigInt::from(1_u128 << 53),
        );
        assert_eq!(
            big_rational_to_f64_nearest_even(&negative).to_bits(),
            0xbff0_0000_0000_0002
        );
        assert_eq!(
            big_rational_to_f64_nearest_even(&BigRational::from_integer(BigInt::from(0))).to_bits(),
            0.0_f64.to_bits()
        );
    }

    #[test]
    fn nearest_rounding_keeps_subnormal_exponents() {
        // Halfway values on both sides of the smallest normal round to it.
        let under = over_power_of_two((1 << 53) - 1, 1075);
        let over = over_power_of_two((1 << 53) + 1, 1075);
        assert_eq!(
            big_rational_to_f64_nearest_even(&under).to_bits(),
            0x0010_0000_0000_0000
        );
        assert_eq!(
            big_rational_to_f64_nearest_even(&over).to_bits(),
            0x0010_0000_0000_0000
        );
        let exact = over_power_of_two((1 << 53) + 2, 1075);
        assert_eq!(
            big_rational_to_f64_nearest_even(&exact).to_bits(),
            0x0010_0000_0000_0001
        );
        // Half a smallest subnormal rounds to zero; one and a half units and
        // two and a half units round to two units; three and a half to four.
        for (numerator, bits) in [(1_u128, 0_u64), (3, 2), (5, 2), (7, 4)] {
            let value = over_power_of_two(numerator, 1075);
            assert_eq!(
                big_rational_to_f64_nearest_even(&value).to_bits(),
                bits,
                "{numerator}/2^1075"
            );
        }
        let tiny = over_power_of_two(1, 1076);
        assert_eq!(
            big_rational_to_f64_nearest_even(&tiny).to_bits(),
            0.0_f64.to_bits()
        );
    }

    #[test]
    fn nearest_rounding_rounds_the_largest_values_to_infinity() {
        // The largest finite value, the value one unit below it, the tie that
        // rounds up to `2^1024`, and `2^1024` itself.
        let largest = scaled((1 << 54) - 2, 970);
        assert_eq!(
            big_rational_to_f64_nearest_even(&largest).to_bits(),
            0x7fef_ffff_ffff_ffff
        );
        let lower = scaled((1 << 54) - 3, 970);
        assert_eq!(
            big_rational_to_f64_nearest_even(&lower).to_bits(),
            0x7fef_ffff_ffff_fffe
        );
        for tie in [scaled((1 << 54) - 1, 970), scaled(1 << 54, 970)] {
            assert!(big_rational_to_f64_nearest_even(&tie).is_infinite());
        }
        let third = BigRational::new(BigInt::from(1), BigInt::from(3));
        assert_eq!(
            big_rational_to_f64_nearest_even(&third).to_bits(),
            0x3fd5_5555_5555_5555
        );
    }

    #[test]
    fn accurate_sum_rounds_once() {
        let bits = |values: &[f64]| fsum(values).ok().map(f64::to_bits);
        assert_eq!(bits(&[]), Some(0.0_f64.to_bits()));
        // `math.fsum([0.1, 0.2, 0.3])` and `math.fsum([1e16, 1.0, 1.0])`.
        assert_eq!(bits(&[0.1, 0.2, 0.3]), Some(0x3fe3_3333_3333_3333));
        assert_eq!(bits(&[1.0e16, 1.0, 1.0]), Some(0x4341_c379_37e0_8001));
        // Each chance is rounded before it is summed, exactly as Python does.
        let wide = chance(57, 25);
        let narrow = chance(1075, 537);
        assert_eq!(bits(&[wide; 3]), Some(0x3cb5_c554_a583_0af2));
        assert_eq!(bits(&[narrow, narrow]), Some(0x0000_0000_0000_002a));
        assert_eq!(bits(&[wide, narrow, wide]), Some(0x3cad_071b_8759_63ed));
        // The exact sum of the rounded terms decides the last bit.
        let tie = 2.0_f64.powi(-53);
        assert_eq!(bits(&[1.0, tie]), Some(1.0_f64.to_bits()));
        assert_eq!(bits(&[1.0, 2.0 * tie, tie]), Some(0x3ff0_0000_0000_0002));
        assert!(fsum(&[f64::NAN]).is_err());
        assert!(fsum(&[f64::INFINITY]).is_err());
    }
}
