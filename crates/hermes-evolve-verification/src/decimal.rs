//! Exact decimal parsing for receipt costs and prices.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use serde_json::Value;

use crate::json::{decimal_lexeme, repr_f64};

/// Maximum number of coefficient digits accepted when parsing decimals.
pub const MAX_DECIMAL_DIGITS: usize = 4_096;
/// Maximum magnitude of the base-ten exponent accepted when parsing decimals.
pub const MAX_DECIMAL_EXPONENT: i64 = 2_000;

/// An exact finite decimal number represented as `sign * coeff * 10^exp`.
#[derive(Clone, Debug)]
pub struct Decimal {
    /// -1 for a negative nonzero value, 0 for zero, 1 for positive.
    sign: i8,
    /// Nonnegative coefficient.
    coeff: BigInt,
    /// Base-ten exponent.
    exp: i64,
}

impl Decimal {
    /// Parse a decimal literal with an optional sign, fraction, and exponent.
    pub fn parse(text: &str) -> Option<Self> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return None;
        }
        let (sign, rest) = match trimmed.as_bytes()[0] {
            b'-' => (-1_i8, &trimmed[1..]),
            b'+' => (1_i8, &trimmed[1..]),
            _ => (1_i8, trimmed),
        };
        let (base, explicit_exp) = match rest.find(['e', 'E']) {
            Some(index) => {
                let exponent_text = &rest[index + 1..];
                if exponent_text.is_empty() {
                    return None;
                }
                let stripped = exponent_text.strip_prefix('+').unwrap_or(exponent_text);
                let digits_only = stripped.strip_prefix('-').unwrap_or(stripped);
                if digits_only.is_empty() || digits_only.len() > 19 {
                    return None;
                }
                (&rest[..index], stripped.parse().ok()?)
            }
            None => (rest, 0_i64),
        };
        let (integral, fractional) = match base.split_once('.') {
            Some((whole, frac)) => (whole, frac),
            None => (base, ""),
        };
        if (integral.is_empty() && fractional.is_empty())
            || !integral.bytes().all(|byte| byte.is_ascii_digit())
            || !fractional.bytes().all(|byte| byte.is_ascii_digit())
        {
            return None;
        }
        let frac_len = i64::try_from(fractional.len()).ok()?;
        let exp = explicit_exp.checked_sub(frac_len)?;
        if !(-MAX_DECIMAL_EXPONENT..=MAX_DECIMAL_EXPONENT).contains(&exp) {
            return None;
        }
        let digit_count = integral.len().checked_add(fractional.len())?;
        if digit_count > MAX_DECIMAL_DIGITS {
            return None;
        }
        let mut digits = String::with_capacity(digit_count);
        digits.push_str(integral);
        digits.push_str(fractional);
        let coeff = if digits.is_empty() {
            BigInt::zero()
        } else {
            BigInt::parse_bytes(digits.as_bytes(), 10)?
        };
        let effective_sign = if coeff.is_zero() { 0 } else { sign };
        Some(Self {
            sign: effective_sign,
            coeff,
            exp,
        })
    }

    /// Convert a JSON value to a decimal when it is an exact number.
    ///
    /// Integer numbers and preserved decimal lexemes are exact. Floating point
    /// numbers are read through their shortest decimal representation.
    pub fn from_value(value: &Value) -> Option<Self> {
        if let Some(lexeme) = decimal_lexeme(value) {
            return Self::parse(lexeme);
        }
        let number = value.as_number()?;
        if let Some(unsigned) = number.as_u64() {
            return Some(Self {
                sign: i8::from(unsigned != 0),
                coeff: BigInt::from(unsigned),
                exp: 0,
            });
        }
        if let Some(signed) = number.as_i64() {
            let sign = match signed.cmp(&0) {
                Ordering::Less => -1_i8,
                Ordering::Equal => 0,
                Ordering::Greater => 1,
            };
            return Some(Self {
                sign,
                coeff: BigInt::from(signed).abs(),
                exp: 0,
            });
        }
        let float = number.as_f64()?;
        if !float.is_finite() {
            return None;
        }
        Self::parse(&repr_f64(float))
    }

    /// Convert a JSON value to a decimal only when it is exact.
    ///
    /// Returns `None` for a binary floating point number, whose stored value
    /// is the nearest machine number rather than the decimal a document
    /// showed. Consumers that must refuse such a number convert through
    /// this method, so every one of them draws the same line.
    pub fn from_exact_value(value: &Value) -> Option<Self> {
        is_exact_decimal_or_int(value)
            .then(|| Self::from_value(value))
            .flatten()
    }

    /// Return whether this decimal is zero.
    pub fn is_zero(&self) -> bool {
        self.coeff.is_zero()
    }

    /// Return whether this decimal is strictly negative.
    pub fn is_negative(&self) -> bool {
        self.sign < 0
    }

    /// Return the Python `Decimal.adjusted()` exponent.
    pub fn adjusted(&self) -> i128 {
        if self.coeff.is_zero() {
            i128::from(self.exp)
        } else {
            let digits = self.coeff.to_str_radix(10).len();
            let digits = i128::try_from(digits).unwrap_or(i128::MAX);
            digits - 1 + i128::from(self.exp)
        }
    }

    /// Return whether the adjusted exponent is within the supported range.
    pub fn within_precision(&self) -> bool {
        self.adjusted().abs() <= 1000
    }

    /// Convert to an exact rational number.
    pub fn to_rational(&self) -> Option<BigRational> {
        if self.coeff.is_zero() {
            return Some(BigRational::from_integer(BigInt::zero()));
        }
        if self.exp > MAX_DECIMAL_EXPONENT || self.exp < -MAX_DECIMAL_EXPONENT {
            return None;
        }
        let signed = if self.sign < 0 {
            -self.coeff.clone()
        } else {
            self.coeff.clone()
        };
        if self.exp >= 0 {
            let power = u32::try_from(self.exp).ok()?;
            Some(BigRational::from_integer(
                signed * BigInt::from(10).pow(power),
            ))
        } else {
            let power = u32::try_from(-self.exp).ok()?;
            Some(BigRational::new(signed, BigInt::from(10).pow(power)))
        }
    }

    /// Convert to a floating point value, returning infinity on overflow.
    pub fn to_f64_lossy(&self) -> f64 {
        let Some(rational) = self.to_rational() else {
            return if self.sign < 0 {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        };
        match rational.to_f64() {
            Some(float) => float,
            None => {
                if self.sign < 0 {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }
            }
        }
    }
}

impl PartialEq for Decimal {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Decimal {}

impl PartialOrd for Decimal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn compare_magnitude(left: &Decimal, right: &Decimal) -> Ordering {
    if left.coeff.is_zero() || right.coeff.is_zero() {
        return match (left.coeff.is_zero(), right.coeff.is_zero()) {
            (true, true) | (false, false) => Ordering::Equal,
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
        };
    }
    let left_adjusted = left.adjusted();
    let right_adjusted = right.adjusted();
    if left_adjusted != right_adjusted {
        return left_adjusted.cmp(&right_adjusted);
    }
    let left_digits = left.coeff.to_str_radix(10);
    let right_digits = right.coeff.to_str_radix(10);
    let width = left_digits.len().max(right_digits.len());
    let left_bytes = left_digits.as_bytes();
    let right_bytes = right_digits.as_bytes();
    for index in 0..width {
        let l = left_bytes.get(index).copied().unwrap_or(b'0');
        let r = right_bytes.get(index).copied().unwrap_or(b'0');
        match l.cmp(&r) {
            Ordering::Equal => {}
            other => return other,
        }
    }
    Ordering::Equal
}

impl Ord for Decimal {
    fn cmp(&self, other: &Self) -> Ordering {
        match self.sign.cmp(&other.sign) {
            Ordering::Equal if self.sign == 0 => Ordering::Equal,
            Ordering::Equal => {
                let magnitude = compare_magnitude(self, other);
                if self.sign > 0 {
                    magnitude
                } else {
                    match magnitude {
                        Ordering::Less => Ordering::Greater,
                        Ordering::Greater => Ordering::Less,
                        Ordering::Equal => Ordering::Equal,
                    }
                }
            }
            other => other,
        }
    }
}

/// Return whether a JSON value is an exact number.
///
/// Integers and the decimal lexemes that [`crate::json::parse_decimal`]
/// preserves are exact. A binary floating point number is not: it holds the
/// nearest machine number rather than the decimal a document showed.
pub fn is_exact_decimal_or_int(value: &Value) -> bool {
    match value {
        Value::Number(number) => number.is_i64() || number.is_u64(),
        _ => decimal_lexeme(value).is_some(),
    }
}

/// Extract an exact rational from a JSON integer or decimal value.
pub fn value_to_rational(value: &Value) -> Option<BigRational> {
    Decimal::from_value(value).and_then(|decimal| decimal.to_rational())
}

/// Parse a JSON number lexeme into a rational, used by duration handling.
pub fn lexeme_to_rational(text: &str) -> Option<BigRational> {
    Decimal::parse(text).and_then(|decimal| decimal.to_rational())
}
