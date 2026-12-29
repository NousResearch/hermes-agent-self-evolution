//! Checked exact rational arithmetic over signed 128-bit integers.
//!
//! Values mirror the exact decimal accounting of the reference receipts while
//! failing closed whenever a numerator, denominator or intermediate product
//! leaves the supported range.

use std::cmp::Ordering;

use serde_json::Number;

use crate::error::{InstrumentsError, Result};

/// Maximum power of ten that still fits a signed 128-bit integer.
const MAX_POWER: u32 = 38;

/// Reduced fraction with a strictly positive denominator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Ratio {
    /// Signed numerator.
    num: i128,
    /// Positive denominator.
    den: i128,
}

impl Ratio {
    /// Additive identity.
    pub(crate) const fn zero() -> Self {
        Self { num: 0, den: 1 }
    }

    /// Exact integer as a fraction over one.
    pub(crate) const fn from_int(value: i128) -> Self {
        Self { num: value, den: 1 }
    }

    /// Construct a reduced fraction, failing closed on overflow.
    pub(crate) fn new(num: i128, den: i128) -> Result<Self> {
        if den == 0 {
            return Err(InstrumentsError::Value("division by zero".to_owned()));
        }
        let num = if den < 0 {
            num.checked_neg().ok_or_else(ratio_overflow)?
        } else {
            num
        };
        let den = if den < 0 {
            den.checked_neg().ok_or_else(ratio_overflow)?
        } else {
            den
        };
        if num == 0 {
            return Ok(Self::zero());
        }
        let common = gcd(num.unsigned_abs(), den.unsigned_abs());
        let numerator = scale_down(num, common)?;
        let denominator =
            i128::try_from(den.unsigned_abs() / common).map_err(|_| ratio_overflow())?;
        Ok(Self {
            num: numerator,
            den: denominator,
        })
    }

    /// Build an exact fraction from a JSON number's decimal representation.
    pub(crate) fn from_json_number(number: &Number) -> Result<Self> {
        if let Some(signed) = number.as_i64() {
            return Ok(Self::from_int(i128::from(signed)));
        }
        if let Some(unsigned) = number.as_u64() {
            return Ok(Self::from_int(i128::from(unsigned)));
        }
        let Some(value) = number.as_f64() else {
            return Err(InstrumentsError::Value("invalid numeric value".to_owned()));
        };
        Self::from_f64(value)
    }

    /// Build an exact fraction from a finite floating point number using its
    /// shortest round-trip decimal representation.
    pub(crate) fn from_f64(value: f64) -> Result<Self> {
        if !value.is_finite() {
            return Err(InstrumentsError::Value("invalid numeric value".to_owned()));
        }
        if value == 0.0 {
            return Ok(Self::zero());
        }
        let scientific = format!("{value:e}");
        Self::from_decimal_str(&scientific)
    }

    /// Parse a decimal literal with an optional exponent into an exact fraction.
    fn from_decimal_str(text: &str) -> Result<Self> {
        let invalid = || InstrumentsError::Value("invalid numeric value".to_owned());
        let (base, exponent_text) = match text.split_once(['e', 'E']) {
            Some((base, exponent)) => (base, exponent),
            None => (text, ""),
        };
        let exponent = if exponent_text.is_empty() {
            0_i64
        } else {
            let cleaned = exponent_text.strip_prefix('+').unwrap_or(exponent_text);
            cleaned.parse::<i64>().map_err(|_| invalid())?
        };
        let (negative, magnitude) = match base.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, base.strip_prefix('+').unwrap_or(base)),
        };
        let (integral, fractional) = match magnitude.split_once('.') {
            Some((integral, fractional)) => (integral, fractional),
            None => (magnitude, ""),
        };
        if integral.is_empty() && fractional.is_empty() {
            return Err(invalid());
        }
        if !integral.bytes().all(|byte| byte.is_ascii_digit())
            || !fractional.bytes().all(|byte| byte.is_ascii_digit())
        {
            return Err(invalid());
        }
        let mut digits = String::with_capacity(integral.len() + fractional.len());
        digits.push_str(integral);
        digits.push_str(fractional);
        let digits = digits.trim_start_matches('0');
        if digits.is_empty() {
            return Ok(Self::zero());
        }
        let mantissa = digits.parse::<i128>().map_err(|_| ratio_overflow())?;
        let fractional_len = i64::try_from(fractional.len()).map_err(|_| ratio_overflow())?;
        let scale = exponent
            .checked_sub(fractional_len)
            .ok_or_else(ratio_overflow)?;
        let signed = if negative {
            mantissa.checked_neg().ok_or_else(ratio_overflow)?
        } else {
            mantissa
        };
        if scale >= 0 {
            let power = u32::try_from(scale).map_err(|_| ratio_overflow())?;
            let factor = power_of_ten(power)?;
            let numerator = signed.checked_mul(factor).ok_or_else(ratio_overflow)?;
            Self::new(numerator, 1)
        } else {
            let power = scale.checked_neg().ok_or_else(ratio_overflow)?;
            let power = u32::try_from(power).map_err(|_| ratio_overflow())?;
            let factor = power_of_ten(power)?;
            Self::new(signed, factor)
        }
    }

    /// Checked addition of two fractions.
    pub(crate) fn add(self, other: Self) -> Result<Self> {
        let common = gcd(self.den.unsigned_abs(), other.den.unsigned_abs());
        let left_factor = other.den / i128::try_from(common).map_err(|_| ratio_overflow())?;
        let right_factor = self.den / i128::try_from(common).map_err(|_| ratio_overflow())?;
        let left = self
            .num
            .checked_mul(left_factor)
            .ok_or_else(ratio_overflow)?;
        let right = other
            .num
            .checked_mul(right_factor)
            .ok_or_else(ratio_overflow)?;
        let numerator = left.checked_add(right).ok_or_else(ratio_overflow)?;
        let denominator = self
            .den
            .checked_mul(left_factor)
            .ok_or_else(ratio_overflow)?;
        Self::new(numerator, denominator)
    }

    /// Checked subtraction of two fractions.
    pub(crate) fn sub(self, other: Self) -> Result<Self> {
        self.add(other.neg()?)
    }

    /// Checked negation.
    pub(crate) fn neg(self) -> Result<Self> {
        let numerator = self.num.checked_neg().ok_or_else(ratio_overflow)?;
        Ok(Self {
            num: numerator,
            den: self.den,
        })
    }

    /// Checked absolute value.
    pub(crate) fn abs(self) -> Result<Self> {
        if self.num < 0 { self.neg() } else { Ok(self) }
    }

    /// Checked multiplication of two fractions.
    pub(crate) fn mul(self, other: Self) -> Result<Self> {
        let first = gcd(self.num.unsigned_abs(), other.den.unsigned_abs());
        let second = gcd(other.num.unsigned_abs(), self.den.unsigned_abs());
        let left_num = scale_down(self.num, first)?;
        let right_num = scale_down(other.num, second)?;
        let left_den = scale_down(self.den, second)?;
        let right_den = scale_down(other.den, first)?;
        let numerator = left_num.checked_mul(right_num).ok_or_else(ratio_overflow)?;
        let denominator = left_den.checked_mul(right_den).ok_or_else(ratio_overflow)?;
        Self::new(numerator, denominator)
    }

    /// Checked division of two fractions.
    pub(crate) fn div(self, other: Self) -> Result<Self> {
        if other.num == 0 {
            return Err(InstrumentsError::Value("division by zero".to_owned()));
        }
        self.mul(Self::new(other.den, other.num)?)
    }

    /// Compare two fractions exactly.
    pub(crate) fn compare(self, other: Self) -> Result<Ordering> {
        let left = self.num.checked_mul(other.den).ok_or_else(ratio_overflow)?;
        let right = other.num.checked_mul(self.den).ok_or_else(ratio_overflow)?;
        Ok(left.cmp(&right))
    }

    /// Return true when the fraction equals zero.
    pub(crate) const fn is_zero(self) -> bool {
        self.num == 0
    }

    /// Reduce to a finite `f64`, failing closed on range or precision loss
    /// outside the floating point range.
    pub(crate) fn to_f64(self) -> Result<f64> {
        let value = self.num as f64 / self.den as f64;
        if value.is_finite() {
            Ok(value)
        } else {
            Err(InstrumentsError::Value(
                "decimal result overflows float".to_owned(),
            ))
        }
    }

    /// Numerator and denominator in lowest terms.
    pub(crate) const fn parts(self) -> (i128, i128) {
        (self.num, self.den)
    }
}

/// Build a range error for rational arithmetic.
fn ratio_overflow() -> InstrumentsError {
    InstrumentsError::Value("integer arithmetic exceeds the supported range".to_owned())
}

/// Greatest common divisor of two unsigned magnitudes.
fn gcd(mut left: u128, mut right: u128) -> u128 {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left
}

/// Divide a signed value by an exact positive divisor, keeping the sign.
fn scale_down(value: i128, divisor: u128) -> Result<i128> {
    if divisor <= 1 {
        return Ok(value);
    }
    let magnitude = value.unsigned_abs() / divisor;
    if value < 0 {
        if magnitude == 1_u128 << 127 {
            Ok(i128::MIN)
        } else {
            let narrowed = i128::try_from(magnitude).map_err(|_| ratio_overflow())?;
            Ok(-narrowed)
        }
    } else {
        i128::try_from(magnitude).map_err(|_| ratio_overflow())
    }
}

/// Compute ten to a nonnegative power with checked multiplication.
fn power_of_ten(exponent: u32) -> Result<i128> {
    if exponent > MAX_POWER {
        return Err(ratio_overflow());
    }
    let mut value = 1_i128;
    for _ in 0..exponent {
        value = value.checked_mul(10).ok_or_else(ratio_overflow)?;
    }
    Ok(value)
}
