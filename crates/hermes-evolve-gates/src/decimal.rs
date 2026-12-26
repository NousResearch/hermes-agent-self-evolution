//! Small, dependency-free exact decimals used by judge validation and holdout scores.

use std::cmp::Ordering;
use std::fmt;

use num_bigint::BigInt;
use num_rational::BigRational;

const MAX_DIGITS: usize = 4_096;

/// Canonical `sign * coefficient * 10^exponent` value.
#[derive(Debug, Clone)]
pub(crate) struct Decimal {
    negative: bool,
    digits: String,
    exponent: i64,
}

impl Decimal {
    pub(crate) fn zero() -> Self {
        Self {
            negative: false,
            digits: "0".to_owned(),
            exponent: 0,
        }
    }

    fn one() -> Self {
        Self {
            negative: false,
            digits: "1".to_owned(),
            exponent: 0,
        }
    }

    /// Parse finite decimals without converting through `f64`.
    ///
    /// Underscores are accepted only between digits. The grammar deliberately
    /// remains bounded to ASCII digits rather than accepting all Unicode digits.
    pub(crate) fn parse(text: &str) -> Option<Self> {
        let normalized = strip_numeric_underscores(text)?;
        let text = normalized.as_str();
        if text.is_empty() {
            return None;
        }
        let (negative, unsigned) = match text.as_bytes().first() {
            Some(b'-') => (true, &text[1..]),
            Some(b'+') => (false, &text[1..]),
            _ => (false, text),
        };
        let (base, explicit_exponent) = match unsigned.find(['e', 'E']) {
            Some(index) => {
                let exponent = unsigned.get(index + 1..)?.parse::<i64>().ok()?;
                (&unsigned[..index], exponent)
            }
            None => (unsigned, 0_i64),
        };
        let (integer, fraction) = base.split_once('.').unwrap_or((base, ""));
        if integer.is_empty() && fraction.is_empty() {
            return None;
        }
        if base.matches('.').count() > 1
            || !integer.bytes().all(|byte| byte.is_ascii_digit())
            || !fraction.bytes().all(|byte| byte.is_ascii_digit())
        {
            return None;
        }
        let len = integer.len().checked_add(fraction.len())?;
        if len > MAX_DIGITS {
            return None;
        }
        let fraction_len = i64::try_from(fraction.len()).ok()?;
        let exponent = explicit_exponent.checked_sub(fraction_len)?;
        let mut digits = String::with_capacity(len);
        digits.push_str(integer);
        digits.push_str(fraction);
        Self::canonical(negative, &digits, exponent)
    }

    pub(crate) fn from_f64(value: f64) -> Option<Self> {
        if !value.is_finite() {
            return None;
        }
        Self::parse(&value.to_string())
    }

    fn canonical(negative: bool, digits: &str, mut exponent: i64) -> Option<Self> {
        let trimmed = digits.trim_start_matches('0');
        if trimmed.is_empty() {
            return Some(Self::zero());
        }
        let mut digits = trimmed.to_owned();
        while digits.ends_with('0') {
            digits.pop();
            exponent = exponent.checked_add(1)?;
        }
        if digits.len() > MAX_DIGITS {
            return None;
        }
        Some(Self {
            negative,
            digits,
            exponent,
        })
    }

    pub(crate) fn is_negative(&self) -> bool {
        self.negative && self.digits != "0"
    }

    pub(crate) fn is_in_unit_interval(&self) -> bool {
        !self.is_negative() && self.cmp(&Self::one()) != Ordering::Greater
    }

    pub(crate) fn to_f64(&self) -> f64 {
        let sign = if self.negative { "-" } else { "" };
        format!("{sign}{}e{}", self.digits, self.exponent)
            .parse::<f64>()
            .unwrap_or(if self.negative {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            })
    }

    /// Convert the finite decimal exactly into a rational value.
    pub(crate) fn to_rational(&self) -> Option<BigRational> {
        let mut numerator = BigInt::parse_bytes(self.digits.as_bytes(), 10)?;
        if self.is_negative() {
            numerator = -numerator;
        }
        let scale = usize::try_from(self.exponent.unsigned_abs()).ok()?;
        if scale > MAX_DIGITS {
            return None;
        }
        let power = u32::try_from(scale).ok()?;
        let factor = BigInt::from(10_u8).pow(power);
        let denominator = if self.exponent >= 0 {
            numerator *= factor;
            BigInt::from(1_u8)
        } else {
            factor
        };
        Some(BigRational::new(numerator, denominator))
    }

    pub(crate) fn mul_small(&self, multiplier: u32) -> Option<Self> {
        if self.digits == "0" || multiplier == 0 {
            return Some(Self::zero());
        }
        let mut carry = 0_u64;
        let mut reversed = Vec::with_capacity(self.digits.len() + 10);
        for byte in self.digits.bytes().rev() {
            let digit = u64::from(byte.checked_sub(b'0')?);
            let product = digit
                .checked_mul(u64::from(multiplier))?
                .checked_add(carry)?;
            reversed.push(b'0' + u8::try_from(product % 10).ok()?);
            carry = product / 10;
        }
        while carry > 0 {
            reversed.push(b'0' + u8::try_from(carry % 10).ok()?);
            carry /= 10;
        }
        reversed.reverse();
        let digits = String::from_utf8(reversed).ok()?;
        Self::canonical(self.negative, &digits, self.exponent)
    }

    pub(crate) fn negated(&self) -> Self {
        let mut value = self.clone();
        if value.digits != "0" {
            value.negative = !value.negative;
        }
        value
    }

    pub(crate) fn add(&self, other: &Self) -> Option<Self> {
        if self.digits == "0" {
            return Some(other.clone());
        }
        if other.digits == "0" {
            return Some(self.clone());
        }
        let exponent = self.exponent.min(other.exponent);
        let left_shift = usize::try_from(self.exponent.checked_sub(exponent)?).ok()?;
        let right_shift = usize::try_from(other.exponent.checked_sub(exponent)?).ok()?;
        let left = shifted_digits(&self.digits, left_shift)?;
        let right = shifted_digits(&other.digits, right_shift)?;
        if self.negative == other.negative {
            return Self::canonical(self.negative, &add_magnitudes(&left, &right)?, exponent);
        }
        match compare_digits(&left, &right) {
            Ordering::Equal => Some(Self::zero()),
            Ordering::Greater => Self::canonical(
                self.negative,
                &subtract_magnitudes(&left, &right)?,
                exponent,
            ),
            Ordering::Less => Self::canonical(
                other.negative,
                &subtract_magnitudes(&right, &left)?,
                exponent,
            ),
        }
    }

    pub(crate) fn divide_by_ten(&self) -> Option<Self> {
        Self::canonical(self.negative, &self.digits, self.exponent.checked_sub(1)?)
    }

    pub(crate) fn clamp_negative_to_zero(&self) -> Self {
        if self.is_negative() {
            Self::zero()
        } else {
            self.clone()
        }
    }

    fn adjusted(&self) -> i128 {
        i128::from(self.exponent) + (self.digits.len() as i128 - 1)
    }
}

fn strip_numeric_underscores(text: &str) -> Option<String> {
    let mut normalized = String::with_capacity(text.len());
    for (index, character) in text.char_indices() {
        if character != '_' {
            normalized.push(character);
            continue;
        }
        let between_digits = index > 0
            && text.as_bytes()[index - 1].is_ascii_digit()
            && text
                .as_bytes()
                .get(index + 1)
                .is_some_and(u8::is_ascii_digit);
        if !between_digits {
            return None;
        }
    }
    Some(normalized)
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

impl Ord for Decimal {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.is_negative(), other.is_negative()) {
            (true, false) => return Ordering::Less,
            (false, true) => return Ordering::Greater,
            (false, false) | (true, true) => {}
        }
        let magnitude = match (self.digits == "0", other.digits == "0") {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => self
                .adjusted()
                .cmp(&other.adjusted())
                .then_with(|| compare_padded_digits(&self.digits, &other.digits)),
        };
        if self.is_negative() {
            magnitude.reverse()
        } else {
            magnitude
        }
    }
}

impl fmt::Display for Decimal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.negative && self.digits != "0" {
            formatter.write_str("-")?;
        }
        if self.exponent >= 0 {
            formatter.write_str(&self.digits)?;
            let zeros = usize::try_from(self.exponent).map_err(|_| fmt::Error)?;
            let rendered = zeros.min(MAX_DIGITS);
            for _ in 0..rendered {
                formatter.write_str("0")?;
            }
            return if zeros == rendered {
                Ok(())
            } else {
                Err(fmt::Error)
            };
        }
        let scale = self.exponent.unsigned_abs();
        let scale = usize::try_from(scale).map_err(|_| fmt::Error)?;
        if scale < self.digits.len() {
            let split = self.digits.len() - scale;
            let (whole, fraction) = self.digits.split_at(split);
            return write!(formatter, "{whole}.{fraction}");
        }
        formatter.write_str("0.")?;
        let zeros = scale.saturating_sub(self.digits.len());
        let rendered = zeros.min(MAX_DIGITS);
        for _ in 0..rendered {
            formatter.write_str("0")?;
        }
        if zeros != rendered {
            return Err(fmt::Error);
        }
        formatter.write_str(&self.digits)
    }
}

fn shifted_digits(digits: &str, shift: usize) -> Option<String> {
    let len = digits.len().checked_add(shift)?;
    if len > MAX_DIGITS {
        return None;
    }
    let mut output = String::with_capacity(len);
    output.push_str(digits);
    output.extend(std::iter::repeat_n('0', shift));
    Some(output)
}

fn compare_digits(left: &str, right: &str) -> Ordering {
    left.len().cmp(&right.len()).then_with(|| left.cmp(right))
}

fn compare_padded_digits(left: &str, right: &str) -> Ordering {
    let width = left.len().max(right.len());
    for index in 0..width {
        let left = left.as_bytes().get(index).copied().unwrap_or(b'0');
        let right = right.as_bytes().get(index).copied().unwrap_or(b'0');
        let ordering = left.cmp(&right);
        if ordering != Ordering::Equal {
            return ordering;
        }
    }
    Ordering::Equal
}

fn add_magnitudes(left: &str, right: &str) -> Option<String> {
    let mut carry = 0_u8;
    let mut output = Vec::with_capacity(left.len().max(right.len()) + 1);
    for index in 0..left.len().max(right.len()) {
        let left_digit = left
            .len()
            .checked_sub(index + 1)
            .and_then(|offset| left.as_bytes().get(offset))
            .copied()
            .unwrap_or(b'0');
        let right_digit = right
            .len()
            .checked_sub(index + 1)
            .and_then(|offset| right.as_bytes().get(offset))
            .copied()
            .unwrap_or(b'0');
        let sum = left_digit
            .checked_sub(b'0')?
            .checked_add(right_digit.checked_sub(b'0')?)?
            .checked_add(carry)?;
        output.push(b'0' + sum % 10);
        carry = sum / 10;
    }
    if carry > 0 {
        output.push(b'0' + carry);
    }
    output.reverse();
    String::from_utf8(output).ok()
}

fn subtract_magnitudes(left: &str, right: &str) -> Option<String> {
    let mut borrow = 0_i16;
    let mut output = Vec::with_capacity(left.len());
    for index in 0..left.len() {
        let left_digit = i16::from(
            left.as_bytes()
                .get(left.len().checked_sub(index + 1)?)?
                .checked_sub(b'0')?,
        );
        let right_digit = right
            .len()
            .checked_sub(index + 1)
            .and_then(|offset| right.as_bytes().get(offset))
            .copied()
            .unwrap_or(b'0');
        let right_digit = i16::from(right_digit.checked_sub(b'0')?);
        let mut difference = left_digit - right_digit - borrow;
        if difference < 0 {
            difference += 10;
            borrow = 1;
        } else {
            borrow = 0;
        }
        output.push(b'0' + u8::try_from(difference).ok()?);
    }
    output.reverse();
    String::from_utf8(output).ok()
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use super::Decimal;

    #[test]
    fn excessive_display_width_is_an_error_not_a_truncation() {
        let Some(decimal) = Decimal::parse("1e5000") else {
            return;
        };
        let mut output = String::new();
        assert!(write!(&mut output, "{decimal}").is_err());
    }
}
