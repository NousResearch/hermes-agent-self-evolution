// Internal numeric helpers that mirror the reference interpreter's exact
// float formatting and decimal parsing. Not part of the public surface.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

/// Narrow an accumulated 128-bit total, failing closed on overflow.
pub(crate) fn narrow_u64(value: u128) -> crate::error::Result<u64> {
    u64::try_from(value).map_err(|_| {
        crate::error::StatsError::Value("totals exceed the supported range".to_owned())
    })
}

/// Shortest round-trip decimal text for a float, matching the reference
/// `repr`: fixed notation between 1e-4 and 1e16, exponential outside it,
/// at least one fractional digit, and two-plus exponent digits.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(crate) fn repr_f64(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value < 0.0 { "-inf" } else { "inf" }.to_owned();
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0".to_owned()
        } else {
            "0.0".to_owned()
        };
    }
    let negative = value < 0.0;
    let magnitude = if negative { -value } else { value };
    // Rust's LowerExp emits the shortest round-trip digits: "d[.ddd]e<exp>".
    let scientific = format!("{magnitude:e}");
    let Some((mantissa, exponent_text)) = scientific.split_once('e') else {
        return "0.0".to_owned();
    };
    let Ok(exponent) = exponent_text.parse::<i32>() else {
        return "0.0".to_owned();
    };
    let mut digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop();
    }
    // value == 0.<digits> * 10^decpt.
    let decpt = i64::from(exponent) + 1;
    let body = if decpt <= -4 || decpt > 16 {
        let mut text = String::new();
        text.push_str(&digits[..1]);
        if digits.len() > 1 {
            text.push('.');
            text.push_str(&digits[1..]);
        }
        text.push('e');
        let exp = decpt - 1;
        if exp < 0 {
            text.push('-');
        } else {
            text.push('+');
        }
        let magnitude_exp = exp.unsigned_abs();
        if magnitude_exp < 10 {
            text.push('0');
        }
        text.push_str(&magnitude_exp.to_string());
        text
    } else if decpt <= 0 {
        format!("0.{}{}", "0".repeat(decpt.unsigned_abs() as usize), digits)
    } else if decpt as usize >= digits.len() {
        format!("{}{}.0", digits, "0".repeat(decpt as usize - digits.len()))
    } else {
        format!(
            "{}.{}",
            &digits[..decpt as usize],
            &digits[decpt as usize..]
        )
    };
    if negative { format!("-{body}") } else { body }
}

/// Parse a decimal literal (as produced by [`repr_f64`]) into an exact
/// rational, mirroring decimal string construction of exact fractions.
pub(crate) fn parse_decimal(text: &str) -> Option<BigRational> {
    let (base, exponent_text) = text.split_once(['e', 'E']).unwrap_or((text, ""));
    let exponent: i64 = if exponent_text.is_empty() {
        0
    } else {
        exponent_text
            .strip_prefix('+')
            .unwrap_or(exponent_text)
            .parse()
            .ok()?
    };
    let (sign, magnitude) = match base.strip_prefix('-') {
        Some(rest) => (-1, rest),
        None => (1, base.strip_prefix('+').unwrap_or(base)),
    };
    let (integral, fractional) = match magnitude.split_once('.') {
        Some((whole, frac)) => (whole, frac),
        None => (magnitude, ""),
    };
    if integral.is_empty() && fractional.is_empty() {
        return None;
    }
    if !integral.bytes().all(|byte| byte.is_ascii_digit())
        || !fractional.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let mut digits = String::with_capacity(integral.len() + fractional.len());
    digits.push_str(integral);
    digits.push_str(fractional);
    let numer = if digits.is_empty() {
        BigInt::zero()
    } else {
        BigInt::parse_bytes(digits.as_bytes(), 10)?
    };
    let scale = i64::try_from(fractional.len()).ok()? - exponent;
    let (numer, denom) = if scale >= 0 {
        (numer, BigInt::from(10).pow(u32::try_from(scale).ok()?))
    } else {
        (
            numer * BigInt::from(10).pow(u32::try_from(-scale).ok()?),
            BigInt::one(),
        )
    };
    let signed = if sign < 0 { -numer } else { numer };
    Some(BigRational::new(signed, denom))
}

/// Exact rational for a JSON number: integers stay exact, floats are read
/// through their decimal representation like the reference fraction type.
pub(crate) fn number_to_rational(number: &serde_json::Number) -> Option<BigRational> {
    if let Some(unsigned) = number.as_u64() {
        return Some(BigRational::from(BigInt::from(unsigned)));
    }
    if let Some(signed) = number.as_i64() {
        return Some(BigRational::from(BigInt::from(signed)));
    }
    let float = number.as_f64()?;
    parse_decimal(&repr_f64(float))
}
