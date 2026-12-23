//! Fitness scores, score parsing, heuristic overlap, and literal targets.

use std::collections::BTreeSet;
use std::sync::LazyLock;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::decimal::Decimal;
use crate::error::{GatesError, Result};
use crate::pycompat::{i64_to_f64, trim_python, u64_to_f64, usize_to_f64};

/// Weight of the correctness dimension in the composite score.
const CORRECTNESS_WEIGHT: f64 = 0.5;
/// Weight of the procedure-following dimension in the composite score.
const PROCEDURE_WEIGHT: f64 = 0.3;
/// Weight of the conciseness dimension in the composite score.
const CONCISENESS_WEIGHT: f64 = 0.2;
/// Maximum number of missing rubric terms included in feedback.
const MAX_MISSING_TERMS: usize = 15;
/// Neutral score returned when text has no parseable number.
const NEUTRAL_SCORE: f64 = 0.5;

/// Lowercase words ignored when comparing rubric keywords.
const STOPWORDS: [&str; 56] = [
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is",
    "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "will", "with",
    "should", "would", "could", "must", "may", "can", "do", "does", "not", "no", "if", "then",
    "than", "so", "such", "into", "about", "over", "under", "what", "when", "where", "which",
    "who", "how", "response", "good", "agent", "user",
];

/// Fraction score pattern anchored at the start of trimmed text.
static FRACTION_PATTERN: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"^\s*(-?[0-9]+(?:\.[0-9]+)?)\s*/\s*([0-9]+(?:\.[0-9]+)?)").ok());

/// Percentage score pattern anchored at the start of trimmed text.
static PERCENT_PATTERN: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"^\s*(-?[0-9]+(?:\.[0-9]+)?)\s*%").ok());

/// First number pattern searched anywhere in trimmed text.
static NUMBER_PATTERN: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"-?[0-9]+(?:\.[0-9]+)?").ok());

/// Multi-dimensional fitness score.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FitnessScore {
    /// Whether the agent produced correct output, in `[0, 1]`.
    pub correctness: f64,
    /// Whether the agent followed the expected procedure, in `[0, 1]`.
    pub procedure_following: f64,
    /// Whether the output was appropriately concise, in `[0, 1]`.
    pub conciseness: f64,
    /// Penalty for verbosity approaching or exceeding the size budget.
    pub length_penalty: f64,
    /// Textual feedback for reflective mutation.
    pub feedback: String,
}

/// Parse one signed integer component of a recorded ratio.
fn parse_integer(text: &str) -> Option<BigInt> {
    let text = text.trim();
    if let Some(rest) = text.strip_prefix('+') {
        return BigInt::parse_bytes(rest.as_bytes(), 10);
    }
    BigInt::parse_bytes(text.as_bytes(), 10)
}

/// Reference `max(0.0, value)`: negatives, negative zero, and NaN become
/// positive zero.
pub(crate) fn at_least_zero(value: f64) -> f64 {
    if value > 0.0 { value } else { 0.0 }
}

/// Reference `min(limit, value)`: NaN and values above `limit` become `limit`.
pub(crate) fn at_most(value: f64, limit: f64) -> f64 {
    if value < limit { value } else { limit }
}

/// Exact holdout value backed by arbitrary-precision rational arithmetic.
#[derive(Debug, Clone)]
pub struct Fraction {
    value: BigRational,
    decimal: Option<Decimal>,
}

impl Fraction {
    /// Exact zero.
    pub fn zero() -> Self {
        Self {
            value: BigRational::from_integer(BigInt::zero()),
            decimal: Some(Decimal::zero()),
        }
    }

    /// Construct the exact value of Python's `Fraction(str(value))`.
    ///
    /// The shortest decimal representation is converted directly, rather than
    /// interpreting the binary floating-point value as an exact rational.
    pub fn from_f64(value: f64) -> Result<Self> {
        let decimal = Decimal::from_f64(value)
            .ok_or_else(|| GatesError::Value("Non-finite score".to_owned()))?;
        Self::from_decimal(decimal)
    }

    /// Compute an exact arithmetic mean, or return `None` for an empty slice.
    pub fn mean(values: &[Self]) -> Option<Self> {
        if values.is_empty() {
            return None;
        }
        let mut total = Self::zero();
        for value in values {
            total = Self::from_ratio(total.value + &value.value);
        }
        total.divide(values.len())
    }

    /// Return the exact difference `self - other`.
    pub fn subtract(&self, other: &Self) -> Self {
        Self::from_ratio(&self.value - &other.value)
    }

    /// Return the underlying rational value.
    pub fn ratio(&self) -> &BigRational {
        &self.value
    }

    /// Convert to `f64` only for reporting.
    pub fn to_f64(&self) -> Option<f64> {
        self.value.to_f64()
    }

    /// Report whether the value lies in the closed unit interval.
    pub fn is_in_unit_interval(&self) -> bool {
        let zero = BigRational::from_integer(BigInt::zero());
        let one = BigRational::from_integer(BigInt::from(1_u8));
        zero <= self.value && self.value <= one
    }

    fn divide(&self, divisor: usize) -> Option<Self> {
        if divisor == 0 {
            return None;
        }
        let divisor = BigRational::from_integer(BigInt::from(divisor));
        Some(Self::from_ratio(&self.value / divisor))
    }

    fn from_decimal(decimal: Decimal) -> Result<Self> {
        let value = decimal.to_rational().ok_or_else(|| {
            GatesError::Value("Holdout score exceeds supported precision".to_owned())
        })?;
        Ok(Self {
            value,
            decimal: Some(decimal),
        })
    }

    /// Wrap an exact rational value for holdout arithmetic and `n/d` display.
    pub fn from_ratio(value: BigRational) -> Self {
        Self {
            value,
            decimal: None,
        }
    }

    /// Parse a recorded score as an exact rational.
    ///
    /// Accepts the two forms the evidence recorder emits: a finite decimal
    /// such as `0.3` (optionally with an exponent) and an exact ratio such as
    /// `3/10`. Returns `None` for malformed text or a zero denominator.
    pub fn parse(text: &str) -> Option<Self> {
        let text = text.trim();
        if text.is_empty() {
            return None;
        }
        if let Some((numerator, denominator)) = text.split_once('/') {
            let numerator = parse_integer(numerator)?;
            let denominator = parse_integer(denominator)?;
            if denominator.is_zero() {
                return None;
            }
            return Some(Self::from_ratio(BigRational::new(numerator, denominator)));
        }
        Decimal::parse(text)
            .and_then(|decimal| decimal.to_rational())
            .map(Self::from_ratio)
    }
}

impl PartialEq for Fraction {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl Eq for Fraction {}

impl PartialOrd for Fraction {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Fraction {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.value.cmp(&other.value)
    }
}

impl std::fmt::Display for Fraction {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(decimal) = &self.decimal {
            decimal.fmt(formatter)
        } else {
            self.value.fmt(formatter)
        }
    }
}

impl FitnessScore {
    /// Weighted composite score, never below zero.
    ///
    /// The raw value is `0.5 * correctness + 0.3 * procedure_following +
    /// 0.2 * conciseness`, minus `length_penalty`.
    pub fn composite(&self) -> f64 {
        let raw = CORRECTNESS_WEIGHT * self.correctness
            + PROCEDURE_WEIGHT * self.procedure_following
            + CONCISENESS_WEIGHT * self.conciseness;
        at_least_zero(raw - self.length_penalty)
    }

    /// Weight decimal score representations exactly so paired tests do not split ties.
    pub fn holdout_composite(&self) -> Result<Fraction> {
        let invalid = || GatesError::Value("Non-finite score".to_owned());
        let correctness = Decimal::from_f64(self.correctness).ok_or_else(invalid)?;
        let procedure = Decimal::from_f64(self.procedure_following).ok_or_else(invalid)?;
        let conciseness = Decimal::from_f64(self.conciseness).ok_or_else(invalid)?;
        let penalty = Decimal::from_f64(self.length_penalty).ok_or_else(invalid)?;
        let overflow = || GatesError::Value("Holdout score exceeds supported precision".to_owned());
        let weighted = correctness
            .mul_small(5)
            .and_then(|left| procedure.mul_small(3).and_then(|right| left.add(&right)))
            .and_then(|left| conciseness.mul_small(2).and_then(|right| left.add(&right)))
            .and_then(|total| total.divide_by_ten())
            .and_then(|total| total.add(&penalty.negated()))
            .ok_or_else(overflow)?;
        Fraction::from_decimal(weighted.clamp_negative_to_zero())
    }
}

/// A score value in any format a judge or model may return.
#[derive(Debug, Clone, PartialEq)]
pub enum ScoreValue {
    /// A boolean answer, mapped to `1.0` or `0.0`.
    Bool(bool),
    /// A numeric answer.
    Number(f64),
    /// A textual answer, which may contain a fraction, percentage, or decimal.
    Text(String),
}

impl From<bool> for ScoreValue {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<f64> for ScoreValue {
    fn from(value: f64) -> Self {
        Self::Number(value)
    }
}

impl From<f32> for ScoreValue {
    fn from(value: f32) -> Self {
        Self::Number(f64::from(value))
    }
}

impl From<i32> for ScoreValue {
    fn from(value: i32) -> Self {
        Self::Number(f64::from(value))
    }
}

impl From<u32> for ScoreValue {
    fn from(value: u32) -> Self {
        Self::Number(f64::from(value))
    }
}

impl From<i64> for ScoreValue {
    fn from(value: i64) -> Self {
        Self::Number(i64_to_f64(value))
    }
}

impl From<u64> for ScoreValue {
    fn from(value: u64) -> Self {
        Self::Number(u64_to_f64(value))
    }
}

impl From<usize> for ScoreValue {
    fn from(value: usize) -> Self {
        Self::Number(usize_to_f64(value))
    }
}

impl From<&str> for ScoreValue {
    fn from(value: &str) -> Self {
        Self::Text(value.to_owned())
    }
}

impl From<String> for ScoreValue {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<&String> for ScoreValue {
    fn from(value: &String) -> Self {
        Self::Text(value.as_str().to_owned())
    }
}

/// Parse and normalize a score value.
///
/// Booleans map to `1.0` and `0.0`. Numbers above one are scaled down from a
/// ten-point or hundred-point range. Text accepts a leading fraction, a
/// leading percentage, or the first decimal number it contains. Unparseable
/// text yields the neutral `0.5`.
pub fn parse_score(value: impl Into<ScoreValue>) -> f64 {
    score_value_ref(&value.into())
}

/// Normalize a score value by reference without cloning text.
pub(crate) fn score_value_ref(value: &ScoreValue) -> f64 {
    match value {
        ScoreValue::Bool(flag) => {
            if *flag {
                1.0
            } else {
                0.0
            }
        }
        ScoreValue::Number(number) => normalize_score(*number),
        ScoreValue::Text(text) => parse_text_score(text),
    }
}

/// Scale and clamp a numeric score into `[0, 1]`.
fn normalize_score(mut number: f64) -> f64 {
    if number > 1.0 {
        number = if number <= 10.0 {
            number / 10.0
        } else {
            number / 100.0
        };
    }
    at_most(at_least_zero(number), 1.0)
}

/// Parse a textual score using the reference precedence of fraction,
/// percentage, then first decimal number.
fn parse_text_score(text: &str) -> f64 {
    let trimmed = trim_python(text);
    if let Some((numerator, denominator)) = fraction_values(trimmed)
        && denominator > 0.0
    {
        return normalize_score(numerator / denominator);
    }
    if let Some(percent) = percent_value(trimmed) {
        return normalize_score(percent / 100.0);
    }
    if let Some(number) = searched_number(trimmed) {
        return normalize_score(number);
    }
    NEUTRAL_SCORE
}

/// Extract the numerator and denominator of a leading fraction.
fn fraction_values(text: &str) -> Option<(f64, f64)> {
    let regex = FRACTION_PATTERN.as_ref()?;
    let captures = regex.captures(text)?;
    let numerator = captures.get(1)?.as_str().parse::<f64>().ok()?;
    let denominator = captures.get(2)?.as_str().parse::<f64>().ok()?;
    Some((numerator, denominator))
}

/// Extract the value of a leading percentage.
fn percent_value(text: &str) -> Option<f64> {
    let regex = PERCENT_PATTERN.as_ref()?;
    let captures = regex.captures(text)?;
    captures.get(1)?.as_str().parse::<f64>().ok()
}

/// Extract the first decimal number anywhere in text.
fn searched_number(text: &str) -> Option<f64> {
    let regex = NUMBER_PATTERN.as_ref()?;
    regex.find(text)?.as_str().parse::<f64>().ok()
}

/// Score an output against a rubric using offline keyword overlap.
///
/// Returns a score in `[0, 1]` together with feedback naming the missing
/// rubric terms. A blank output scores `0.0`; a rubric without keywords
/// scores the neutral `0.5`.
pub fn heuristic_score(expected_behavior: &str, agent_output: &str) -> (f64, String) {
    if trim_python(agent_output).is_empty() {
        return (0.0, "The response was empty.".to_owned());
    }
    let rubric_terms = keywords(expected_behavior);
    if rubric_terms.is_empty() {
        return (0.5, "No rubric keywords to compare against.".to_owned());
    }
    let output_terms = keywords(agent_output);
    let matched = rubric_terms.intersection(&output_terms).count();
    let overlap = usize_to_f64(matched) / usize_to_f64(rubric_terms.len());
    let missing: Vec<&str> = rubric_terms
        .difference(&output_terms)
        .map(String::as_str)
        .collect();
    let feedback = if missing.is_empty() {
        "Response covers the rubric's key terms.".to_owned()
    } else {
        let listed: Vec<&str> = missing.into_iter().take(MAX_MISSING_TERMS).collect();
        format!(
            "Response did not address these rubric terms: {}",
            listed.join(", ")
        )
    };
    let score = at_most(0.3 + 0.7 * overlap, 1.0);
    (score, feedback)
}

/// Exact holdout counterpart of [`heuristic_score`]; keeps equal keyword
/// changes tied.
///
/// A blank output scores exact zero and a rubric without keywords scores the
/// exact neutral one half. Otherwise the score is the exact rational
/// `3/10 + 7/10 * overlap`, so equal keyword changes stay comparable without
/// float rounding.
pub fn heuristic_ratio(expected_behavior: &str, agent_output: &str) -> Fraction {
    if trim_python(agent_output).is_empty() {
        return Fraction::zero();
    }
    let rubric_terms = keywords(expected_behavior);
    if rubric_terms.is_empty() {
        return Fraction::from_ratio(BigRational::new(BigInt::from(1_u8), BigInt::from(2_u8)));
    }
    let output_terms = keywords(agent_output);
    let matched = rubric_terms.intersection(&output_terms).count();
    let overlap = BigRational::new(BigInt::from(matched), BigInt::from(rubric_terms.len()));
    let score = BigRational::new(BigInt::from(3_u8), BigInt::from(10_u8))
        + BigRational::new(BigInt::from(7_u8), BigInt::from(10_u8)) * overlap;
    Fraction::from_ratio(score)
}

/// Extract sorted, meaningful lowercase keywords from text.
fn keywords(text: &str) -> BTreeSet<String> {
    let lowered = text.to_lowercase();
    let mut tokens = BTreeSet::new();
    let mut current = String::new();
    for character in lowered.chars() {
        if character.is_ascii_lowercase()
            || character.is_ascii_digit()
            || (matches!(character, '_' | '-') && !current.is_empty())
        {
            current.push(character);
        } else if !current.is_empty() {
            push_keyword(&mut tokens, std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        push_keyword(&mut tokens, current);
    }
    tokens
}

/// Record one keyword when it is long enough and not a stopword.
fn push_keyword(tokens: &mut BTreeSet<String>, token: String) {
    if token.len() > 2 && !STOPWORDS.contains(&token.as_str()) {
        tokens.insert(token);
    }
}

/// Canonically encode a JSON object with sorted keys and integer numbers only.
///
/// Delegates to the shared core encoder so whitespace, key order, duplicate
/// keys, and number handling match the reference implementation.
pub fn canonical_object(raw: &str) -> Result<String> {
    hermes_evolve_core::digest::canonical_object(raw).map_err(GatesError::from)
}

/// Resolve a literal answer label into its comparison target.
///
/// `json:` labels return the canonical JSON object text and `exact:` labels
/// return the trimmed literal answer. Any other label, a blank literal, or
/// invalid JSON is rejected.
pub fn exact_target(expected: &str) -> Result<String> {
    if let Some(payload) = expected.strip_prefix("json:") {
        return canonical_object(payload);
    }
    let Some(payload) = expected.strip_prefix("exact:") else {
        return Err(GatesError::Value("Missing exact answer".to_owned()));
    };
    let trimmed = trim_python(payload);
    if trimmed.is_empty() {
        return Err(GatesError::Value("Missing exact answer".to_owned()));
    }
    Ok(trimmed.to_owned())
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;

    use super::Fraction;
    use crate::GatesError;

    #[test]
    fn decimal_f64_fraction_is_exact_and_rejects_non_finite_values() -> Result<(), GatesError> {
        let value = Fraction::from_f64(0.7)?;
        let expected =
            Fraction::from_ratio(BigRational::new(BigInt::from(7_u8), BigInt::from(10_u8)));
        assert_eq!(value, expected);
        assert_eq!(value.to_string(), "0.7");
        assert!(Fraction::from_f64(f64::NAN).is_err());
        assert!(Fraction::from_f64(f64::INFINITY).is_err());
        assert!(Fraction::from_f64(f64::NEG_INFINITY).is_err());
        Ok(())
    }
}
