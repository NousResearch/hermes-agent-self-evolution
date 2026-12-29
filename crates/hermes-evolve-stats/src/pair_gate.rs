//! Confirm a frozen performance candidate on independent workload clusters.
//!
//! Lower is better: this tests a typical-cluster speedup, not a fleet mean.
//! Plans are commitment-pinned with a digest over the canonical compact
//! JSON encoding of their specification, and every decision fails closed on
//! missing, unmatched or inequivalent evidence.

use std::collections::{BTreeSet, HashSet};
use std::fmt::Write as _;

use hermes_evolve_core::digest::sha256_hex;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use serde::{Deserialize, Serialize};
use serde_json::{Number, Value};

use crate::error::{Result, StatsError};
use crate::numeric::{number_to_rational, repr_f64};

/// Spending rule used to adjust the significance level per look.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Spending {
    /// Bonferroni-adjusted per-look significance (default).
    #[default]
    Bonferroni,
    /// Exact boundary crossing probabilities.
    Exact,
}

/// Digest pair binding one earlier run to its recorded evidence.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceReceipt {
    /// Commitment of the earlier plan.
    pub commitment: String,
    /// Digest of the evidence rows recorded against that plan.
    pub evidence: String,
}

/// Earlier plan document and the evidence rows recorded against it.
pub type PriorRun = (Value, Vec<Value>);

/// Validated request for a confirmation plan.
#[derive(Clone, Debug)]
pub struct PlanInput {
    /// (case ID, cluster ID) pairs in scheduled acquisition order.
    pub cases: Vec<(String, String)>,
    /// Label of the baseline revision.
    pub baseline: String,
    /// Label of the candidate revision (must differ from the baseline).
    pub candidate: String,
    /// Label of the measurement environment.
    pub environment: String,
    /// Label of the measured metric.
    pub metric: String,
    /// Required minimum speedup as a number of at least one.
    pub minimum: Number,
    /// Number of comparisons in the family (at least one).
    pub family: u64,
    /// Cumulative cluster counts at each scheduled look.
    pub looks: Vec<u64>,
    /// Spending rule for the schedule.
    pub spending: Spending,
    /// Names of the equivalence checks required from every pair; `None`
    /// leaves the checks unspecified.
    pub checks: Option<Vec<String>>,
}

/// A commitment-pinned acquisition plan for a confirmation run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GatePlan {
    /// (case ID, cluster ID) pairs in scheduled acquisition order.
    pub cases: Vec<(String, String)>,
    /// Label of the baseline revision.
    pub baseline: String,
    /// Label of the candidate revision.
    pub candidate: String,
    /// Label of the measurement environment.
    pub environment: String,
    /// Label of the measured metric.
    pub metric: String,
    /// Required minimum speedup.
    pub minimum: Number,
    /// Number of comparisons in the family.
    pub family: u64,
    /// Cumulative cluster counts at each scheduled look.
    pub looks: Vec<u64>,
    /// Names of the required equivalence checks, when specified.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checks: Option<Vec<String>>,
    /// Receipts for earlier runs whose cases are already spent, when declared.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prior: Option<Vec<EvidenceReceipt>>,
    /// Spending rule, present only for exact spending.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spending: Option<Spending>,
    /// Digest pinning the plan before any acquisition.
    pub commitment: String,
}

impl GatePlan {
    /// Canonical plan document without the commitment digest.
    fn unsigned_value(&self) -> Result<Value> {
        let mut value = serde_json::to_value(self)
            .map_err(|_| StatsError::Value("plan serialization failed".to_owned()))?;
        if let Some(map) = value.as_object_mut() {
            map.remove("commitment");
        }
        Ok(value)
    }
}

/// Cumulative spending boundary at one scheduled look.
#[derive(Clone, Debug, Serialize)]
pub struct LookBoundary {
    /// Wins required at this look to cross the boundary.
    pub required_wins: u64,
    /// Cumulative fair-coin probability of crossing by this look.
    pub cumulative_null_crossing: f64,
}

/// Verdict of a scored look.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    /// Evidence crossed the spending boundary.
    Pass,
    /// More scheduled looks remain.
    Continue,
    /// The schedule is exhausted without a crossing.
    Inconclusive,
}

/// Scoring outcome of a confirmation look.
#[derive(Clone, Debug, Serialize)]
pub struct Decision {
    /// Clusters contributing to this look.
    pub clusters: u64,
    /// Acquired pairs scored at this look.
    pub pairs: u64,
    /// Clusters whose median ratio clears the minimum.
    pub wins: u64,
    /// Sign-test p-value of the observed wins.
    pub p: f64,
    /// Median of the per-cluster median ratios.
    pub median_ratio: f64,
    /// Clusters whose median ratio is below one.
    pub slowdowns: u64,
    /// Smallest per-cluster median ratio.
    pub worst_ratio: f64,
    /// Clusters below the required minimum.
    pub below_minimum: u64,
    /// Commitment the evidence was pinned to.
    pub commitment: String,
    /// Digest of the scored evidence rows.
    pub evidence: String,
    /// Verdict for this look.
    pub status: Status,
    /// Required wins at this look (exact spending only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub required_wins: Option<u64>,
    /// Cumulative null crossing probability (exact spending only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cumulative_null_crossing: Option<f64>,
    /// Per-look significance level (Bonferroni spending only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    /// Lowest passing ratio, integer zero when no ratio qualifies.
    pub lower: Number,
}

/// Digest over the canonical compact JSON encoding with sorted keys.
fn digest(value: &Value) -> Result<String> {
    let mut text = String::new();
    write_canonical(value, &mut text)?;
    Ok(sha256_hex(text.as_bytes()))
}

/// Write the canonical JSON encoding: sorted keys, compact separators,
/// reference float formatting, and ASCII-only string escaping.
fn write_canonical(value: &Value, out: &mut String) -> Result<()> {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(number) => {
            if let Some(unsigned) = number.as_u64() {
                out.push_str(&unsigned.to_string());
            } else if let Some(signed) = number.as_i64() {
                out.push_str(&signed.to_string());
            } else {
                let float = number.as_f64().unwrap_or(f64::NAN);
                if !float.is_finite() {
                    return Err(StatsError::Value(
                        "Out of range float values are not JSON compliant".to_owned(),
                    ));
                }
                out.push_str(&repr_f64(float));
            }
        }
        Value::String(text) => write_json_string(text, out),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_canonical(item, out)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (index, key) in keys.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_json_string(key, out);
                out.push(':');
                if let Some(value) = map.get(*key) {
                    write_canonical(value, out)?;
                }
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Write an ASCII-escaped JSON string with lowercase hex escapes and
/// surrogate pairs for astral characters.
fn write_json_string(text: &str, out: &mut String) {
    out.push('"');
    for character in text.chars() {
        let code = u32::from(character);
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ if code < 0x20 || code == 0x7f || code > 0x7f && code <= 0xffff => {
                let _ = write!(out, "\\u{code:04x}");
            }
            _ if code < 0x80 => out.push(character),
            _ => {
                let astral = code - 0x10000;
                let high = 0xd800 + (astral >> 10);
                let low = 0xdc00 + (astral & 0x3ff);
                let _ = write!(out, "\\u{high:04x}\\u{low:04x}");
            }
        }
    }
    out.push('"');
}

/// Whether a value is a finite positive number.
fn is_positive_number(value: Option<&Value>) -> bool {
    value
        .and_then(Value::as_number)
        .and_then(Number::as_f64)
        .is_some_and(|float| float.is_finite() && float > 0.0)
}

/// Whether a JSON value is truthy under the reference semantics.
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(number)) => number.as_f64().is_none_or(|float| float != 0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
    }
}

/// Exact median of rational values (mean of the middle pair when even).
fn median(values: &[BigRational]) -> BigRational {
    let mut sorted = values.to_vec();
    sorted.sort();
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2].clone()
    } else {
        (&sorted[n / 2 - 1] + &sorted[n / 2]) / BigRational::from(BigInt::from(2))
    }
}

/// Exact rational for the required minimum speedup.
fn spec_minimum(number: &Number) -> Result<BigRational> {
    let error =
        || StatsError::Value("specify number of comparisons and minimum speedup >= 1".to_owned());
    let rational = number_to_rational(number).ok_or_else(error)?;
    let float = rational.to_f64().unwrap_or(f64::NAN);
    if !float.is_finite() || float < 1.0 {
        return Err(error());
    }
    Ok(rational)
}

/// Whether a receipt field is exactly 64 lowercase hexadecimal characters.
fn is_receipt_digest(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// Whether a receipt is structurally valid.
fn is_receipt(receipt: &EvidenceReceipt) -> bool {
    is_receipt_digest(&receipt.commitment) && is_receipt_digest(&receipt.evidence)
}

/// Parse one evidence receipt with an exact two-key shape.
fn parse_receipt(value: &Value) -> Option<EvidenceReceipt> {
    let map = value.as_object()?;
    if map.len() != 2 || !map.contains_key("commitment") || !map.contains_key("evidence") {
        return None;
    }
    let commitment = map.get("commitment")?.as_str()?;
    let evidence = map.get("evidence")?.as_str()?;
    if !is_receipt_digest(commitment) || !is_receipt_digest(evidence) {
        return None;
    }
    Some(EvidenceReceipt {
        commitment: commitment.to_owned(),
        evidence: evidence.to_owned(),
    })
}

/// Parse a nonempty list of unique evidence receipts.
fn parse_receipts(value: &Value) -> Result<Vec<EvidenceReceipt>> {
    let error = || StatsError::Value(PRIOR_RECEIPTS_ERROR.to_owned());
    let Some(items) = value.as_array() else {
        return Err(error());
    };
    if items.is_empty() {
        return Err(error());
    }
    let mut receipts = Vec::with_capacity(items.len());
    let mut seen: HashSet<(String, String)> = HashSet::new();
    for item in items {
        let receipt = parse_receipt(item).ok_or_else(error)?;
        if !seen.insert((receipt.commitment.clone(), receipt.evidence.clone())) {
            return Err(error());
        }
        receipts.push(receipt);
    }
    Ok(receipts)
}

/// Whether a receipt list is nonempty, unique, and structurally valid.
fn valid_receipts(receipts: &[EvidenceReceipt]) -> bool {
    let mut seen: HashSet<(&str, &str)> = HashSet::new();
    !receipts.is_empty()
        && receipts.iter().all(|receipt| {
            is_receipt(receipt)
                && seen.insert((receipt.commitment.as_str(), receipt.evidence.as_str()))
        })
}

/// Normalize an opaque case or cluster identifier for exact matching.
///
/// Matching is deliberately case-sensitive and never substring-based.
/// Surrounding Unicode whitespace is removed so a declared identifier cannot
/// be bypassed with hidden padding.
fn normalize_identifier(identifier: &str) -> &str {
    identifier.trim()
}

/// Whether a JSON identifier equals the expected one after normalization.
fn identifier_matches(value: Option<&Value>, expected: &str) -> bool {
    value
        .and_then(Value::as_str)
        .is_some_and(|actual| normalize_identifier(actual) == normalize_identifier(expected))
}

/// Read an evidence identifier, accepting the short and `_id` spellings.
fn row_identifier<'a>(
    object: &'a serde_json::Map<String, Value>,
    primary: &str,
    alias: &str,
) -> Option<&'a Value> {
    object.get(primary).or_else(|| object.get(alias))
}

/// Render a path, identifier, or error fragment without terminal controls.
fn sanitize_report_text(text: &str) -> String {
    let mut out = String::new();
    for (index, character) in text.chars().enumerate() {
        if index >= 512 {
            out.push_str("...");
            break;
        }
        if character.is_control()
            || matches!(
                character,
                '\u{00ad}'
                    | '\u{0600}'..='\u{0605}'
                    | '\u{061c}'
                    | '\u{06dd}'
                    | '\u{070f}'
                    | '\u{08e2}'
                    | '\u{180e}'
                    | '\u{200b}'..='\u{200f}'
                    | '\u{202a}'..='\u{202e}'
                    | '\u{2060}'..='\u{2064}'
                    | '\u{2066}'..='\u{206f}'
                    | '\u{fe00}'..='\u{feff}'
                    | '\u{fff9}'..='\u{fffb}'
                    | '\u{e0000}'..='\u{e007f}'
                    | '\u{e0100}'..='\u{e01ef}'
            )
        {
            let _ = write!(out, "\\u{{{:x}}}", u32::from(character));
        } else {
            out.push(character);
        }
    }
    out
}

/// Error text for a malformed declared receipt list.
const PRIOR_RECEIPTS_ERROR: &str = "prior must be a nonempty list of unique evidence receipts";

/// Bind earlier (plan, rows) pairs and refuse cases or clusters they opened.
///
/// Failed and partial runs count: any recorded row spends its case and cluster.
/// A declared run must round-trip through [`plan_with_prior`] and every row
/// must name that plan's commitment, case, and cluster. Refused identifiers are
/// reported once each in deterministic sorted order.
///
/// # Errors
///
/// Returns [`StatsError::Value`] when a declared plan is invalid, its evidence
/// size or row bindings are wrong, an earlier plan's own prior receipts are
/// omitted, or a candidate reuses an opened case or cluster.
pub fn receipts(cases: &[(String, String)], history: &[PriorRun]) -> Result<Vec<EvidenceReceipt>> {
    let mut entries = Vec::with_capacity(history.len());
    let mut inherited: Vec<EvidenceReceipt> = Vec::new();
    let mut seen_cases: BTreeSet<String> = BTreeSet::new();
    let mut seen_clusters: BTreeSet<String> = BTreeSet::new();
    for (spec, rows) in history {
        let gate = validated(spec)?;
        if rows.is_empty() || rows.len() > gate.cases.len() {
            return Err(StatsError::Value("invalid prior sample size".to_owned()));
        }
        for ((case, cluster), row) in gate.cases.iter().zip(rows) {
            let Some(object) = row.as_object() else {
                return Err(StatsError::Value(format!(
                    "prior evidence does not match its plan: {}",
                    sanitize_report_text(normalize_identifier(case))
                )));
            };
            let commitment_matches =
                object.get("commitment").and_then(Value::as_str) == Some(gate.commitment.as_str());
            let case_matches = identifier_matches(row_identifier(object, "case", "case_id"), case);
            let cluster_matches =
                identifier_matches(row_identifier(object, "cluster", "cluster_id"), cluster);
            if !(commitment_matches && case_matches && cluster_matches) {
                return Err(StatsError::Value(format!(
                    "prior evidence does not match its plan: {}",
                    sanitize_report_text(normalize_identifier(case))
                )));
            }
            seen_cases.insert(normalize_identifier(case).to_owned());
            seen_clusters.insert(normalize_identifier(cluster).to_owned());
        }
        entries.push(EvidenceReceipt {
            commitment: gate.commitment.clone(),
            evidence: digest(&Value::Array(rows.clone()))?,
        });
        if let Some(prior) = &gate.prior {
            inherited.extend(prior.iter().cloned());
        }
    }
    if inherited
        .iter()
        .any(|entry| !entries.iter().any(|declared| declared == entry))
    {
        return Err(StatsError::Value(
            "prior evidence omits runs declared by an earlier plan".to_owned(),
        ));
    }
    let mut reused: BTreeSet<String> = BTreeSet::new();
    for (case, cluster) in cases {
        if seen_cases.contains(normalize_identifier(case))
            || seen_clusters.contains(normalize_identifier(cluster))
        {
            reused.insert(sanitize_report_text(normalize_identifier(case)));
        }
    }
    if !reused.is_empty() {
        let list = reused.into_iter().collect::<Vec<String>>().join(", ");
        return Err(StatsError::Value(format!(
            "cases or clusters already seen: {list}"
        )));
    }
    Ok(entries)
}

/// List (case ID, independent cluster ID) pairs in scheduled acquisition
/// order, pinned by a commitment digest computed over the canonical plan.
///
/// # Errors
///
/// Returns [`StatsError::Value`] with the reference messages when labels
/// are missing or identical, a case repeats, clusters are not contiguous,
/// the look schedule is invalid, the family or minimum is invalid, the
/// checks list is malformed, or the spending rule is unknown.
pub fn plan(input: PlanInput) -> Result<GatePlan> {
    plan_with_prior(input, None)
}

/// List a commitment-pinned plan that optionally declares earlier runs.
///
/// # Errors
///
/// Returns [`StatsError::Value`] for every invalid field described by
/// [`plan`], or when `prior` is empty, repeated, or structurally invalid.
pub fn plan_with_prior(
    mut input: PlanInput,
    prior: Option<Vec<EvidenceReceipt>>,
) -> Result<GatePlan> {
    for (case, cluster) in &mut input.cases {
        *case = normalize_identifier(case).to_owned();
        *cluster = normalize_identifier(cluster).to_owned();
    }
    let labels_error = || StatsError::Value("missing labels or identical revisions".to_owned());
    let labels = [
        &input.baseline,
        &input.candidate,
        &input.environment,
        &input.metric,
    ];
    if labels.iter().any(|label| label.trim().is_empty())
        || input
            .cases
            .iter()
            .any(|(case, cluster)| case.trim().is_empty() || cluster.trim().is_empty())
        || input.baseline == input.candidate
    {
        return Err(labels_error());
    }
    let mut seen_cases: HashSet<&str> = HashSet::new();
    if input
        .cases
        .iter()
        .any(|(case, _)| !seen_cases.insert(case.as_str()))
    {
        return Err(StatsError::Value("duplicate case".to_owned()));
    }
    let mut groups: Vec<&str> = Vec::new();
    for (_, cluster) in &input.cases {
        if groups.last().is_none_or(|last| *last != cluster) {
            groups.push(cluster);
        }
    }
    if HashSet::<&str>::from_iter(groups.iter().copied()).len() != groups.len() {
        return Err(StatsError::Value("clusters must be contiguous".to_owned()));
    }
    if input.looks.is_empty()
        || input
            .looks
            .iter()
            .any(|look| *look < 1 || *look > MAX_EXACT_COUNT)
        || !input.looks.windows(2).all(|pair| pair[0] < pair[1])
        || input
            .looks
            .last()
            .is_none_or(|last| *last != groups.len() as u64)
    {
        return Err(StatsError::Value("invalid look schedule".to_owned()));
    }
    let _ = spec_minimum(&input.minimum)?;
    if input.family < 1 {
        return Err(StatsError::Value(
            "specify number of comparisons and minimum speedup >= 1".to_owned(),
        ));
    }
    if let Some(checks) = &input.checks {
        let unique =
            HashSet::<&str>::from_iter(checks.iter().map(String::as_str)).len() == checks.len();
        if checks.is_empty()
            || !unique
            || checks
                .iter()
                .any(|name| name.is_empty() || name.trim() != name.as_str())
        {
            return Err(StatsError::Value(
                "checks must be a nonempty list of unique names".to_owned(),
            ));
        }
    }
    if prior
        .as_deref()
        .is_some_and(|entries| !valid_receipts(entries))
    {
        return Err(StatsError::Value(PRIOR_RECEIPTS_ERROR.to_owned()));
    }
    let mut spending = None;
    if input.spending == Spending::Exact {
        if input.looks.last().is_some_and(|look| *look > 1024) {
            return Err(StatsError::Value(
                "exact spending supports at most 1024 clusters".to_owned(),
            ));
        }
        spending = Some(Spending::Exact);
    }
    let gate = GatePlan {
        cases: input.cases,
        baseline: input.baseline,
        candidate: input.candidate,
        environment: input.environment,
        metric: input.metric,
        minimum: input.minimum,
        family: input.family,
        looks: input.looks,
        checks: input.checks,
        prior,
        spending,
        commitment: String::new(),
    };
    let unsigned = gate.unsigned_value()?;
    let commitment = digest(&unsigned)?;
    Ok(GatePlan { commitment, ..gate })
}

/// List a plan from a request document with an optional raw `prior` value.
///
/// # Errors
///
/// Returns [`StatsError::Value`] when the request is not a valid plan or the
/// supplied prior value is not a nonempty list of unique receipts.
pub fn plan_with_prior_value(input: PlanInput, prior: Option<&Value>) -> Result<GatePlan> {
    let receipts = prior.map(parse_receipts).transpose()?;
    plan_with_prior(input, receipts)
}

/// List a plan from its JSON request document.
///
/// # Errors
///
/// Returns [`StatsError::Value`] for missing or invalid request fields.
pub fn plan_from_value(value: &Value) -> Result<GatePlan> {
    let (input, prior) = extract_request(value)?;
    plan_with_prior(input, prior)
}

/// Build receipts for earlier runs against a request's candidate cases.
///
/// # Errors
///
/// Returns [`StatsError::Value`] when the request cases or any declared prior
/// run are invalid, or a candidate case or cluster was already opened.
pub fn receipts_for_request(request: &Value, history: &[PriorRun]) -> Result<Vec<EvidenceReceipt>> {
    let (input, _) = extract_request(request)?;
    receipts(&input.cases, history)
}

/// List a plan whose committed `prior` receipts describe `history`.
///
/// # Errors
///
/// Returns [`StatsError::Value`] when the request already carries a `prior`
/// field, the request is invalid, or any declared run is invalid or reused.
pub fn plan_with_history(request: &Value, history: &[PriorRun]) -> Result<GatePlan> {
    let (input, declared) = extract_request(request)?;
    if declared.is_some() {
        return Err(StatsError::Value(
            "declare earlier runs with --prior, not in the request".to_owned(),
        ));
    }
    if history.is_empty() {
        return plan_with_prior(input, None);
    }
    let entries = receipts(&input.cases, history)?;
    plan_with_prior(input, Some(entries))
}

/// Maximum exact binomial sample count accepted before rejecting.
pub const MAX_EXACT_COUNT: u64 = 10_000;
/// Maximum convolution size accepted for sequential exact spending.
pub const MAX_CONVOLUTION_COUNT: u64 = 1_024;

/// Yield (required wins, cumulative fair-coin crossing probability) per look.
///
/// # Errors
///
/// Returns [`StatsError::Value`] when `family == 0`, `looks` is not strictly
/// increasing, or any look exceeds [`MAX_CONVOLUTION_COUNT`].
pub fn boundaries(looks: &[u64], family: u64) -> Result<Vec<LookBoundary>> {
    if family == 0 {
        return Err(StatsError::Value(
            "specify number of comparisons and minimum speedup >= 1".to_owned(),
        ));
    }
    let mut surviving: Vec<BigInt> = vec![BigInt::one()];
    let mut crossed = BigInt::zero();
    let mut previous: u64 = 0;
    let denominator = BigInt::from(20u32) * BigInt::from(family) * BigInt::from(looks.len());
    let mut out = Vec::with_capacity(looks.len());
    for (index, &n) in looks.iter().enumerate() {
        if n <= previous || n > MAX_CONVOLUTION_COUNT {
            return Err(StatsError::Value(
                "invalid look schedule or count exceeds supported exact limit".to_owned(),
            ));
        }
        let n_usize =
            usize::try_from(n).map_err(|_| StatsError::Value("invalid count".to_owned()))?;
        let delta = usize::try_from(n - previous)
            .map_err(|_| StatsError::Value("invalid count".to_owned()))?;
        let j = BigInt::from(index + 1);
        for _ in previous..n {
            let mut convolved = Vec::with_capacity(surviving.len() + 1);
            for k in 0..=surviving.len() {
                let low = if k == 0 {
                    BigInt::zero()
                } else {
                    surviving[k - 1].clone()
                };
                let high = if k == surviving.len() {
                    BigInt::zero()
                } else {
                    surviving[k].clone()
                };
                convolved.push(low + high);
            }
            surviving = convolved;
        }
        crossed <<= delta;
        previous = n;
        // Count first crossings only. A cutoff of n+1 disables this look.
        let mut k = n_usize + 1;
        let threshold = &j << n_usize;
        while k > 0 && (&crossed + &surviving[k - 1]) * &denominator <= threshold {
            k -= 1;
            crossed += &surviving[k];
            surviving[k] = BigInt::zero();
        }
        let crossing = BigRational::new(crossed.clone(), BigInt::one() << n_usize)
            .to_f64()
            .unwrap_or(0.0);
        out.push(LookBoundary {
            required_wins: k as u64,
            cumulative_null_crossing: crossing,
        });
    }
    Ok(out)
}

/// P(Binomial(n, 1/2) >= k), accumulating integers before division.
///
/// # Errors
///
/// Returns [`StatsError::Value`] ("invalid count") when `k` exceeds `n` or
/// `n` exceeds [`MAX_EXACT_COUNT`].
pub fn tail(n: u64, k: u64) -> Result<f64> {
    if k > n || n > MAX_EXACT_COUNT {
        return Err(StatsError::Value("invalid count".to_owned()));
    }
    let n_usize = usize::try_from(n).map_err(|_| StatsError::Value("invalid count".to_owned()))?;
    let mut term = BigInt::one();
    let mut total = BigInt::one();
    for i in 0..(n - k) {
        term = term * BigInt::from(n - i) / BigInt::from(i + 1);
        total += &term;
    }
    Ok(BigRational::new(total, BigInt::one() << n_usize)
        .to_f64()
        .unwrap_or(0.0))
}

/// Fail closed on missing, unmatched or inequivalent evidence.
///
/// # Errors
///
/// Returns [`StatsError::Value`] when the plan does not round-trip through
/// [`plan`], the sample size is invalid, a pair is invalid, checks fail, the
/// look is unscheduled, or a float is out of the JSON range.
pub fn decide(spec: &Value, rows: &[Value]) -> Result<Decision> {
    decide_with_history(spec, rows, &[])
}

/// Fail closed and replay exactly the prior runs declared by the plan.
///
/// `history` holds the (plan, rows) pairs declared by the plan's `prior`
/// receipts. Declarations are unique; every one must replay even when the same
/// receipt appears more than once in `history`.
///
/// # Errors
///
/// Returns [`StatsError::Value`] for every [`decide`] failure, or when the
/// declared prior receipts differ from the replayed history.
pub fn decide_with_history(spec: &Value, rows: &[Value], history: &[PriorRun]) -> Result<Decision> {
    let gate = validated(spec)?;
    let declared = gate.prior.clone().unwrap_or_default();
    let replayed = receipts(&gate.cases, history)?;
    if replayed.len() != declared.len()
        || declared.iter().any(|entry| {
            !replayed
                .iter()
                .any(|replayed_entry| replayed_entry == entry)
        })
    {
        return Err(StatsError::Value(
            "prior evidence differs from plan".to_owned(),
        ));
    }
    if rows.is_empty() || rows.len() > gate.cases.len() {
        return Err(StatsError::Value("invalid sample size".to_owned()));
    }
    let commitment_value = Value::String(gate.commitment.clone());
    let mut paired: Vec<(String, Vec<BigRational>)> = Vec::new();
    for ((case, cluster), row) in gate.cases.iter().zip(rows) {
        let Some(object) = row.as_object() else {
            return Err(StatsError::Value(format!(
                "invalid pair: {}",
                sanitize_report_text(normalize_identifier(case))
            )));
        };
        let baseline = object.get("baseline");
        let candidate = object.get("candidate");
        if object.get("commitment") != Some(&commitment_value)
            || !identifier_matches(row_identifier(object, "case", "case_id"), case)
            || !identifier_matches(row_identifier(object, "cluster", "cluster_id"), cluster)
            || object.get("equivalent") != Some(&Value::Bool(true))
            || truthy(object.get("error"))
            || !is_positive_number(baseline)
            || !is_positive_number(candidate)
        {
            return Err(StatsError::Value(format!(
                "invalid pair: {}",
                sanitize_report_text(normalize_identifier(case))
            )));
        }
        if let Some(names) = &gate.checks {
            require_checks(case, names, object.get("checks"))?;
        }
        let (Some(base_float), Some(cand_float)) = (
            baseline.and_then(Value::as_f64),
            candidate.and_then(Value::as_f64),
        ) else {
            return Err(StatsError::Value("invalid ratio".to_owned()));
        };
        let ratio = base_float / cand_float;
        if !(ratio.is_finite() && ratio > 0.0) {
            return Err(StatsError::Value("invalid ratio".to_owned()));
        }
        // Compare decimal measurements before rounding ratios for display.
        let (Some(base_exact), Some(cand_exact)) = (
            baseline
                .and_then(Value::as_number)
                .and_then(number_to_rational),
            candidate
                .and_then(Value::as_number)
                .and_then(number_to_rational),
        ) else {
            return Err(StatsError::Value(format!(
                "invalid pair: {}",
                sanitize_report_text(normalize_identifier(case))
            )));
        };
        let value = base_exact / cand_exact;
        match paired.iter_mut().find(|(name, _)| name == cluster) {
            Some((_, values)) => values.push(value),
            None => paired.push((cluster.clone(), vec![value])),
        }
    }
    let n = paired.len() as u64;
    let partial_cluster = rows.len() < gate.cases.len()
        && paired.iter().any(|(name, _)| {
            normalize_identifier(name) == normalize_identifier(&gate.cases[rows.len()].1)
        });
    if !gate.looks.contains(&n) || partial_cluster {
        return Err(StatsError::Value(
            "unscheduled look or partial cluster".to_owned(),
        ));
    }
    let mut ratios: Vec<BigRational> = paired.iter().map(|(_, values)| median(values)).collect();
    ratios.sort();
    let minimum = spec_minimum(&gate.minimum)?;
    let wins = ratios.iter().filter(|ratio| **ratio > minimum).count() as u64;
    let p = tail(n, wins)?;
    let slowdowns = ratios
        .iter()
        .filter(|ratio| **ratio < BigRational::one())
        .count() as u64;
    let below_minimum = ratios.iter().filter(|ratio| **ratio < minimum).count() as u64;
    let evidence = digest(&Value::Array(rows.to_vec()))?;
    let fallback = if gate.looks.last().is_some_and(|look| n < *look) {
        Status::Continue
    } else {
        Status::Inconclusive
    };
    let median_ratio = median(&ratios).to_f64().unwrap_or(0.0);
    let worst_ratio = ratios[0].to_f64().unwrap_or(0.0);
    let (status, required_wins, cumulative_null_crossing, alpha, lower) =
        resolve_spending_outcome(&gate, &ratios, n, wins, p, fallback)?;
    Ok(Decision {
        clusters: n,
        pairs: rows.len() as u64,
        wins,
        p,
        median_ratio,
        slowdowns,
        worst_ratio,
        below_minimum,
        commitment: gate.commitment,
        evidence,
        status,
        required_wins,
        cumulative_null_crossing,
        alpha,
        lower,
    })
}

/// Alias for [`decide_with_history`] at the prior-run call site.
///
/// # Errors
///
/// Returns [`StatsError::Value`] under the same conditions as
/// [`decide_with_history`].
pub fn decide_with_prior(spec: &Value, rows: &[Value], history: &[PriorRun]) -> Result<Decision> {
    decide_with_history(spec, rows, history)
}

type SpendingOutcome = (Status, Option<u64>, Option<f64>, Option<f64>, Number);

fn resolve_spending_outcome(
    gate: &GatePlan,
    ratios: &[BigRational],
    n: u64,
    wins: u64,
    p: f64,
    fallback: Status,
) -> Result<SpendingOutcome> {
    if gate.spending == Some(Spending::Exact) {
        let schedule = boundaries(&gate.looks, gate.family)?;
        let entry = gate
            .looks
            .iter()
            .position(|look| *look == n)
            .and_then(|position| schedule.get(position));
        let Some(boundary) = entry else {
            return Err(StatsError::Value(
                "unscheduled look or partial cluster".to_owned(),
            ));
        };
        let required = boundary.required_wins;
        let status = if wins >= required {
            Status::Pass
        } else {
            fallback
        };
        let lower = if required >= 1 && required <= n {
            let idx = usize::try_from(n - required)
                .map_err(|_| StatsError::Value("invalid count".to_owned()))?;
            lower_number(&ratios[idx])?
        } else {
            Number::from(0u64)
        };
        return Ok((
            status,
            Some(required),
            Some(boundary.cumulative_null_crossing),
            None,
            lower,
        ));
    }
    #[allow(clippy::cast_precision_loss)]
    let comparisons = (u128::from(gate.family) * u128::from(looks_width(gate))) as f64;
    let alpha = 0.05 / comparisons;
    // Invert the sign test to get a simultaneous one-sided lower bound.
    let mut lo: u64 = 0;
    let mut hi: u64 = n;
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if tail(n, n - mid + 1)? <= alpha {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let status = if p <= alpha { Status::Pass } else { fallback };
    let lower = if lo > 0 {
        let idx =
            usize::try_from(lo - 1).map_err(|_| StatsError::Value("invalid count".to_owned()))?;
        lower_number(&ratios[idx])?
    } else {
        Number::from(0u64)
    };
    Ok((status, None, None, Some(alpha), lower))
}

/// Look count as a widening-free unsigned value.
fn looks_width(gate: &GatePlan) -> u64 {
    u64::try_from(gate.looks.len()).unwrap_or(u64::MAX)
}

/// Lowest passing ratio as a JSON number, rejecting out-of-range floats.
fn lower_number(ratio: &BigRational) -> Result<Number> {
    let float = ratio.to_f64().unwrap_or(f64::INFINITY);
    Number::from_f64(float).ok_or_else(|| {
        StatsError::Value("Out of range float values are not JSON compliant".to_owned())
    })
}

/// Validate the equivalence checks recorded for one evidence pair.
fn require_checks(case: &str, names: &[String], evidence: Option<&Value>) -> Result<()> {
    let case = sanitize_report_text(normalize_identifier(case));
    let both_arms = || StatsError::Value(format!("{case}: expected check results for both arms"));
    let Some(map) = evidence.and_then(Value::as_object) else {
        return Err(both_arms());
    };
    if map.len() != 2 || !map.contains_key("baseline") || !map.contains_key("candidate") {
        return Err(both_arms());
    }
    for (arm, results) in map {
        let differ = StatsError::Value(format!("{case}: {arm} checks differ from plan"));
        let Some(checks) = results.as_object() else {
            return Err(differ);
        };
        if checks.len() != names.len() || !names.iter().all(|name| checks.contains_key(name)) {
            return Err(differ);
        }
        let failed: Vec<&str> = names
            .iter()
            .filter(|name| checks.get(*name) != Some(&Value::Bool(true)))
            .map(String::as_str)
            .collect();
        if !failed.is_empty() {
            return Err(StatsError::Value(format!(
                "{case}: {arm} failed checks: {}",
                failed.join(", ")
            )));
        }
    }
    Ok(())
}

/// Extract and validate the fields of a plan document.
fn extract_request(spec: &Value) -> Result<(PlanInput, Option<Vec<EvidenceReceipt>>)> {
    let labels_error = || StatsError::Value("missing labels or identical revisions".to_owned());
    let schedule_error = || StatsError::Value("invalid look schedule".to_owned());
    let family_error =
        || StatsError::Value("specify number of comparisons and minimum speedup >= 1".to_owned());
    let checks_error =
        || StatsError::Value("checks must be a nonempty list of unique names".to_owned());
    let Some(map) = spec.as_object() else {
        return Err(StatsError::Value("plan must be an object".to_owned()));
    };
    for key in map.keys() {
        if !matches!(
            key.as_str(),
            "cases"
                | "baseline"
                | "candidate"
                | "environment"
                | "metric"
                | "minimum"
                | "family"
                | "looks"
                | "spending"
                | "checks"
                | "prior"
                | "commitment"
        ) {
            return Err(StatsError::Value(format!(
                "plan() got an unexpected keyword argument '{key}'"
            )));
        }
    }
    let missing =
        |name: &str| StatsError::Value(format!("plan() missing required argument '{name}'"));
    let text_field = |name: &str| -> Result<String> {
        map.get(name)
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(labels_error)
    };
    let baseline = text_field("baseline")?;
    let candidate = text_field("candidate")?;
    let environment = text_field("environment")?;
    let metric = text_field("metric")?;
    let cases_value = map.get("cases").ok_or_else(|| missing("cases"))?;
    let mut cases = Vec::new();
    let Some(rows) = cases_value.as_array() else {
        return Err(labels_error());
    };
    for row in rows {
        let valid = matches!(
            row.as_array(),
            Some(pair) if pair.len() == 2
        ) && matches!((row[0].as_str(), row[1].as_str()), (Some(_), Some(_)));
        if !valid {
            return Err(labels_error());
        }
        if let (Some(case), Some(cluster)) = (row[0].as_str(), row[1].as_str()) {
            cases.push((case.to_owned(), cluster.to_owned()));
        }
    }
    let minimum = map
        .get("minimum")
        .and_then(Value::as_number)
        .cloned()
        .ok_or_else(family_error)?;
    let family = map
        .get("family")
        .and_then(Value::as_u64)
        .ok_or_else(family_error)?;
    let looks_value = map.get("looks").ok_or_else(|| missing("looks"))?;
    let Some(entries) = looks_value.as_array() else {
        return Err(schedule_error());
    };
    let mut looks = Vec::with_capacity(entries.len());
    for entry in entries {
        looks.push(
            entry
                .as_u64()
                .filter(|look| *look >= 1)
                .ok_or_else(schedule_error)?,
        );
    }
    let spending = match map.get("spending") {
        None => Spending::Bonferroni,
        Some(Value::String(rule)) if rule == "exact" => Spending::Exact,
        Some(Value::String(rule)) if rule == "bonferroni" => Spending::Bonferroni,
        Some(_) => return Err(StatsError::Value("unknown spending rule".to_owned())),
    };
    let checks = match map.get("checks") {
        None => None,
        Some(value) => {
            let Some(entries) = value.as_array() else {
                return Err(checks_error());
            };
            let mut names = Vec::with_capacity(entries.len());
            for entry in entries {
                names.push(entry.as_str().map(str::to_owned).ok_or_else(checks_error)?);
            }
            Some(names)
        }
    };
    let prior = match map.get("prior") {
        None => None,
        Some(value) => Some(parse_receipts(value)?),
    };
    Ok((
        PlanInput {
            cases,
            baseline,
            candidate,
            environment,
            metric,
            minimum,
            family,
            looks,
            spending,
            checks,
        },
        prior,
    ))
}

/// Validate a plan document exactly, including its declared prior receipts.
fn validated(spec: &Value) -> Result<GatePlan> {
    let (input, prior) = extract_request(spec)?;
    let gate = plan_with_prior(input, prior)?;
    let canonical =
        serde_json::to_value(&gate).map_err(|_| StatsError::Value("plan changed".to_owned()))?;
    if canonical != *spec {
        return Err(StatsError::Value("plan changed".to_owned()));
    }
    Ok(gate)
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::needless_pass_by_value,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unwrap_used
)]
mod tests {
    use super::*;
    use serde_json::json;

    fn cases(name: &str, n: usize) -> Vec<(String, String)> {
        (0..n)
            .map(|index| (format!("{name}{index}"), format!("{name}-cluster{index}")))
            .collect()
    }

    fn request(items: &[(String, String)]) -> PlanInput {
        let mut looks = vec![3_u64, items.len() as u64];
        looks.sort_unstable();
        looks.dedup();
        PlanInput {
            cases: items.to_vec(),
            baseline: "A".to_owned(),
            candidate: "B".to_owned(),
            environment: "host".to_owned(),
            metric: "ms".to_owned(),
            minimum: Number::from_f64(1.1).expect("fixture minimum"),
            family: 1,
            looks,
            spending: Spending::Bonferroni,
            checks: None,
        }
    }

    fn freeze(
        items: &[(String, String)],
        candidate: &str,
        prior: Option<Vec<EvidenceReceipt>>,
    ) -> GatePlan {
        let mut input = request(items);
        input.candidate = candidate.to_owned();
        plan_with_prior(input, prior).expect("fixture plan")
    }

    fn spec(gate: &GatePlan) -> Value {
        serde_json::to_value(gate).expect("serialized fixture plan")
    }

    fn acquire(gate: &GatePlan, value: f64) -> Vec<Value> {
        gate.cases
            .iter()
            .map(|(case, cluster)| {
                json!({
                    "case": case,
                    "cluster": cluster,
                    "baseline": 10,
                    "candidate": value,
                    "equivalent": true,
                    "commitment": gate.commitment,
                })
            })
            .collect()
    }

    fn prior(gate: &GatePlan, rows: &[Value]) -> PriorRun {
        (spec(gate), rows.to_vec())
    }

    fn error_text(error: StatsError) -> String {
        error.to_string()
    }

    #[test]
    fn seen_cases_cannot_confirm_a_changed_plan() {
        let old = freeze(&cases("a", 6), "B", None);
        let rows = acquire(&old, 10.0);
        let history = vec![prior(&old, &rows)];
        let receipt = receipts(&cases("b", 6), &history).expect("fresh cases");
        assert_eq!(
            receipt,
            vec![EvidenceReceipt {
                commitment: old.commitment.clone(),
                evidence: decide(&spec(&old), &rows)
                    .expect("fixture decision")
                    .evidence,
            }]
        );
        let reused = error_text(receipts(&cases("a", 6), &history).expect_err("reused cases"));
        assert!(reused.contains("already seen"), "{reused}");
        assert!(reused.contains("a0"), "{reused}");
        let cluster = error_text(
            receipts(&[("fresh".to_owned(), "a-cluster0".to_owned())], &history)
                .expect_err("reused cluster"),
        );
        assert!(cluster.contains("already seen"), "{cluster}");
        assert!(cluster.contains("fresh"), "{cluster}");
        let moved = error_text(
            receipts(&[("a0".to_owned(), "fresh".to_owned())], &history).expect_err("reused case"),
        );
        assert!(moved.contains("already seen"), "{moved}");
        assert!(moved.contains("a0"), "{moved}");
        let changed = freeze(&cases("a", 6), "B2", Some(receipt));
        let decision = decide_with_history(&spec(&changed), &acquire(&changed, 5.0), &history);
        assert!(error_text(decision.expect_err("scoring must refuse")).contains("already seen"));
    }

    #[test]
    fn scoring_replays_exactly_the_declared_evidence() {
        let old = freeze(&cases("a", 6), "B", None);
        let rows = acquire(&old, 10.0);
        let declared = receipts(&cases("b", 6), &[prior(&old, &rows)]).expect("receipts");
        let plan = freeze(&cases("b", 6), "B2", Some(declared));
        assert_eq!(
            decide_with_history(&spec(&plan), &acquire(&plan, 5.0), &[prior(&old, &rows)])
                .expect("exact replay")
                .status,
            Status::Pass
        );
        let mut changed_rows = rows.clone();
        changed_rows[0]["candidate"] = json!(9);
        for history in [
            Vec::new(),
            vec![prior(&old, &rows[..3])],
            vec![prior(&old, &changed_rows)],
            vec![prior(&old, &rows), prior(&old, &rows)],
        ] {
            assert!(
                decide_with_history(&spec(&plan), &acquire(&plan, 5.0), &history).is_err(),
                "{history:?}"
            );
        }
        let legacy = freeze(&cases("b", 6), "B2", None);
        assert!(
            !spec(&legacy)
                .as_object()
                .is_some_and(|map| map.contains_key("prior"))
        );
        let differs = decide_with_history(
            &spec(&legacy),
            &acquire(&legacy, 5.0),
            &[prior(&old, &rows)],
        )
        .expect_err("legacy plan has no declared prior");
        assert!(error_text(differs).contains("prior evidence differs"));
    }

    #[test]
    fn replay_cannot_replace_a_missing_run_with_another_declared_run() {
        let a = freeze(&cases("a", 6), "B", None);
        let b = freeze(&cases("b", 6), "B", None);
        let first = prior(&a, &acquire(&a, 10.0));
        let second = prior(&b, &acquire(&b, 10.0));
        let declared =
            receipts(&cases("c", 6), &[first.clone(), second.clone()]).expect("receipts");
        let plan = freeze(&cases("c", 6), "B", Some(declared));
        assert_eq!(
            decide_with_history(&spec(&plan), &acquire(&plan, 5.0), &[second, first.clone()])
                .expect("out of order replay")
                .status,
            Status::Pass
        );
        assert!(
            decide_with_history(&spec(&plan), &acquire(&plan, 5.0), &[first.clone(), first])
                .is_err()
        );
    }

    #[test]
    fn failed_and_partial_evidence_spends_only_opened_cases() {
        let old = freeze(&cases("a", 6), "B", None);
        let mut rows = acquire(&old, 5.0);
        rows.truncate(2);
        rows[1]["candidate"] = Value::Null;
        rows[1]["error"] = json!("timeout");
        rows[1]["equivalent"] = json!(false);
        assert!(decide(&spec(&old), &rows).is_err());
        let all = cases("a", 6);
        assert!(receipts(&all[2..], &[prior(&old, &rows)]).is_ok());
        let reused =
            receipts(&all[1..], &[prior(&old, &rows)]).expect_err("opened case must stay spent");
        let reused_text = error_text(reused);
        assert!(reused_text.contains("already seen"));
        assert!(reused_text.contains("a1"));
    }

    #[test]
    fn prior_evidence_must_match_its_plan() {
        let old = freeze(&cases("a", 6), "B", None);
        let rows = acquire(&old, 5.0);
        let mut extra = rows.clone();
        extra.push(rows[0].clone());
        let mut cluster = rows.clone();
        cluster[0]["cluster"] = json!("x");
        let mut commitment = rows.clone();
        commitment[0]["commitment"] = json!("x");
        for bad in [
            Vec::new(),
            extra,
            rows[1..].to_vec(),
            vec![Value::Null],
            cluster,
            commitment,
        ] {
            assert!(receipts(&cases("b", 6), &[(spec(&old), bad)]).is_err());
        }
        let mut changed = spec(&old);
        changed["minimum"] = json!(1.2);
        for bad in [changed, json!({}), Value::Null] {
            assert!(receipts(&cases("b", 6), &[(bad, rows.clone())]).is_err());
        }
    }

    #[test]
    fn history_of_a_prior_plan_must_also_be_declared() {
        let first = freeze(&cases("a", 6), "B", None);
        let one = prior(&first, &acquire(&first, 10.0));
        let declared = receipts(&cases("b", 6), std::slice::from_ref(&one)).expect("first receipt");
        let second = freeze(&cases("b", 6), "B2", Some(declared));
        let two = prior(&second, &acquire(&second, 10.0));
        let omitted = receipts(&cases("a", 6), std::slice::from_ref(&two))
            .expect_err("inherited prior must be declared");
        assert!(error_text(omitted).contains("omits"));
        let reused = receipts(&cases("a", 6), &[two.clone(), one.clone()])
            .expect_err("opened cases must stay spent");
        assert!(error_text(reused).contains("already seen"));
        let third_declared =
            receipts(&cases("c", 6), &[two.clone(), one.clone()]).expect("third receipt");
        let third = freeze(&cases("c", 6), "B3", Some(third_declared));
        assert_eq!(
            decide_with_history(&spec(&third), &acquire(&third, 5.0), &[one, two])
                .expect("full inherited replay")
                .status,
            Status::Pass
        );
    }

    #[test]
    fn malformed_receipts_are_refused() {
        let digest = "0".repeat(64);
        let bad = [
            json!(null),
            json!([]),
            json!("x"),
            json!([null]),
            json!([{}]),
            json!([{"commitment": "x", "evidence": "y"}]),
            json!([
                {"commitment": &digest, "evidence": &digest},
                {"commitment": &digest, "evidence": &digest}
            ]),
        ];
        for value in bad {
            let error = plan_with_prior_value(request(&cases("a", 6)), Some(&value))
                .expect_err("malformed receipts must fail");
            assert!(error_text(error).contains("prior"));
        }
    }

    #[test]
    fn legacy_commitment_is_unchanged() {
        let gate = freeze(&cases("a", 6), "B", None);
        assert_eq!(
            gate.commitment,
            "8e5067faf34c8822fd59234888292dc967aa0304194a151a1bb9849d3e4633c9"
        );
    }

    #[test]
    fn identifiers_match_exactly_after_trimming_and_report_safely() {
        let old = freeze(
            &[
                (" a0 ".to_owned(), "g0".to_owned()),
                ("b1".to_owned(), "g1".to_owned()),
                ("bad\u{1}".to_owned(), "g2".to_owned()),
            ],
            "B",
            None,
        );
        let history = vec![prior(&old, &acquire(&old, 10.0))];
        let mut aliased_rows = acquire(&old, 10.0);
        for row in &mut aliased_rows {
            if let Some(map) = row.as_object_mut() {
                if let Some(case) = map.remove("case") {
                    map.insert("case_id".to_owned(), case);
                }
                if let Some(cluster) = map.remove("cluster") {
                    map.insert("cluster_id".to_owned(), cluster);
                }
            }
        }
        assert!(receipts(&cases("c", 3), &[prior(&old, &aliased_rows)]).is_ok());
        let disjoint = receipts(
            &[
                ("A0".to_owned(), "fresh".to_owned()),
                (" a00 ".to_owned(), "fresh".to_owned()),
            ],
            &history,
        )
        .expect("disjoint identifier passes");
        assert_eq!(disjoint.len(), 1);
        let refused = error_text(
            receipts(
                &[
                    ("b1".to_owned(), "fresh".to_owned()),
                    ("a0".to_owned(), "fresh".to_owned()),
                ],
                &history,
            )
            .expect_err("both identifiers are spent"),
        );
        assert!(refused.ends_with("a0, b1"), "{refused}");
        let control = error_text(
            receipts(&[("bad\u{1}".to_owned(), "fresh".to_owned())], &history)
                .expect_err("control identifier is spent"),
        );
        assert!(control.contains("\\u{1}"), "{control}");
        assert!(!control.contains('\u{1}'), "{control}");
    }

    #[test]
    fn normalized_identifiers_cannot_pseudo_replicate_clusters() {
        let input = vec![
            ("case-a".to_owned(), " cluster ".to_owned()),
            (" case-a ".to_owned(), " cluster ".to_owned()),
            ("case-b".to_owned(), "cluster".to_owned()),
        ];
        assert_eq!(
            error_text(plan(request(&input)).expect_err("alias must fail")),
            "duplicate case"
        );
        let separate = vec![
            ("case-a".to_owned(), " cluster ".to_owned()),
            ("case-b".to_owned(), "cluster".to_owned()),
        ];
        let mut request = request(&separate);
        request.looks = vec![1];
        let gate = plan(request).expect("canonical plan");
        assert_eq!(gate.cases[0].1, "cluster");
        assert_eq!(gate.looks, vec![1]);
    }

    #[test]
    fn convolution_and_report_sanitizing_have_hard_bounds() {
        assert!(boundaries(&[MAX_CONVOLUTION_COUNT.saturating_add(1)], 1).is_err());
        assert_eq!(
            sanitize_report_text("x\u{200b}\u{e0001}\u{fe0f}"),
            "x\\u{200b}\\u{e0001}\\u{fe0f}"
        );
    }
}
