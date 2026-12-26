//! Distinguish learned skill content from reminder and plain text effects.
//!
//! Any extra text, or one line pointing at the rule, can raise a score. This
//! compares recorded runs of the learned text with an unrelated text of equal
//! length, a one-line reminder and no skill. It follows a matched-baselines
//! report that cleared. It runs no model.

use std::collections::{BTreeMap, BTreeSet};

use hermes_evolve_stats::permutation::{PairedPermutationOptions, paired_permutation_pvalue_exact};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use serde_json::{Map, Value};

use crate::attempt_ledger::{Cell, Recorded};
use crate::error::{Result, VerificationError};
use crate::harness::sha256;
use crate::json::is_sha256;
use crate::matched_baselines::{SHARED, check_plan};
use crate::util::{finite_f64_value, rational_to_f64};

/// Limit of the claim supported by this report.
pub const SCOPE: &str = "recorded placebo panel only; not permission to apply";
/// Significance level required of every contrast.
pub const ALPHA: f64 = 0.05;
/// The four arms compared by a placebo panel, in report order.
pub const ARMS: [&str; 4] = ["learned", "unrelated", "reminder", "absent"];
/// The three arms that carry a text.
pub const TEXTS: [&str; 3] = ["learned", "unrelated", "reminder"];
/// Shared words in a row that count as copied text.
pub const RUN: usize = 8;

const PLAN: [&str; 13] = [
    "tasks_sha256",
    "grader_sha256",
    "settings_sha256",
    "matched_sha256",
    "base_sha256",
    "arms",
    "terms",
    "learned_from",
    "families",
    "repeats",
    "max_requests",
    "max_attempts",
    "min_gain_points",
];
const RESULTS: [&str; 3] = ["tasks_sha256", "grader_sha256", "rows"];
const ROW: [&str; 5] = ["arm", "task", "variant", "repeat", "attempts"];
/// Fields of one scored attempt inside a results row.
pub(crate) const ATTEMPT: [&str; 6] = [
    "run",
    "loaded",
    "base_sha256",
    "settings_sha256",
    "requests",
    "passed",
];

fn value_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(message.into())
}

fn python_whitespace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{1c}'..='\u{1f}')
}

fn named(text: &str) -> bool {
    !text.chars().all(python_whitespace)
}

fn exact_fields(object: &Map<String, Value>, fields: &[&str], message: &str) -> Result<()> {
    if object.len() == fields.len() && fields.iter().all(|field| object.contains_key(*field)) {
        Ok(())
    } else {
        Err(value_error(message))
    }
}

/// One family's member tasks and their variant names.
pub(crate) type FamilyMembers<'a> = (&'a str, Vec<(&'a str, Vec<&'a str>)>);

/// A validated content-placebo plan: roster, budgets, and arm digests.
pub(crate) struct PlaceboPlan<'a> {
    /// The validated plan object.
    pub(crate) object: &'a Map<String, Value>,
    /// Task name to its variant names, across every family.
    pub(crate) tasks: BTreeMap<&'a str, Vec<&'a str>>,
    /// Families in plan order, each with its member tasks and variants.
    pub(crate) families: Vec<FamilyMembers<'a>>,
    /// Repeats scored per task, arm and variant.
    pub(crate) repeats: i64,
    /// Maximum attempts recorded for one task repeat.
    pub(crate) max_attempts: i64,
    /// Shared request budget of one attempt.
    pub(crate) max_requests: i64,
    /// Minimum mean gain in points over each control.
    pub(crate) min_gain_points: i64,
}

impl PlaceboPlan<'_> {
    fn arms(&self) -> Result<&Map<String, Value>> {
        self.object
            .get("arms")
            .and_then(Value::as_object)
            .ok_or_else(|| value_error("plan must name the four arms, with no skill for absent"))
    }

    fn arm_digest(&self, arm: &str) -> Option<&Value> {
        self.arms()
            .ok()
            .and_then(|arms| arms.get(arm))
            .filter(|value| !value.is_null())
    }

    fn terms(&self) -> Result<Vec<String>> {
        let items = self
            .object
            .get("terms")
            .and_then(Value::as_array)
            .ok_or_else(|| value_error("plan needs key terms"))?;
        items
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::to_lowercase)
                    .ok_or_else(|| value_error("plan needs key terms"))
            })
            .collect()
    }
}

/// Whether a value is a list of distinct named strings.
pub(crate) fn is_name_list(values: Option<&Value>) -> bool {
    let Some(items) = values.and_then(Value::as_array) else {
        return false;
    };
    if !items.iter().all(|item| item.as_str().is_some_and(named)) {
        return false;
    }
    let unique: BTreeSet<&str> = items
        .iter()
        .filter_map(|item| item.as_str())
        .collect::<BTreeSet<_>>();
    unique.len() == items.len()
}

fn bounded_count(value: Option<&Value>, low: i64, high: i64) -> bool {
    value.is_some_and(|value| {
        let Some(count) = value.as_i64() else {
            return false;
        };
        (low..=high).contains(&count)
    })
}

/// Count words the way Python `str.split()` splits them.
fn python_word_count(text: &str) -> u64 {
    u64::try_from(
        text.split(python_whitespace)
            .filter(|word| !word.is_empty())
            .count(),
    )
    .unwrap_or(u64::MAX)
}

/// Count lines the way Python `str.splitlines()` splits them.
fn python_line_count(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let is_terminator = |character: char| {
        matches!(
            character,
            '\n' | '\r'
                | '\u{b}'
                | '\u{c}'
                | '\u{1c}'
                | '\u{1d}'
                | '\u{1e}'
                | '\u{85}'
                | '\u{2028}'
                | '\u{2029}'
        )
    };
    let mut terminators = 0_usize;
    let mut chars = text.chars().peekable();
    while let Some(character) = chars.next() {
        if character == '\r' {
            terminators += 1;
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
        } else if is_terminator(character) {
            terminators += 1;
        }
    }
    if text.chars().last().is_some_and(is_terminator) {
        terminators
    } else {
        terminators + 1
    }
}

/// Report whether the text has no leading or trailing Python whitespace.
fn is_stripped(text: &str) -> bool {
    match (text.chars().next(), text.chars().last()) {
        (Some(first), Some(last)) => !python_whitespace(first) && !python_whitespace(last),
        _ => true,
    }
}

/// Extract the word tokens a copy check compares.
fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|character: char| !(character.is_alphanumeric() || character == '_'))
        .filter(|word| !word.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Every run of `n` consecutive words, as a set.
fn word_runs(text: &str, n: usize) -> BTreeSet<Vec<String>> {
    let tokens = words(text);
    let mut runs = BTreeSet::new();
    if tokens.len() >= n {
        for start in 0..=(tokens.len() - n) {
            runs.insert(tokens[start..start + n].to_vec());
        }
    }
    runs
}

/// Text sizes per arm, as the report records them.
#[allow(clippy::cognitive_complexity)]
fn check_texts(plan: &PlaceboPlan<'_>, texts: &Value) -> Result<Value> {
    let texts_object = texts
        .as_object()
        .ok_or_else(|| value_error("texts must hold exactly the three skills"))?;
    if texts_object.len() != TEXTS.len() || !TEXTS.iter().all(|arm| texts_object.contains_key(*arm))
    {
        return Err(value_error("texts must hold exactly the three skills"));
    }
    let arms = plan.arms()?;
    let mut sizes: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
    for arm in TEXTS {
        let text = texts_object
            .get(arm)
            .and_then(Value::as_str)
            .ok_or_else(|| value_error(format!("{arm} text must be a stripped body")))?;
        if !named(text) || !is_stripped(text) {
            return Err(value_error(format!("{arm} text must be a stripped body")));
        }
        let planned = arms
            .get(arm)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if planned != sha256(text.as_bytes()) {
            return Err(value_error(format!("{arm} text is not the planned one")));
        }
        let byte_count = u64::try_from(text.len())
            .map_err(|_| value_error(format!("{arm} text must be a stripped body")))?;
        sizes.insert(arm, (byte_count, python_word_count(text)));
    }
    let (learned_bytes, learned_words) = *sizes
        .get("learned")
        .ok_or_else(|| value_error("texts must hold exactly the three skills"))?;
    let (unrelated_bytes, unrelated_words) = *sizes
        .get("unrelated")
        .ok_or_else(|| value_error("texts must hold exactly the three skills"))?;
    if unrelated_bytes.abs_diff(learned_bytes).saturating_mul(50) > learned_bytes
        || unrelated_words.abs_diff(learned_words).saturating_mul(50) > learned_words
    {
        return Err(value_error(
            "unrelated text must match the learned one within 2% in bytes and words",
        ));
    }
    let reminder = texts_object
        .get("reminder")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            value_error(
                "reminder must be one line of at most 30 words and a quarter of the learned text",
            )
        })?;
    let (_, reminder_words) = *sizes
        .get("reminder")
        .ok_or_else(|| value_error("texts must hold exactly the three skills"))?;
    if python_line_count(reminder) != 1
        || reminder_words > 30
        || reminder_words.saturating_mul(4) > learned_words
    {
        return Err(value_error(
            "reminder must be one line of at most 30 words and a quarter of the learned text",
        ));
    }
    let lowered = |arm: &str| {
        texts_object
            .get(arm)
            .and_then(Value::as_str)
            .map_or_default(str::to_lowercase)
    };
    let learned = lowered("learned");
    let unrelated = lowered("unrelated");
    let reminder_lowered = lowered("reminder");
    let terms = plan.terms()?;
    if !terms.iter().all(|term| learned.contains(term)) {
        return Err(value_error("every key term must occur in the learned text"));
    }
    if terms.iter().any(|term| unrelated.contains(term)) {
        return Err(value_error("unrelated text contains a key term"));
    }
    if !terms.iter().any(|term| reminder_lowered.contains(term)) {
        return Err(value_error("reminder must name a key term"));
    }
    let learned_text = texts_object
        .get("learned")
        .and_then(Value::as_str)
        .ok_or_else(|| value_error("texts must hold exactly the three skills"))?;
    let unrelated_text = texts_object
        .get("unrelated")
        .and_then(Value::as_str)
        .ok_or_else(|| value_error("texts must hold exactly the three skills"))?;
    if !word_runs(learned_text, RUN).is_disjoint(&word_runs(unrelated_text, RUN)) {
        return Err(value_error("unrelated text copies the learned text"));
    }
    let mut size = Map::new();
    for arm in TEXTS {
        let (byte_count, word_count) = *sizes
            .get(arm)
            .ok_or_else(|| value_error("texts must hold exactly the three skills"))?;
        let mut entry = Map::new();
        entry.insert("bytes".to_owned(), Value::from(byte_count));
        entry.insert("words".to_owned(), Value::from(word_count));
        size.insert(arm.to_owned(), Value::Object(entry));
    }
    Ok(Value::Object(size))
}

/// Validate a placebo plan and extract its typed roster and budgets.
#[allow(clippy::cognitive_complexity)]
pub(crate) fn check_placebo_plan(plan: &Value) -> Result<PlaceboPlan<'_>> {
    let object = plan
        .as_object()
        .ok_or_else(|| value_error("plan has missing or extra fields"))?;
    let ledger_optional = object
        .keys()
        .filter(|key| key.as_str() == "attempt_ledger")
        .count();
    if object.len() != PLAN.len() + ledger_optional
        || !PLAN.iter().all(|field| object.contains_key(*field))
    {
        return Err(value_error("plan has missing or extra fields"));
    }
    match object.get("attempt_ledger") {
        None | Some(Value::Bool(true)) => {}
        Some(_) => return Err(value_error("attempt_ledger must be true or left out")),
    }
    let mut digest_fields = SHARED.to_vec();
    digest_fields.extend_from_slice(&["matched_sha256", "base_sha256"]);
    if !digest_fields
        .iter()
        .all(|field| object.get(*field).is_some_and(is_sha256))
    {
        return Err(value_error("plan needs its digests"));
    }
    let arms = object
        .get("arms")
        .and_then(Value::as_object)
        .ok_or_else(|| value_error("plan must name the four arms, with no skill for absent"))?;
    if arms.len() != ARMS.len()
        || !ARMS.iter().all(|arm| arms.contains_key(*arm))
        || arms.get("absent") != Some(&Value::Null)
    {
        return Err(value_error(
            "plan must name the four arms, with no skill for absent",
        ));
    }
    let mut text_digests = BTreeSet::new();
    for arm in TEXTS {
        match arms.get(arm) {
            Some(digest) if is_sha256(digest) => {
                text_digests.insert(digest.as_str().unwrap_or_default());
            }
            _ => return Err(value_error("texts must differ")),
        }
    }
    if text_digests.len() != TEXTS.len() {
        return Err(value_error("texts must differ"));
    }
    let terms = object.get("terms");
    if !is_name_list(terms) || terms.and_then(Value::as_array).is_none_or(Vec::is_empty) {
        return Err(value_error("plan needs key terms"));
    }
    let families = object
        .get("families")
        .and_then(Value::as_object)
        .ok_or_else(|| value_error("plan needs named task families"))?;
    if !families.keys().all(|family| named(family)) {
        return Err(value_error("plan needs named task families"));
    }
    if families.len() < 5 {
        return Err(value_error(
            "fewer than five families can never reach p < 0.05",
        ));
    }
    let learned_from = object.get("learned_from");
    if !is_name_list(learned_from)
        || learned_from
            .and_then(Value::as_array)
            .is_none_or(Vec::is_empty)
    {
        return Err(value_error("plan must list the families learned from"));
    }
    let learned_names: BTreeSet<&str> = learned_from
        .and_then(Value::as_array)
        .map_or_default(|items| items.iter().filter_map(Value::as_str).collect());
    if learned_names
        .iter()
        .any(|name| families.contains_key(*name))
    {
        return Err(value_error("a scored family was used for learning"));
    }
    let mut tasks: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut family_list = Vec::with_capacity(families.len());
    for (family, members) in families {
        let members_object = members
            .as_object()
            .ok_or_else(|| value_error("each family needs named tasks"))?;
        if members_object.is_empty() || !members_object.keys().all(|task| named(task)) {
            return Err(value_error("each family needs named tasks"));
        }
        let mut member_list = Vec::with_capacity(members_object.len());
        for (task, variants) in members_object {
            if tasks.contains_key(task.as_str())
                || !is_name_list(Some(variants))
                || variants.as_array().is_none_or(Vec::is_empty)
            {
                return Err(value_error("tasks and variants must be distinct"));
            }
            let names: Vec<&str> = variants
                .as_array()
                .map_or_default(|items| items.iter().filter_map(Value::as_str).collect());
            member_list.push((task.as_str(), names.clone()));
            tasks.insert(task.as_str(), names);
        }
        family_list.push((family.as_str(), member_list));
    }
    let limits = [
        ("repeats", 1_i64, 100_i64),
        ("max_attempts", 1, 10),
        ("max_requests", 1, 10_000),
        ("min_gain_points", 1, 100),
    ];
    for (field, low, high) in limits {
        if !bounded_count(object.get(field), low, high) {
            return Err(value_error(
                "repeats, budget or minimum gain is out of range",
            ));
        }
    }
    let count = |field: &str| {
        object
            .get(field)
            .and_then(Value::as_i64)
            .ok_or_else(|| value_error("repeats, budget or minimum gain is out of range"))
    };
    Ok(PlaceboPlan {
        object,
        tasks,
        families: family_list,
        repeats: count("repeats")?,
        max_attempts: count("max_attempts")?,
        max_requests: count("max_requests")?,
        min_gain_points: count("min_gain_points")?,
    })
}

/// Score one row's attempts. Only an attempt without a score may be retried.
pub(crate) fn cell_score(
    plan: &PlaceboPlan<'_>,
    arm: &str,
    attempts: &Value,
    seen: &mut BTreeSet<String>,
) -> Result<(Option<bool>, bool)> {
    let items = attempts
        .as_array()
        .ok_or_else(|| value_error("row broke the attempt limit"))?;
    let count =
        i64::try_from(items.len()).map_err(|_| value_error("row broke the attempt limit"))?;
    if count < 1 || count > plan.max_attempts {
        return Err(value_error("row broke the attempt limit"));
    }
    let ledger_planned = plan.object.contains_key("attempt_ledger");
    let artifact = plan.arm_digest(arm);
    let last = items.len() - 1;
    for (index, one) in items.iter().enumerate() {
        let object = one
            .as_object()
            .ok_or_else(|| value_error("attempt has missing or extra fields"))?;
        let is_lost = ledger_planned
            && object.len() == 2
            && object.contains_key("run")
            && object.contains_key("passed");
        if !is_lost {
            exact_fields(object, &ATTEMPT, "attempt has missing or extra fields")?;
        }
        let run = object
            .get("run")
            .and_then(Value::as_str)
            .filter(|run| named(run))
            .ok_or_else(|| value_error("run is unnamed or reused"))?;
        if !seen.insert(run.to_owned()) {
            return Err(value_error("run is unnamed or reused"));
        }
        if is_lost {
            if object.get("passed") != Some(&Value::Null) {
                return Err(value_error("an unfinished attempt has a score"));
            }
            continue;
        }
        let expected_loaded = match artifact {
            None => Value::Array(Vec::new()),
            Some(digest) => Value::Array(vec![digest.clone()]),
        };
        if object.get("loaded") != Some(&expected_loaded) {
            return Err(value_error("run loaded other skills than its arm's"));
        }
        if object.get("base_sha256") != plan.object.get("base_sha256") {
            return Err(value_error("run started from another state"));
        }
        if object.get("settings_sha256") != plan.object.get("settings_sha256") {
            return Err(value_error("run used other model settings"));
        }
        let passed = object.get("passed").unwrap_or(&Value::Null);
        let low = i64::from(!passed.is_null());
        if !bounded_count(object.get("requests"), low, plan.max_requests) {
            return Err(value_error("run broke the shared request budget"));
        }
        let passed = match passed {
            Value::Null => None,
            Value::Bool(flag) => Some(*flag),
            _ => return Err(value_error("passed must be true, false or null")),
        };
        if passed.is_some() && index != last {
            return Err(value_error("a scored attempt was retried"));
        }
    }
    let final_attempt = items[last]
        .as_object()
        .ok_or_else(|| value_error("attempt has missing or extra fields"))?;
    let passed = match final_attempt.get("passed") {
        Some(Value::Null) => None,
        Some(Value::Bool(flag)) => Some(*flag),
        _ => return Err(value_error("passed must be true, false or null")),
    };
    Ok((passed, count > 1))
}

/// Round like Python's `round(value, 2)` for finite values.
pub(crate) fn round_two(value: f64) -> Result<f64> {
    if !value.is_finite() || value == 0.0 {
        return Ok(value);
    }
    let scale = BigRational::from_integer(BigInt::from(100));
    let Some(scaled) = BigRational::from_float(value).map(|rational| rational * &scale) else {
        return Ok(value);
    };
    let numerator = scaled.numer().clone();
    let denominator = scaled.denom().clone();
    let negative = numerator.is_negative();
    let magnitude = num_traits::Signed::abs(&numerator);
    let mut rounded = &magnitude / &denominator;
    let remainder = &magnitude % &denominator;
    let doubled = &remainder * BigInt::from(2);
    match doubled.cmp(&denominator) {
        std::cmp::Ordering::Greater => rounded += BigInt::from(1),
        std::cmp::Ordering::Equal => {
            if (&rounded % BigInt::from(2)) != BigInt::from(0) {
                rounded += BigInt::from(1);
            }
        }
        std::cmp::Ordering::Less => {}
    }
    if negative {
        rounded = -rounded;
    }
    if rounded == BigInt::from(0) && value < 0.0 {
        return Ok(-0.0);
    }
    let result = BigRational::new(rounded, BigInt::from(100));
    rational_to_f64(&result)
}

/// One family's mean over its tasks of the fraction of complete repeats.
fn family_mean(
    plan: &PlaceboPlan<'_>,
    score: &BTreeMap<Cell, Option<bool>>,
    arm: &str,
    members: &[(&str, Vec<&str>)],
) -> BigRational {
    let repeats = BigInt::from(plan.repeats);
    let mut family_total = BigRational::zero();
    for (task, variants) in members {
        let mut passes = BigInt::from(0);
        for repeat in 0..plan.repeats {
            let complete = variants.iter().all(|variant| {
                score.get(&(
                    arm.to_owned(),
                    (*task).to_owned(),
                    (*variant).to_owned(),
                    repeat,
                )) == Some(&Some(true))
            });
            if complete {
                passes += BigInt::from(1);
            }
        }
        family_total += BigRational::new(passes, repeats.clone());
    }
    family_total / BigRational::from_integer(BigInt::from(members.len()))
}

/// Mean gain over equally weighted units, tested by flipping whole units. A
/// family is one unit unless grouped.
///
/// Returns the report entry, whose `gain_points` is rounded for display, and
/// the exact unrounded gain in points.
fn contrast(
    plan: &PlaceboPlan<'_>,
    score: &BTreeMap<Cell, Option<bool>>,
    control: &str,
    units: Option<&[Vec<String>]>,
) -> Result<(Value, BigRational)> {
    let mut learned_means: BTreeMap<&str, BigRational> = BTreeMap::new();
    let mut control_means: BTreeMap<&str, BigRational> = BTreeMap::new();
    for (family, members) in &plan.families {
        learned_means.insert(*family, family_mean(plan, score, "learned", members));
        control_means.insert(*family, family_mean(plan, score, control, members));
    }
    let groups: Vec<Vec<&str>> = match units {
        Some(groups) if !groups.is_empty() => groups
            .iter()
            .map(|unit| unit.iter().map(String::as_str).collect())
            .collect(),
        _ => plan
            .families
            .iter()
            .map(|(family, _)| vec![*family])
            .collect(),
    };
    let unit_means = |means: &BTreeMap<&str, BigRational>| -> Result<Vec<BigRational>> {
        groups
            .iter()
            .map(|unit| {
                if unit.is_empty() {
                    return Err(value_error("a unit holds no family"));
                }
                let mut sum = BigRational::zero();
                for family in unit {
                    sum += means.get(*family).ok_or_else(|| {
                        value_error("a unit names a family the plan does not have")
                    })?;
                }
                Ok(sum / BigRational::from_integer(BigInt::from(unit.len())))
            })
            .collect()
    };
    let learned_list = unit_means(&learned_means)?;
    let control_list = unit_means(&control_means)?;
    let learned_sum: BigRational = learned_list.iter().sum();
    let control_sum: BigRational = control_list.iter().sum();
    let unit_count = BigInt::from(groups.len());
    let gain = (learned_sum - control_sum) / BigRational::from_integer(unit_count);
    let options = PairedPermutationOptions {
        exact_max_n: 24,
        ..PairedPermutationOptions::default()
    };
    let p_value = paired_permutation_pvalue_exact(&control_list, &learned_list, options)?;
    let points = gain * BigInt::from(100);
    let margin = BigRational::from_integer(BigInt::from(plan.min_gain_points));
    let shown = points >= margin && p_value < ALPHA;
    let gain_points = round_two(rational_to_f64(&points)?)?;
    let mut entry = Map::new();
    entry.insert("gain_points".to_owned(), finite_f64_value(gain_points)?);
    entry.insert("p_value".to_owned(), finite_f64_value(p_value)?);
    entry.insert("shown".to_owned(), Value::from(shown));
    Ok((Value::Object(entry), points))
}

/// One control contrast as the report prints it, without the exact gain.
pub(crate) fn contrast_entry(
    plan: &PlaceboPlan<'_>,
    score: &BTreeMap<Cell, Option<bool>>,
    control: &str,
    units: Option<&[Vec<String>]>,
) -> Result<Value> {
    contrast(plan, score, control, units).map(|(entry, _)| entry)
}

/// The exact unrounded gain in points of the learned arm over one control,
/// with families grouped into equally weighted units.
///
/// A report entry rounds `gain_points` for display; this returns the exact
/// rational behind it, so two gains that display alike still rank correctly.
pub fn contrast_exact_gain(
    plan: &Value,
    score: &BTreeMap<Cell, Option<bool>>,
    control: &str,
    units: Option<&[Vec<String>]>,
) -> Result<BigRational> {
    let placebo = check_placebo_plan(plan)?;
    contrast(&placebo, score, control, units).map(|(_, exact)| exact)
}

/// One family's exact gain in points over each control arm, as the scorer
/// computes it with that family as its only unit.
pub(crate) fn family_gain_points(
    plan: &PlaceboPlan<'_>,
    score: &BTreeMap<Cell, Option<bool>>,
    members: &[(&str, Vec<&str>)],
) -> Vec<BigRational> {
    let learned = family_mean(plan, score, "learned", members);
    ARMS.iter()
        .copied()
        .skip(1)
        .map(|control| {
            let mean = family_mean(plan, score, control, members);
            (&learned - &mean) * BigInt::from(100)
        })
        .collect()
}

/// Scores, retried cells, and request totals collected from the results rows.
struct PanelScores {
    /// Final score of every planned cell.
    score: BTreeMap<Cell, Option<bool>>,
    /// Cells that recorded more than one attempt.
    retried: BTreeSet<Cell>,
    /// Requests summed per arm, a lower bound with unfinished attempts.
    requests: BTreeMap<String, u64>,
}

/// Validate every results row and collect its scores and request totals.
#[allow(clippy::cognitive_complexity)]
fn collect_rows(placebo: &PlaceboPlan<'_>, rows: &[Value]) -> Result<PanelScores> {
    let mut score: BTreeMap<Cell, Option<bool>> = BTreeMap::new();
    let mut retried: BTreeSet<Cell> = BTreeSet::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut requests: BTreeMap<String, u64> =
        ARMS.iter().map(|arm| ((*arm).to_owned(), 0)).collect();
    for row in rows {
        let row_object = row
            .as_object()
            .ok_or_else(|| value_error("row has missing or extra fields"))?;
        exact_fields(row_object, &ROW, "row has missing or extra fields")?;
        let arm = row_object
            .get("arm")
            .and_then(Value::as_str)
            .filter(|arm| named(arm))
            .ok_or_else(|| value_error("row is unnamed"))?;
        let task = row_object
            .get("task")
            .and_then(Value::as_str)
            .filter(|task| named(task))
            .ok_or_else(|| value_error("row is unnamed"))?;
        let variant = row_object
            .get("variant")
            .and_then(Value::as_str)
            .filter(|variant| named(variant))
            .ok_or_else(|| value_error("row is unnamed"))?;
        let repeat = row_object
            .get("repeat")
            .and_then(Value::as_i64)
            .ok_or_else(|| value_error("row is unnamed"))?;
        let key: Cell = (arm.to_owned(), task.to_owned(), variant.to_owned(), repeat);
        if score.contains_key(&key) || !ARMS.contains(&arm) {
            return Err(value_error("row is repeated or has an unknown arm"));
        }
        let attempts = row_object
            .get("attempts")
            .ok_or_else(|| value_error("row has missing or extra fields"))?;
        let (value, again) = cell_score(placebo, arm, attempts, &mut seen)?;
        score.insert(key.clone(), value);
        if again {
            retried.insert(key.clone());
        }
        let total = attempts
            .as_array()
            .map_or(&[][..], Vec::as_slice)
            .iter()
            .try_fold(0_i64, |total, one| {
                let requests = one.get("requests").and_then(Value::as_i64).unwrap_or(0);
                total
                    .checked_add(requests)
                    .ok_or_else(|| value_error("request total exceeds the JSON integer range"))
            })?;
        let total = u64::try_from(total)
            .map_err(|_| value_error("request total exceeds the JSON integer range"))?;
        if let Some(entry) = requests.get_mut(arm) {
            *entry = entry
                .checked_add(total)
                .ok_or_else(|| value_error("request total exceeds the JSON integer range"))?;
        }
    }
    let mut expected: BTreeSet<Cell> = BTreeSet::new();
    for arm in ARMS {
        for (task, variants) in &placebo.tasks {
            for variant in variants {
                for repeat in 0..placebo.repeats {
                    expected.insert((
                        arm.to_owned(),
                        (*task).to_owned(),
                        (*variant).to_owned(),
                        repeat,
                    ));
                }
            }
        }
    }
    if score.len() != expected.len() || !expected.iter().all(|key| score.contains_key(key)) {
        return Err(value_error("every arm must cover exactly the planned runs"));
    }
    Ok(PanelScores {
        score,
        retried,
        requests,
    })
}

/// Check the matched-baselines plan and report this panel follows.
fn check_matched_plan<'a>(
    placebo: &PlaceboPlan<'_>,
    plan: &Value,
    matched_plan: &'a Value,
    matched: &'a Value,
) -> Result<&'a str> {
    check_plan(matched_plan)?;
    let matched_object = matched_plan
        .as_object()
        .ok_or_else(|| value_error("plan has missing or extra fields"))?;
    let matched_scenarios = matched_object
        .get("scenarios")
        .and_then(Value::as_object)
        .ok_or_else(|| value_error("plan needs named tasks"))?;
    if plan.get("tasks_sha256") == matched_object.get("tasks_sha256")
        || placebo
            .tasks
            .keys()
            .any(|task| matched_scenarios.contains_key(*task))
    {
        return Err(value_error(
            "use fresh tasks: matched panel digest or task name reused",
        ));
    }
    let matched_arms = matched_object
        .get("arms")
        .and_then(Value::as_object)
        .ok_or_else(|| value_error("plan must name exactly the four arms"))?;
    if matched_arms.get("candidate") != placebo.arm_digest("learned") {
        return Err(value_error("matched report is about another skill"));
    }
    for field in ["grader_sha256", "settings_sha256"] {
        if matched_object.get(field) != placebo.object.get(field) {
            return Err(value_error(
                "matched report used another grader or settings",
            ));
        }
    }
    let decision = matched
        .as_object()
        .and_then(|object| object.get("decision"))
        .and_then(Value::as_str);
    if !matches!(decision, Some("clears" | "hold" | "unknown")) {
        return Err(value_error("matched report has no decision"));
    }
    decision.ok_or_else(|| value_error("matched report has no decision"))
}

/// Check the results document and return its rows.
fn check_results<'a>(placebo: &PlaceboPlan<'_>, results: &'a Value) -> Result<&'a [Value]> {
    let results_object = results
        .as_object()
        .ok_or_else(|| value_error("results have missing or extra fields"))?;
    exact_fields(
        results_object,
        &RESULTS,
        "results have missing or extra fields",
    )?;
    if results_object.get("tasks_sha256") != placebo.object.get("tasks_sha256")
        || results_object.get("grader_sha256") != placebo.object.get("grader_sha256")
    {
        return Err(value_error("results use another task set or grader"));
    }
    results_object
        .get("rows")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .ok_or_else(|| value_error("results have missing or extra fields"))
}

/// Count one value per arm, in report order.
fn per_arm_counts(count: impl Fn(&str) -> Result<u64>) -> Result<Value> {
    let mut map = Map::new();
    for arm in ARMS {
        map.insert((*arm).to_owned(), Value::from(count(arm)?));
    }
    Ok(Value::Object(map))
}

/// A placebo comparison report plus the exact gains behind its display
/// values.
pub struct Comparison {
    /// The JSON report; every `gain_points` is rounded for display.
    pub report: Value,
    /// The exact unrounded gain over each control, in points, filled only
    /// when exact gains were requested and every row has a score. Exact
    /// rationals compare without float precision loss, so two gains that
    /// display alike still rank correctly.
    pub gains: BTreeMap<String, BigRational>,
}

/// Compare a recorded placebo panel against its plan, texts, and the matched
/// report that cleared the learned skill.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for malformed, extra, missing,
/// repeated or contradictory evidence.
pub fn compare(
    plan: &Value,
    texts: &Value,
    results: &Value,
    matched_plan: &Value,
    matched: &Value,
    recorded: Option<&Recorded>,
) -> Result<Value> {
    compare_gains(
        plan,
        texts,
        results,
        matched_plan,
        matched,
        recorded,
        false,
        None,
    )
    .map(|got| got.report)
}

/// Compare a recorded placebo panel, optionally carrying the exact unrounded
/// gain over each control out of the report.
///
/// The report always displays rounded gains. When `exact_gains` is set and no
/// row is unscored, `gains` holds the exact rational gain in points for every
/// control, so a caller can rank rivals before rounding. When `units` is
/// given, families that share a declared origin count as one equally weighted
/// unit, flipped as a whole in the test, and the report counts the units;
/// without it every family is one unit.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for malformed, extra, missing,
/// repeated or contradictory evidence.
#[allow(clippy::too_many_lines)]
pub fn compare_gains(
    plan: &Value,
    texts: &Value,
    results: &Value,
    matched_plan: &Value,
    matched: &Value,
    recorded: Option<&Recorded>,
    exact_gains: bool,
    units: Option<&[Vec<String>]>,
) -> Result<Comparison> {
    let placebo = check_placebo_plan(plan)?;
    if placebo.object.contains_key("attempt_ledger") != recorded.is_some() {
        return Err(value_error(
            "plan and command disagree about an attempt ledger",
        ));
    }
    let size = check_texts(&placebo, texts)?;
    let matched_decision = check_matched_plan(&placebo, plan, matched_plan, matched)?;
    let rows = check_results(&placebo, results)?;
    let panel = collect_rows(&placebo, rows)?;
    if let Some(recorded) = recorded {
        crate::attempt_ledger::check_complete(recorded, results)?;
    }

    let mut report = Map::new();
    report.insert("scope".to_owned(), Value::from(SCOPE));
    let family_count = u64::try_from(placebo.families.len())
        .map_err(|_| value_error("family count exceeds the JSON integer range"))?;
    report.insert("families".to_owned(), Value::from(family_count));
    report.insert("size".to_owned(), size);
    report.insert(
        "requests".to_owned(),
        per_arm_counts(|arm| {
            panel
                .requests
                .get(arm)
                .copied()
                .ok_or_else(|| value_error("request total exceeds the JSON integer range"))
        })?,
    );
    report.insert(
        "retried_rows".to_owned(),
        per_arm_counts(|arm| {
            let count = panel
                .retried
                .iter()
                .filter(|(retried_arm, ..)| retried_arm.as_str() == arm)
                .count();
            u64::try_from(count)
                .map_err(|_| value_error("row count exceeds the JSON integer range"))
        })?,
    );
    report.insert(
        "unscored_rows".to_owned(),
        per_arm_counts(|arm| {
            let count = panel
                .score
                .iter()
                .filter(|((scored_arm, ..), passed)| scored_arm.as_str() == arm && passed.is_none())
                .count();
            u64::try_from(count)
                .map_err(|_| value_error("row count exceeds the JSON integer range"))
        })?,
    );
    if let Some(groups) = units {
        let count = u64::try_from(groups.len())
            .map_err(|_| value_error("unit count exceeds the JSON integer range"))?;
        report.insert("independent_units".to_owned(), Value::from(count));
    }
    if let Some(recorded) = recorded {
        report.insert(
            "unfinished_attempts".to_owned(),
            per_arm_counts(|arm| {
                let count = recorded
                    .cells()
                    .iter()
                    .filter(|((recorded_arm, ..), _)| recorded_arm.as_str() == arm)
                    .flat_map(|(_, group)| group)
                    .filter(|one| one.get("requests").is_none())
                    .count();
                u64::try_from(count)
                    .map_err(|_| value_error("row count exceeds the JSON integer range"))
            })?,
        );
    }

    let mut reasons = match matched_decision {
        "clears" => Vec::new(),
        decision => vec![format!("matched baselines: {decision}")],
    };
    if panel.score.values().any(Option::is_none) {
        let decision = if reasons.is_empty() {
            "unknown"
        } else {
            "hold"
        };
        report.insert("decision".to_owned(), Value::from(decision));
        reasons.push("unscored rows".to_owned());
        report.insert("reasons".to_owned(), string_values(&reasons));
        report.insert("against".to_owned(), Value::Null);
        return Ok(Comparison {
            report: Value::Object(report),
            gains: BTreeMap::new(),
        });
    }
    let mut against = Map::new();
    let mut gains = BTreeMap::new();
    for control in ARMS.iter().copied().skip(1) {
        let (entry, exact) = contrast(&placebo, &panel.score, control, units)?;
        if exact_gains {
            gains.insert(control.to_owned(), exact);
        }
        against.insert(control.to_owned(), entry);
    }
    for control in ARMS.iter().copied().skip(1) {
        let missing = against
            .get(control)
            .and_then(|entry| entry.get("shown"))
            .and_then(Value::as_bool)
            != Some(true);
        if missing {
            reasons.push(format!("gain over {control} not shown"));
        }
    }
    let mut decision = if reasons.is_empty() {
        "content_supported"
    } else {
        "hold"
    };
    if !panel.retried.is_empty() && reasons.is_empty() {
        // Which runs lost their score may depend on the arm. Count every
        // retry against the learned text.
        let mut worst = panel.score.clone();
        for key in &panel.retried {
            worst.insert(key.clone(), Some(key.0 != "learned"));
        }
        for control in ARMS.iter().copied().skip(1) {
            if !contrast(&placebo, &worst, control, units)?
                .0
                .get("shown")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                reasons.push(format!("gain over {control} depends on retried rows"));
            }
        }
        if !reasons.is_empty() {
            decision = "unknown";
        }
    }
    report.insert("decision".to_owned(), Value::from(decision));
    report.insert("reasons".to_owned(), string_values(&reasons));
    report.insert("against".to_owned(), Value::Object(against));
    Ok(Comparison {
        report: Value::Object(report),
        gains,
    })
}

fn string_values(values: &[String]) -> Value {
    Value::Array(values.iter().cloned().map(Value::String).collect())
}
