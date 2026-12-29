//! Compare complete skill outcomes against three matched alternatives.
//!
//! A gain over a weak starting skill can still finish below doing nothing.
//! This reads scores already collected for four matched arms and counts whole
//! scenarios: every variant passed. It can only refuse an edit the skill
//! command already called improved. It makes no external calls.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use serde_json::{Map, Value};

use crate::decimal::value_to_rational;
use crate::economics::summarize;
use crate::error::{Result, VerificationError};
use crate::harness::sha256;
use crate::json::{is_sha256, strict_u64, truthy};
use crate::skill_gate_report::{ALPHA, vetoes};
use crate::util::{finite_f64_value, rational_to_f64, u64_value};

/// Limit of the claim supported by this report.
pub const SCOPE: &str =
    "recorded matched panel only; not a significance test or permission to apply";
/// The four matched arms in report order.
pub const ARMS: [&str; 4] = ["candidate", "current", "absent", "handwritten"];
/// Digest-keyed fields shared by every plan that pins a task set.
pub(crate) const SHARED: [&str; 3] = ["tasks_sha256", "grader_sha256", "settings_sha256"];
const PLAN: [&str; 6] = [
    "tasks_sha256",
    "grader_sha256",
    "settings_sha256",
    "gate_sha256",
    "arms",
    "scenarios",
];
const RESULTS: [&str; 3] = ["tasks_sha256", "grader_sha256", "rows"];
const RESULTS_WITH_TEACHING: [&str; 4] = ["tasks_sha256", "grader_sha256", "rows", "teaching"];
const ROW: [&str; 6] = [
    "task",
    "variant",
    "arm",
    "artifact_sha256",
    "settings_sha256",
    "passed",
];
const ROW_WITH_RECEIPTS: [&str; 7] = [
    "task",
    "variant",
    "arm",
    "artifact_sha256",
    "settings_sha256",
    "passed",
    "receipts",
];
const COSTS: [&str; 4] = ["model", "provider", "uses", "unsolved_cost"];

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

/// Optional frozen cost contract for a matched panel.
#[derive(Clone, Debug)]
struct CostConfig {
    model: String,
    provider: String,
    uses: u64,
    unsolved_cost: Option<BigRational>,
}

/// Validate and read the optional `costs` block.
fn plan_costs(plan: &Map<String, Value>) -> Result<Option<CostConfig>> {
    let Some(value) = plan.get("costs") else {
        return Ok(None);
    };
    let costs = value
        .as_object()
        .ok_or_else(|| value_error("costs has missing or extra fields"))?;
    exact_fields(costs, &COSTS, "costs has missing or extra fields")?;
    let model = costs
        .get("model")
        .and_then(Value::as_str)
        .filter(|text| named(text))
        .ok_or_else(|| value_error("costs needs one model and provider"))?;
    let provider = costs
        .get("provider")
        .and_then(Value::as_str)
        .filter(|text| named(text))
        .ok_or_else(|| value_error("costs needs one model and provider"))?;
    let uses = costs
        .get("uses")
        .and_then(strict_u64)
        .filter(|count| *count > 0)
        .ok_or_else(|| value_error("uses must be a positive count"))?;
    let price = costs
        .get("unsolved_cost")
        .ok_or_else(|| value_error("unsolved_cost must be a price or null"))?;
    let unsolved_cost = fixed_price(price)?;
    Ok(Some(CostConfig {
        model: model.to_owned(),
        provider: provider.to_owned(),
        uses,
        unsolved_cost,
    }))
}

/// Read a frozen unsolved-scenario price, or `None` for the per-solved rule.
fn fixed_price(value: &Value) -> Result<Option<BigRational>> {
    if value.is_null() {
        return Ok(None);
    }
    if !value.is_number() {
        return Err(value_error("unsolved_cost must be a price or null"));
    }
    let Some(price) = value_to_rational(value) else {
        return Err(value_error("unsolved_cost must be a price or null"));
    };
    if price < BigRational::zero() {
        return Err(value_error("unsolved_cost must be a price or null"));
    }
    Ok(Some(price))
}

/// Validate a matched-baselines plan: digests, costs, arms, and scenario rosters.
pub(crate) fn check_plan(plan: &Value) -> Result<()> {
    let plan = plan
        .as_object()
        .ok_or_else(|| value_error("plan has missing or extra fields"))?;
    let fields_ok = PLAN.iter().all(|field| plan.contains_key(*field))
        && plan
            .keys()
            .all(|field| PLAN.contains(&field.as_str()) || field == "costs" || field == "groups");
    if !fields_ok {
        return Err(value_error("plan has missing or extra fields"));
    }
    let digests_ok = SHARED
        .iter()
        .all(|field| plan.get(*field).is_some_and(is_sha256))
        && plan.get("gate_sha256").is_some_and(is_sha256);
    if !digests_ok {
        return Err(value_error(
            "plan needs task, grader, settings and gate digests",
        ));
    }
    plan_costs(plan)?;
    let arms = plan
        .get("arms")
        .and_then(Value::as_object)
        .filter(|arms| arms.len() == ARMS.len() && ARMS.iter().all(|arm| arms.contains_key(*arm)))
        .ok_or_else(|| value_error("plan must name exactly the four arms"))?;
    if arms.get("absent") != Some(&Value::Null) {
        return Err(value_error("the absent arm must have no artifact"));
    }
    let empty = sha256(b"");
    let mut digests = BTreeSet::new();
    for arm in ["candidate", "current", "handwritten"] {
        let value = arms.get(arm).ok_or_else(|| {
            value_error(
                "candidate, current and handwritten must be three different nonempty skills",
            )
        })?;
        let Some(digest) = value.as_str().filter(|digest| *digest != empty.as_str()) else {
            return Err(value_error(
                "candidate, current and handwritten must be three different nonempty skills",
            ));
        };
        if !is_sha256(value) {
            return Err(value_error(
                "candidate, current and handwritten must be three different nonempty skills",
            ));
        }
        digests.insert(digest);
    }
    if digests.len() != 3 {
        return Err(value_error(
            "candidate, current and handwritten must be three different nonempty skills",
        ));
    }
    let scenarios = plan
        .get("scenarios")
        .and_then(Value::as_object)
        .filter(|scenarios| !scenarios.is_empty() && scenarios.keys().all(|task| named(task)))
        .ok_or_else(|| value_error("plan needs named tasks"))?;
    for variants in scenarios.values() {
        let variants = variants
            .as_array()
            .filter(|variants| !variants.is_empty())
            .ok_or_else(|| value_error("each task needs distinct named variants"))?;
        let mut unique = BTreeSet::new();
        for variant in variants {
            let Some(variant) = variant.as_str().filter(|variant| named(variant)) else {
                return Err(value_error("each task needs distinct named variants"));
            };
            if !unique.insert(variant) {
                return Err(value_error("each task needs distinct named variants"));
            }
        }
    }
    if let Some(value) = plan.get("groups") {
        let groups = value
            .as_object()
            .ok_or_else(|| value_error("groups must give every planned task one named group"))?;
        let covers = groups.len() == scenarios.len()
            && scenarios.keys().all(|task| groups.contains_key(task));
        let named_groups = groups
            .values()
            .all(|group| group.as_str().is_some_and(named));
        if !covers || !named_groups {
            return Err(value_error(
                "groups must give every planned task one named group",
            ));
        }
    }
    Ok(())
}

fn scenarios(plan: &Map<String, Value>) -> Result<Vec<(String, Vec<String>)>> {
    let scenarios = plan
        .get("scenarios")
        .and_then(Value::as_object)
        .ok_or_else(|| value_error("plan needs named tasks"))?;
    let mut planned = Vec::with_capacity(scenarios.len());
    for (task, variants) in scenarios {
        let variants = variants
            .as_array()
            .ok_or_else(|| value_error("each task needs distinct named variants"))?;
        let mut names = Vec::with_capacity(variants.len());
        for variant in variants {
            names.push(
                variant
                    .as_str()
                    .ok_or_else(|| value_error("each task needs distinct named variants"))?
                    .to_owned(),
            );
        }
        planned.push((task.clone(), names));
    }
    Ok(planned)
}

fn string_values(values: &[String]) -> Value {
    Value::Array(values.iter().cloned().map(Value::String).collect())
}

/// One validated scored row with the receipts later charged against its arm.
struct RowEvidence<'a> {
    arm: &'a str,
    passed: Option<bool>,
    receipts: Option<&'a Value>,
}

/// Scores by arm, task and variant, covering exactly the planned roster for these arms.
#[allow(clippy::type_complexity)]
fn collect_cells<'a>(
    plan_object: &Map<String, Value>,
    arms: &Map<String, Value>,
    rows: &'a Value,
    allowed: &[&str],
    costs: bool,
    planned: &[(String, Vec<String>)],
) -> Result<(
    BTreeMap<(String, String, String), Option<bool>>,
    Vec<RowEvidence<'a>>,
)> {
    let rows = rows
        .as_array()
        .ok_or_else(|| value_error("results need a list of rows"))?;
    let row_fields: &[&str] = if costs { &ROW_WITH_RECEIPTS } else { &ROW };
    let mut cells: BTreeMap<(String, String, String), Option<bool>> = BTreeMap::new();
    let mut evidence = Vec::with_capacity(rows.len());
    for row in rows {
        let row = row
            .as_object()
            .ok_or_else(|| value_error("row has missing or extra fields"))?;
        exact_fields(row, row_fields, "row has missing or extra fields")?;
        let arm = row
            .get("arm")
            .and_then(Value::as_str)
            .filter(|arm| named(arm))
            .ok_or_else(|| value_error("row is unnamed or repeated"))?;
        let task = row
            .get("task")
            .and_then(Value::as_str)
            .filter(|task| named(task))
            .ok_or_else(|| value_error("row is unnamed or repeated"))?;
        let variant = row
            .get("variant")
            .and_then(Value::as_str)
            .filter(|variant| named(variant))
            .ok_or_else(|| value_error("row is unnamed or repeated"))?;
        let key = (arm.to_owned(), task.to_owned(), variant.to_owned());
        if cells.contains_key(&key) {
            return Err(value_error("row is unnamed or repeated"));
        }
        let passed = match row.get("passed") {
            Some(Value::Null) => None,
            Some(Value::Bool(flag)) => Some(*flag),
            _ => return Err(value_error("passed must be true, false or null")),
        };
        if !allowed.contains(&arm) || row.get("artifact_sha256") != arms.get(arm) {
            return Err(value_error("row used another skill"));
        }
        if row.get("settings_sha256") != plan_object.get("settings_sha256") {
            return Err(value_error("row used other execution settings"));
        }
        evidence.push(RowEvidence {
            arm,
            passed,
            receipts: if costs { row.get("receipts") } else { None },
        });
        cells.insert(key, passed);
    }
    let mut expected = BTreeSet::new();
    for arm in allowed {
        for (task, variants) in planned {
            for variant in variants {
                expected.insert(((*arm).to_owned(), task.clone(), variant.clone()));
            }
        }
    }
    let actual: BTreeSet<_> = cells.keys().cloned().collect();
    if actual != expected {
        return Err(value_error(
            "every arm must cover exactly the planned tasks and variants",
        ));
    }
    Ok((cells, evidence))
}

/// Whole scenarios an arm completed: every planned variant passed.
fn done_for_arm(
    planned: &[(String, Vec<String>)],
    cells: &BTreeMap<(String, String, String), Option<bool>>,
    arm: &str,
) -> BTreeSet<String> {
    let mut tasks = BTreeSet::new();
    for (task, variants) in planned {
        let complete = variants.iter().all(|variant| {
            cells.get(&(arm.to_owned(), task.clone(), variant.clone())) == Some(&Some(true))
        });
        if complete {
            tasks.insert(task.clone());
        }
    }
    tasks
}

/// Exact reported cost of one receipt row.
fn receipt_cost(row: &Value) -> Result<BigRational> {
    row.get("cost")
        .and_then(value_to_rational)
        .ok_or_else(|| value_error("invalid reported cost"))
}

/// Validate and total a list of receipt rows.
///
/// Teaching may use another route, so only panel receipts are pinned to the
/// frozen model and provider. Every receipt ID must be unique across the panel.
fn spend(
    rows: &Value,
    seen: &mut BTreeSet<String>,
    costs: Option<&CostConfig>,
) -> Result<BigRational> {
    let Some(rows) = rows.as_array() else {
        return Err(value_error("receipts must be a list of requests"));
    };
    if !rows.iter().all(Value::is_object) {
        return Err(value_error("receipts must be a list of requests"));
    }
    let mut total = BigRational::zero();
    for row in rows {
        let id = row
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| named(id))
            .ok_or_else(|| value_error("receipt is unnamed or charged twice"))?;
        if !seen.insert(id.to_owned()) {
            return Err(value_error("receipt is unnamed or charged twice"));
        }
        let provider = row
            .get("provider")
            .and_then(Value::as_str)
            .filter(|provider| named(provider))
            .ok_or_else(|| value_error("receipt used another provider"))?;
        if costs.is_some_and(|config| provider != config.provider.as_str()) {
            return Err(value_error("receipt used another provider"));
        }
        let models = row
            .get("models")
            .and_then(Value::as_array)
            .filter(|models| models.len() == 1)
            .ok_or_else(|| value_error("receipt needs one model"))?;
        let model = match costs {
            Some(config) => config.model.clone(),
            None => models
                .first()
                .and_then(Value::as_str)
                .ok_or_else(|| value_error("receipt needs one model"))?
                .to_owned(),
        };
        let mut attempts = Map::new();
        attempts.insert("request".to_owned(), Value::Array(vec![row.clone()]));
        summarize(&model, &Value::Object(attempts), &[])?;
        total += receipt_cost(row)?;
    }
    Ok(total)
}

/// Costs charged to one arm: teaching once plus every planned panel use.
struct ArmCharge {
    teaching: BigRational,
    panel: BigRational,
    total: BigRational,
    prompt: u128,
    cached: Option<u128>,
}

/// Charge teaching once and every panel request, failed or not, for each planned use.
#[allow(clippy::cognitive_complexity, clippy::similar_names)]
fn charge(
    config: &CostConfig,
    results: &Value,
    evidence: &[RowEvidence<'_>],
) -> Result<BTreeMap<&'static str, ArmCharge>> {
    let invalid_teaching =
        "teaching must list the requests that made each skill, and the candidate needs some";
    let teaching = results
        .get("teaching")
        .and_then(Value::as_object)
        .filter(|teaching| {
            teaching.len() == ARMS.len() - 1
                && ARMS
                    .iter()
                    .copied()
                    .filter(|arm| *arm != "absent")
                    .all(|arm| teaching.contains_key(arm))
        })
        .ok_or_else(|| value_error(invalid_teaching))?;
    if !teaching.get("candidate").is_some_and(truthy) {
        return Err(value_error(invalid_teaching));
    }
    let empty = Value::Array(Vec::new());
    let mut seen = BTreeSet::new();
    let mut taught = BTreeMap::new();
    for arm in ARMS {
        let rows = teaching.get(arm).unwrap_or(&empty);
        taught.insert(arm, spend(rows, &mut seen, None)?);
    }
    let mut panel_spend: BTreeMap<&str, BigRational> =
        ARMS.iter().map(|arm| (*arm, BigRational::zero())).collect();
    let mut prompt_tokens: BTreeMap<&str, u128> = ARMS.iter().map(|arm| (*arm, 0)).collect();
    let mut cache_reads: BTreeMap<&str, Option<u128>> =
        ARMS.iter().map(|arm| (*arm, Some(0))).collect();
    for row in evidence {
        let receipts = row
            .receipts
            .ok_or_else(|| value_error("a scored row needs its receipts"))?;
        if !truthy(receipts) && row.passed.is_some() {
            return Err(value_error("a scored row needs its receipts"));
        }
        let row_spend = spend(receipts, &mut seen, Some(config))?;
        if let Some(total) = panel_spend.get_mut(row.arm) {
            *total += row_spend;
        }
        let Some(request_rows) = receipts.as_array() else {
            return Err(value_error("receipts must be a list of requests"));
        };
        for one in request_rows {
            let count = one
                .get("prompt")
                .and_then(Value::as_u64)
                .ok_or_else(|| value_error("invalid token count"))?;
            if let Some(total) = prompt_tokens.get_mut(row.arm) {
                *total = total.saturating_add(u128::from(count));
            }
            let reads = one
                .get("cache")
                .and_then(Value::as_object)
                .and_then(|cache| cache.get("cached_tokens"))
                .and_then(Value::as_u64);
            if let Some(total) = cache_reads.get_mut(row.arm) {
                *total = match (*total, reads) {
                    (Some(sum), Some(count)) => Some(sum.saturating_add(u128::from(count))),
                    _ => None,
                };
            }
        }
    }
    if panel_spend.values().any(Zero::is_zero) {
        return Err(value_error(
            "an arm reports no cost: a subscription meter cannot be compared",
        ));
    }
    let uses = BigRational::from_integer(BigInt::from(config.uses));
    let mut charged = BTreeMap::new();
    for arm in ARMS {
        let teaching = taught
            .get(arm)
            .cloned()
            .ok_or_else(|| value_error(invalid_teaching))?;
        let per_panel_spend = panel_spend.get(arm).cloned().ok_or_else(|| {
            value_error("an arm reports no cost: a subscription meter cannot be compared")
        })?;
        let total = teaching.clone() + uses.clone() * per_panel_spend.clone();
        charged.insert(
            arm,
            ArmCharge {
                teaching,
                panel: per_panel_spend,
                total,
                prompt: prompt_tokens.get(arm).copied().unwrap_or(0),
                cached: cache_reads.get(arm).copied().flatten(),
            },
        );
    }
    Ok(charged)
}

/// Encode exact charges with the same float fields the reference report uses.
#[allow(clippy::similar_names)]
fn charged_value(charged: &BTreeMap<&str, ArmCharge>) -> Result<Value> {
    let mut costs = Map::new();
    for arm in ARMS {
        let arm_charge = charged.get(arm).ok_or_else(|| {
            value_error("an arm reports no cost: a subscription meter cannot be compared")
        })?;
        let mut entry = Map::new();
        entry.insert(
            "teaching".to_owned(),
            finite_f64_value(rational_to_f64(&arm_charge.teaching)?)?,
        );
        entry.insert(
            "panel".to_owned(),
            finite_f64_value(rational_to_f64(&arm_charge.panel)?)?,
        );
        entry.insert(
            "total".to_owned(),
            finite_f64_value(rational_to_f64(&arm_charge.total)?)?,
        );
        let prompt = u64::try_from(arm_charge.prompt)
            .map_err(|_| value_error("totals exceed the supported range"))?;
        entry.insert("prompt".to_owned(), u64_value(prompt));
        entry.insert(
            "cached".to_owned(),
            match arm_charge.cached {
                Some(cached) => u64_value(
                    u64::try_from(cached)
                        .map_err(|_| value_error("totals exceed the supported range"))?,
                ),
                None => Value::Null,
            },
        );
        costs.insert(arm.to_owned(), Value::Object(entry));
    }
    Ok(Value::Object(costs))
}

/// Compare spend per solved scenario without dividing, or with a frozen price for unsolved work.
#[allow(clippy::cognitive_complexity, clippy::similar_names)]
fn cost_verdict(
    config: &CostConfig,
    charged: &BTreeMap<&str, ArmCharge>,
    done: &BTreeMap<&str, BTreeSet<String>>,
) -> Result<(Vec<String>, Map<String, Value>)> {
    let uses = BigInt::from(config.uses);
    let mut totals = BTreeMap::new();
    let mut solved = BTreeMap::new();
    for arm in ARMS {
        let arm_charge = charged.get(arm).ok_or_else(|| {
            value_error("an arm reports no cost: a subscription meter cannot be compared")
        })?;
        let tasks = done.get(arm).map_or(0, BTreeSet::len);
        totals.insert(arm, arm_charge.total.clone());
        solved.insert(arm, uses.clone() * BigInt::from(tasks));
    }
    let candidate_solved = solved
        .get("candidate")
        .cloned()
        .ok_or_else(|| value_error("candidate results are missing"))?;
    let candidate_total = totals
        .get("candidate")
        .cloned()
        .ok_or_else(|| value_error("candidate results are missing"))?;
    let mut reasons = Vec::new();
    let mut break_even = Map::new();
    for arm in ARMS.iter().copied().skip(1) {
        let extra = candidate_total.clone() - totals[arm].clone();
        let gained = candidate_solved.clone() - solved[arm].clone();
        let payback = if gained > BigInt::zero() {
            let ratio = extra.clone() / BigRational::from_integer(gained.clone());
            let ratio = if ratio < BigRational::zero() {
                BigRational::zero()
            } else {
                ratio
            };
            finite_f64_value(rational_to_f64(&ratio)?)?
        } else {
            Value::Null
        };
        break_even.insert(arm.to_owned(), payback);
        if let Some(price) = &config.unsolved_cost {
            if extra > price.clone() * BigRational::from_integer(gained.clone()) {
                reasons.push(format!(
                    "costs more than {arm} once unsolved scenarios are finished"
                ));
            }
        } else if candidate_total.clone() * BigRational::from_integer(solved[arm].clone())
            > totals[arm].clone() * BigRational::from_integer(candidate_solved.clone())
        {
            reasons.push(format!("costs more per solved scenario than {arm}"));
        }
    }
    let mut per = Map::new();
    for arm in ARMS {
        let denominator = BigRational::from_integer(solved[arm].clone());
        let value = if solved[arm].is_zero() {
            Value::Null
        } else {
            finite_f64_value(rational_to_f64(&(totals[arm].clone() / denominator))?)?
        };
        per.insert(arm.to_owned(), value);
    }
    let mut verdict = Map::new();
    verdict.insert("cost_per_solved".to_owned(), Value::Object(per));
    verdict.insert(
        "pays_from_unsolved_cost".to_owned(),
        Value::Object(break_even),
    );
    Ok((reasons, verdict))
}

/// Binomial coefficient `n` choose `k`, exact in big integers.
fn combinations(n: u64, k: u64) -> BigInt {
    let mut result = BigInt::from(1);
    for i in 1..=k {
        result = result * BigInt::from(n - k + i) / BigInt::from(i);
    }
    result
}

/// Count scenarios of a set as a reportable integer.
fn set_count(set: &BTreeSet<String>) -> Result<u64> {
    u64::try_from(set.len())
        .map_err(|_| value_error("scenario count exceeds the JSON integer range"))
}

/// One side of the split: signal scenarios against the noise the old skill makes by itself.
fn noise_side(signal: &BTreeSet<String>, noise: &BTreeSet<String>) -> Result<Map<String, Value>> {
    let signal_count = set_count(signal)?;
    let noise_count = set_count(noise)?;
    let total = signal_count + noise_count;
    let exponent = u32::try_from(total)
        .map_err(|_| value_error("scenario count exceeds the supported range"))?;
    let mut tail = BigInt::from(0);
    for i in signal_count..=total {
        let missing = u32::try_from(total - i)
            .map_err(|_| value_error("scenario count exceeds the supported range"))?;
        tail += combinations(total, i) * BigInt::from(2).pow(missing);
    }
    let p_value = rational_to_f64(&BigRational::new(tail, BigInt::from(3).pow(exponent)))?;
    let excess = BigRational::new(
        BigInt::from(2) * BigInt::from(signal_count) - BigInt::from(noise_count),
        BigInt::from(2),
    );
    let mut entry = Map::new();
    let names: Vec<String> = signal.iter().cloned().collect();
    entry.insert("scenarios".to_owned(), string_values(&names));
    entry.insert("noise".to_owned(), u64_value(noise_count));
    entry.insert(
        "excess".to_owned(),
        finite_f64_value(rational_to_f64(&excess)?)?,
    );
    entry.insert("p_value".to_owned(), finite_f64_value(p_value)?);
    entry.insert("beyond_noise".to_owned(), Value::from(p_value < ALPHA));
    Ok(entry)
}

/// Split old-to-new changes into recoveries and regressions, each against how often the old skill differs from itself.
///
/// If the edit changes nothing, the three runs are interchangeable: the odd one out is the new run one time in three.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when a resulting float is not finite.
pub fn beyond_noise(
    old: &BTreeSet<String>,
    again: &BTreeSet<String>,
    new: &BTreeSet<String>,
) -> Result<Value> {
    let differ: BTreeSet<String> = old.symmetric_difference(again).cloned().collect();
    let both = old.intersection(again).cloned().collect::<BTreeSet<_>>();
    let mut report = Map::new();
    let recovered_signal = new
        .difference(old)
        .filter(|task| !again.contains(*task))
        .cloned()
        .collect::<BTreeSet<_>>();
    let recovered_noise = differ.difference(new).cloned().collect::<BTreeSet<_>>();
    let regressed_signal = both.difference(new).cloned().collect::<BTreeSet<_>>();
    let regressed_noise = differ.intersection(new).cloned().collect::<BTreeSet<_>>();
    report.insert(
        "recovered".to_owned(),
        Value::Object(noise_side(&recovered_signal, &recovered_noise)?),
    );
    report.insert(
        "regressed".to_owned(),
        Value::Object(noise_side(&regressed_signal, &regressed_noise)?),
    );
    let names: Vec<String> = differ.iter().cloned().collect();
    report.insert("old_runs_differ".to_owned(), string_values(&names));
    Ok(Value::Object(report))
}

/// Read the optional named task groups after a plan has been validated.
fn plan_groups(plan: &Map<String, Value>) -> Result<Option<BTreeMap<String, String>>> {
    let Some(value) = plan.get("groups") else {
        return Ok(None);
    };
    let groups = value
        .as_object()
        .ok_or_else(|| value_error("groups must give every planned task one named group"))?;
    let mut named_groups = BTreeMap::new();
    for (task, group) in groups {
        let group = group
            .as_str()
            .filter(|group| named(group))
            .ok_or_else(|| value_error("groups must give every planned task one named group"))?;
        named_groups.insert(task.clone(), group.to_owned());
    }
    Ok(Some(named_groups))
}

/// Swap the three runs of a whole group at once, so tasks that share luck within a run count as one draw.
///
/// If the edit changes nothing, each run of a group is the new one a time in three. Its lone passes (or lone failures)
/// are then one of three observed counts, equally likely; the sum over independent groups is enumerated exactly.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when a count exceeds the supported range, a
/// result is not finite, or the report has no object for either side.
pub fn grouped(
    old: &BTreeSet<String>,
    again: &BTreeSet<String>,
    new: &BTreeSet<String>,
    groups: &BTreeMap<String, String>,
    report: &mut Value,
) -> Result<()> {
    let everything: BTreeSet<String> = groups.keys().cloned().collect();
    let recovered = [old.clone(), again.clone(), new.clone()];
    let failed: [BTreeSet<String>; 3] = [
        everything.difference(old).cloned().collect(),
        everything.difference(again).cloned().collect(),
        everything.difference(new).cloned().collect(),
    ];
    let group_names: BTreeSet<String> = groups.values().cloned().collect();
    for (side, runs) in [("recovered", &recovered), ("regressed", &failed)] {
        let mut ways: BTreeMap<usize, BigInt> = BTreeMap::from([(0, BigInt::from(1))]);
        let mut observed = 0;
        let mut best = BigInt::from(1);
        let mut informative: usize = 0;
        for name in &group_names {
            let lone: [usize; 3] = std::array::from_fn(|index| {
                everything
                    .iter()
                    .filter(|task| {
                        groups.get(task.as_str()) == Some(name)
                            && runs[index].contains(task.as_str())
                            && !runs[(index + 1) % 3].contains(task.as_str())
                            && !runs[(index + 2) % 3].contains(task.as_str())
                    })
                    .count()
            });
            if lone[0] == lone[1] && lone[1] == lone[2] {
                continue;
            }
            informative += 1;
            observed += lone[2];
            let high = lone.iter().copied().max().unwrap_or_default();
            best *= BigInt::from(lone.iter().filter(|count| **count == high).count());
            let mut step: BTreeMap<usize, BigInt> = BTreeMap::new();
            for (total, count) in &ways {
                for increment in lone {
                    *step.entry(*total + increment).or_insert_with(BigInt::zero) += count;
                }
            }
            ways = step;
        }
        let informative = u32::try_from(informative)
            .map_err(|_| value_error("group count exceeds the supported range"))?;
        let denominator = BigInt::from(3).pow(informative);
        let mut tail = BigInt::zero();
        for (total, count) in &ways {
            if *total >= observed {
                tail += count;
            }
        }
        let p_value = rational_to_f64(&BigRational::new(tail, denominator.clone()))?;
        let smallest = rational_to_f64(&BigRational::new(best, denominator))?;
        let entry = report
            .as_object_mut()
            .and_then(|object| object.get_mut(side))
            .and_then(Value::as_object_mut)
            .ok_or_else(|| value_error("old repeat report is malformed"))?;
        entry.insert("p_value".to_owned(), finite_f64_value(p_value)?);
        entry.insert("beyond_noise".to_owned(), Value::from(p_value < ALPHA));
        entry.insert(
            "informative_groups".to_owned(),
            u64_value(u64::from(informative)),
        );
        entry.insert("smallest_p_value".to_owned(), finite_f64_value(smallest)?);
    }
    Ok(())
}

/// Collect receipt identifiers from one receipt list.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when the list is missing or malformed,
/// or a receipt has no usable identifier.
fn collect_receipt_ids(receipts: Option<&Value>, seen: &mut BTreeSet<String>) -> Result<()> {
    let rows = receipts
        .and_then(Value::as_array)
        .ok_or_else(|| value_error("receipts must be a list of requests"))?;
    for one in rows {
        let id = one
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| named(id))
            .ok_or_else(|| value_error("receipt is unnamed or charged twice"))?;
        seen.insert(id.to_owned());
    }
    Ok(())
}

/// Report recoveries and regressions of the edit against a repeat of the current skill.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for a repeat from another panel,
/// rows without their own receipts, or reused receipt identifiers.
fn old_repeat(
    plan_object: &Map<String, Value>,
    arms: &Map<String, Value>,
    results: &Value,
    cells: &BTreeMap<(String, String, String), Option<bool>>,
    repeat: &Value,
    costs: Option<&CostConfig>,
    planned: &[(String, Vec<String>)],
) -> Result<Value> {
    let repeat_object = repeat
        .as_object()
        .ok_or_else(|| value_error("old repeat has missing or extra fields"))?;
    exact_fields(
        repeat_object,
        &RESULTS,
        "old repeat has missing or extra fields",
    )?;
    if repeat_object.get("tasks_sha256") != plan_object.get("tasks_sha256")
        || repeat_object.get("grader_sha256") != plan_object.get("grader_sha256")
    {
        return Err(value_error("old repeat used another task set or grader"));
    }
    let rows = repeat_object
        .get("rows")
        .ok_or_else(|| value_error("results need a list of rows"))?;
    let (again, repeat_rows) = collect_cells(
        plan_object,
        arms,
        rows,
        &["current"],
        costs.is_some(),
        planned,
    )?;
    let mut report = Map::new();
    if let Some(config) = costs {
        // A relabelled copy of the old run is refused: it reuses receipts.
        let mut seen = BTreeSet::new();
        let teaching = results
            .get("teaching")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                value_error(
                    "teaching must list the requests that made each skill, and the candidate needs some",
                )
            })?;
        for receipts in teaching.values() {
            collect_receipt_ids(Some(receipts), &mut seen)?;
        }
        let rows = results
            .get("rows")
            .and_then(Value::as_array)
            .ok_or_else(|| value_error("results need a list of rows"))?;
        for row in rows {
            collect_receipt_ids(row.get("receipts"), &mut seen)?;
        }
        for row in &repeat_rows {
            let Some(receipts) = row.receipts else {
                return Err(value_error("a scored row needs its receipts"));
            };
            if !truthy(receipts) && row.passed.is_some() {
                return Err(value_error("a scored row needs its receipts"));
            }
        }
        let mut total = BigRational::zero();
        for row in &repeat_rows {
            let Some(receipts) = row.receipts else {
                return Err(value_error("a scored row needs its receipts"));
            };
            total += spend(receipts, &mut seen, Some(config))?;
        }
        report.insert(
            "cost".to_owned(),
            finite_f64_value(rational_to_f64(&total)?)?,
        );
    }
    let mut used: Vec<Option<bool>> = again.values().copied().collect();
    for (key, passed) in cells {
        if key.0 == "candidate" || key.0 == "current" {
            used.push(*passed);
        }
    }
    if used.iter().any(Option::is_none) {
        let unscored = used.iter().filter(|passed| passed.is_none()).count();
        report.insert(
            "unscored_rows".to_owned(),
            Value::from(
                u64::try_from(unscored)
                    .map_err(|_| value_error("scenario count exceeds the JSON integer range"))?,
            ),
        );
        report.insert("recovered".to_owned(), Value::Null);
        report.insert("regressed".to_owned(), Value::Null);
        report.insert("old_runs_differ".to_owned(), Value::Null);
        return Ok(Value::Object(report));
    }
    let old = done_for_arm(planned, cells, "current");
    let new = done_for_arm(planned, cells, "candidate");
    let repeated = done_for_arm(planned, &again, "current");
    report.insert("unscored_rows".to_owned(), u64_value(0));
    let mut noise = beyond_noise(&old, &repeated, &new)?;
    if let Some(groups) = plan_groups(plan_object)? {
        grouped(&old, &repeated, &new, &groups, &mut noise)?;
    }
    let Some(noise_object) = noise.as_object() else {
        return Err(value_error("old repeat report is malformed"));
    };
    for (key, value) in noise_object {
        report.insert(key.clone(), value.clone());
    }
    Ok(Value::Object(report))
}

/// Compare candidate, current, handwritten and absent arms against a pinned plan and gate report.
///
/// With `repeat`, a second run of the current skill, the report also gains
/// `old_repeat`: recoveries and regressions beyond the noise the old skill
/// makes by itself. It never changes the decision or the exit code.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for malformed, extra, missing,
/// repeated or contradictory evidence, and propagates gate-report refusals.
#[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
pub fn compare(
    plan: &Value,
    results: &Value,
    gate: &Value,
    repeat: Option<&Value>,
) -> Result<Value> {
    check_plan(plan)?;
    let plan_object = plan
        .as_object()
        .ok_or_else(|| value_error("plan has missing or extra fields"))?;
    let arms = plan_object
        .get("arms")
        .and_then(Value::as_object)
        .ok_or_else(|| value_error("plan must name exactly the four arms"))?;
    let candidate = arms
        .get("candidate")
        .and_then(Value::as_str)
        .ok_or_else(|| value_error("plan must name exactly the four arms"))?;
    let current = arms
        .get("current")
        .and_then(Value::as_str)
        .ok_or_else(|| value_error("plan must name exactly the four arms"))?;
    let mut reasons = vetoes(gate, candidate, current)?;
    let costs = plan_costs(plan_object)?;
    let results_object = results
        .as_object()
        .ok_or_else(|| value_error("results have missing or extra fields"))?;
    let result_fields: &[&str] = if costs.is_some() {
        &RESULTS_WITH_TEACHING
    } else {
        &RESULTS
    };
    exact_fields(
        results_object,
        result_fields,
        "results have missing or extra fields",
    )?;
    if results_object.get("tasks_sha256") != plan_object.get("tasks_sha256")
        || results_object.get("grader_sha256") != plan_object.get("grader_sha256")
    {
        return Err(value_error("results use another task set or grader"));
    }
    let planned = scenarios(plan_object)?;
    let rows = results_object
        .get("rows")
        .ok_or_else(|| value_error("results need a list of rows"))?;
    let (cells, evidence) =
        collect_cells(plan_object, arms, rows, &ARMS, costs.is_some(), &planned)?;

    let done: BTreeMap<&str, BTreeSet<String>> = ARMS
        .iter()
        .map(|arm| (*arm, done_for_arm(&planned, &cells, arm)))
        .collect();
    let mut unscored: BTreeMap<&str, u64> = ARMS.iter().map(|arm| (*arm, 0)).collect();
    for ((arm, _, _), passed) in &cells {
        if passed.is_none()
            && let Some(count) = unscored.get_mut(arm.as_str())
        {
            *count = count.saturating_add(1);
        }
    }

    let mut report = Map::new();
    report.insert("scope".to_owned(), Value::from(SCOPE));
    let scenario_count = u64::try_from(planned.len())
        .map_err(|_| value_error("scenario count exceeds the JSON integer range"))?;
    report.insert("scenarios".to_owned(), Value::from(scenario_count));
    let unscored_value = ARMS
        .iter()
        .map(|arm| {
            (
                (*arm).to_owned(),
                Value::from(unscored.get(*arm).copied().unwrap_or(0)),
            )
        })
        .collect::<Map<String, Value>>();
    report.insert("unscored_rows".to_owned(), Value::Object(unscored_value));
    let charged = if let Some(config) = costs.as_ref() {
        let charged = charge(config, results, &evidence)?;
        report.insert("costs".to_owned(), charged_value(&charged)?);
        Some(charged)
    } else {
        None
    };
    if let Some(repeat) = repeat {
        let reported = old_repeat(
            plan_object,
            arms,
            results,
            &cells,
            repeat,
            costs.as_ref(),
            &planned,
        )?;
        report.insert("old_repeat".to_owned(), reported);
    }
    if unscored.values().any(|count| *count > 0) {
        let decision = if reasons.is_empty() {
            "unknown"
        } else {
            "hold"
        };
        reasons.push("unscored rows".to_owned());
        report.insert("decision".to_owned(), Value::from(decision));
        report.insert("reasons".to_owned(), string_values(&reasons));
        report.insert("complete".to_owned(), Value::Null);
        report.insert("against".to_owned(), Value::Null);
        return Ok(Value::Object(report));
    }

    let candidate_done = done
        .get("candidate")
        .ok_or_else(|| value_error("candidate results are missing"))?;
    let mut against = Map::new();
    for arm in ARMS.iter().copied().skip(1) {
        let arm_done = done
            .get(arm)
            .ok_or_else(|| value_error("matched results are missing"))?;
        let gained = candidate_done
            .difference(arm_done)
            .map(|task| Value::String(task.clone()))
            .collect::<Vec<_>>();
        let lost = arm_done
            .difference(candidate_done)
            .map(|task| Value::String(task.clone()))
            .collect::<Vec<_>>();
        let mut entry = Map::new();
        entry.insert("gained".to_owned(), Value::Array(gained));
        entry.insert("lost".to_owned(), Value::Array(lost));
        against.insert(arm.to_owned(), Value::Object(entry));
        if candidate_done.len() <= arm_done.len() {
            reasons.push(format!("does not complete more scenarios than {arm}"));
        }
    }
    if let (Some(config), Some(charged)) = (costs.as_ref(), charged.as_ref()) {
        let (held, verdict) = cost_verdict(config, charged, &done)?;
        reasons.extend(held);
        for (key, value) in verdict {
            report.insert(key, value);
        }
    }
    let mut complete = Map::new();
    for arm in ARMS {
        let count = done.get(arm).map_or(0, BTreeSet::len);
        let count = u64::try_from(count)
            .map_err(|_| value_error("scenario count exceeds the JSON integer range"))?;
        complete.insert((*arm).to_owned(), Value::from(count));
    }
    report.insert(
        "decision".to_owned(),
        Value::from(if reasons.is_empty() { "clears" } else { "hold" }),
    );
    report.insert("reasons".to_owned(), string_values(&reasons));
    report.insert("complete".to_owned(), Value::Object(complete));
    report.insert("against".to_owned(), Value::Object(against));
    Ok(Value::Object(report))
}
