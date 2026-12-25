//! Recorded paired budget and quality gate.
//!
//! `budget-quality RESULTS --plan PLAN --plan-sha256 DIGEST` reads recorded
//! runs of two arms. It runs no model. Exit codes: 0 clears; 1 hold or
//! unknown; 2 refused.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use serde_json::{Map, Number, Value};

use crate::content_placebo::round_two;
use crate::decimal::{Decimal, value_to_rational};
use crate::economics::summarize;
use crate::error::{Result, VerificationError};
use crate::json::{DECIMAL_MARKER, decimal_lexeme, is_sha256_str, strict_i64};
use crate::matched_baselines::SHARED;
use crate::util::{finite_f64_value, rational_to_f64, u64_value};

/// Limit of the claim supported by this report.
pub const SCOPE: &str = "recorded paired panel only; not permission to apply";
/// The two paired arms in report order.
pub const ARMS: [&str; 2] = ["control", "candidate"];
/// Maximum number of task families accepted in a plan.
pub const MAX_FAMILIES: usize = 2_048;
/// Maximum number of models accepted in a plan.
pub const MAX_MODELS: usize = 2_048;
/// Maximum binomial trial count accepted by exact tail and loss bounds.
pub const MAX_BINOMIAL_N: usize = MAX_FAMILIES;

const PLAN: [&str; 12] = [
    "tasks_sha256",
    "grader_sha256",
    "settings_sha256",
    "arms",
    "models",
    "families",
    "learned_from",
    "repeats",
    "uses",
    "min_saving_pct",
    "max_loss_points",
    "comparisons",
];
const RESULTS: [&str; 6] = [
    "tasks_sha256",
    "grader_sha256",
    "settings_sha256",
    "rows",
    "receipts",
    "setup",
];
const ROW: [&str; 7] = [
    "model",
    "arm",
    "task",
    "repeat",
    "artifact_sha256",
    "passed",
    "requests",
];
const BILL: [&str; 7] = [
    "id", "provider", "model", "settled", "prompt", "output", "cost",
];

// Decimal-tagged JSON values are produced only by `json::parse_decimal`, which
// rejects the reserved marker key in untrusted documents. This module never
// builds a marker object by hand: the public `compare` refuses marker objects
// outright, so its costs arrive only as ordinary JSON numbers, while
// `compare_parsed` is reserved for documents that parser produced, whose
// costs may arrive as tagged decimal lexemes.
type Cell = (String, String, String, u64);
type Block = [BigRational; 5];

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

fn names(value: &Value, message: &str) -> Result<Vec<String>> {
    let items = value.as_array().ok_or_else(|| value_error(message))?;
    let mut seen = BTreeSet::new();
    let mut output = Vec::with_capacity(items.len());
    for item in items {
        let text = item
            .as_str()
            .filter(|text| named(text))
            .ok_or_else(|| value_error(message))?;
        if !seen.insert(text.to_owned()) {
            return Err(value_error(message));
        }
        output.push(text.to_owned());
    }
    Ok(output)
}

fn count(value: Option<&Value>, low: i64, high: i64) -> Option<i64> {
    value
        .and_then(strict_i64)
        .filter(|count| (low..=high).contains(count))
}

fn rat_u64(value: u64) -> BigRational {
    BigRational::from_integer(BigInt::from(value))
}

fn rat_i64(value: i64) -> BigRational {
    BigRational::from_integer(BigInt::from(value))
}

fn rational_u64(value: &BigRational) -> Result<u64> {
    value
        .to_integer()
        .to_u64()
        .ok_or_else(|| value_error("run count exceeds the supported range"))
}

fn zero_block() -> Block {
    std::array::from_fn(|_| BigRational::zero())
}

/// Validated plan for one recorded paired panel.
struct Plan {
    control: Option<String>,
    candidate: String,
    models: BTreeMap<String, String>,
    families: BTreeSet<String>,
    owner: BTreeMap<String, String>,
    repeats: u64,
    uses: u64,
    min_saving_pct: i64,
    max_loss_points: i64,
    comparisons: u64,
}

/// Validate a paired budget plan: digests, arms, roster, and frozen limits.
#[allow(
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::too_many_lines
)]
fn check_plan(plan: &Value) -> Result<Plan> {
    let plan = plan
        .as_object()
        .ok_or_else(|| value_error("plan has missing or extra fields"))?;
    exact_fields(plan, &PLAN, "plan has missing or extra fields")?;
    if !SHARED
        .iter()
        .all(|field| plan.get(*field).is_some_and(crate::json::is_sha256))
    {
        return Err(value_error("plan needs task, grader and settings digests"));
    }
    let arms = plan
        .get("arms")
        .and_then(Value::as_object)
        .filter(|arms| arms.len() == ARMS.len() && ARMS.iter().all(|arm| arms.contains_key(*arm)))
        .ok_or_else(|| value_error("plan needs two different arms; only control may be null"))?;
    let candidate = match arms.get("candidate") {
        Some(Value::String(text)) if is_sha256_str(text) => text.clone(),
        _ => {
            return Err(value_error(
                "plan needs two different arms; only control may be null",
            ));
        }
    };
    let control = match arms.get("control") {
        Some(Value::Null) => None,
        Some(Value::String(text)) if is_sha256_str(text) => Some(text.clone()),
        _ => {
            return Err(value_error(
                "plan needs two different arms; only control may be null",
            ));
        }
    };
    if control.as_deref() == Some(candidate.as_str()) {
        return Err(value_error(
            "plan needs two different arms; only control may be null",
        ));
    }
    let model_object = plan
        .get("models")
        .and_then(Value::as_object)
        .filter(|models| !models.is_empty())
        .ok_or_else(|| value_error("plan must map each model to its provider"))?;
    if model_object.len() > MAX_MODELS {
        return Err(value_error(format!(
            "models count {} exceeds maximum {MAX_MODELS}",
            model_object.len()
        )));
    }
    let mut models = BTreeMap::new();
    for (model, provider) in model_object {
        let provider = provider
            .as_str()
            .filter(|provider| named(provider))
            .ok_or_else(|| value_error("plan must map each model to its provider"))?;
        if !named(model) {
            return Err(value_error("plan must map each model to its provider"));
        }
        models.insert(model.clone(), provider.to_owned());
    }
    let family_object = plan
        .get("families")
        .and_then(Value::as_object)
        .ok_or_else(|| value_error("plan needs named task families"))?;
    if family_object.len() > MAX_FAMILIES {
        return Err(value_error(format!(
            "plan has more than {MAX_FAMILIES} task families"
        )));
    }
    if family_object.is_empty() || !family_object.keys().all(|family| named(family)) {
        return Err(value_error("plan needs named task families"));
    }
    let learned = names(
        plan.get("learned_from")
            .ok_or_else(|| value_error("plan must list the families learned from"))?,
        "plan must list the families learned from",
    )?;
    if learned.is_empty() {
        return Err(value_error("plan must list the families learned from"));
    }
    let learned: BTreeSet<&str> = learned.iter().map(String::as_str).collect();
    if family_object
        .keys()
        .any(|family| learned.contains(family.as_str()))
    {
        return Err(value_error("a held-out family was used for learning"));
    }
    let mut owner = BTreeMap::new();
    for (family, tasks) in family_object {
        let tasks = names(tasks, "each task needs exactly one family")?;
        if tasks.is_empty() {
            return Err(value_error("each task needs exactly one family"));
        }
        for task in tasks {
            if owner.contains_key(&task) {
                return Err(value_error("each task needs exactly one family"));
            }
            owner.insert(task, family.clone());
        }
    }
    let repeats = count(plan.get("repeats"), 1, 100);
    let uses = count(plan.get("uses"), 1, 1_000_000_000);
    let min_saving_pct = count(plan.get("min_saving_pct"), 0, 99);
    let max_loss_points = count(plan.get("max_loss_points"), 1, 99);
    let comparisons = count(plan.get("comparisons"), 1, 10_000);
    let (Some(repeats), Some(uses), Some(min_saving_pct), Some(max_loss_points), Some(comparisons)) =
        (repeats, uses, min_saving_pct, max_loss_points, comparisons)
    else {
        return Err(value_error(
            "repeats, uses, saving, loss or comparisons is out of range",
        ));
    };
    Ok(Plan {
        control,
        candidate,
        models,
        families: family_object.keys().cloned().collect(),
        owner,
        repeats: u64::try_from(repeats)
            .map_err(|_| value_error("run count exceeds the supported range"))?,
        uses: u64::try_from(uses)
            .map_err(|_| value_error("run count exceeds the supported range"))?,
        min_saving_pct,
        max_loss_points,
        comparisons: u64::try_from(comparisons)
            .map_err(|_| value_error("run count exceeds the supported range"))?,
    })
}

/// Validate a receipt list with optional per-run fields and return its rows.
fn bills<'a>(rows: &'a Value, extra: &[&str]) -> Result<Vec<&'a Value>> {
    let rows = rows
        .as_array()
        .ok_or_else(|| value_error("receipts must be a list"))?;
    let allowed = BILL.iter().chain(extra.iter()).copied().collect::<Vec<_>>();
    let mut output = Vec::with_capacity(rows.len());
    for row in rows {
        let object = row
            .as_object()
            .ok_or_else(|| value_error("receipt has missing or extra fields"))?;
        let fields_ok = allowed.iter().all(|field| object.contains_key(*field))
            && object
                .keys()
                .all(|field| field.as_str() == "cache" || allowed.contains(&field.as_str()));
        if !fields_ok {
            return Err(value_error("receipt has missing or extra fields"));
        }
        if object
            .get("id")
            .and_then(Value::as_str)
            .is_none_or(|id| !named(id))
            || object
                .get("provider")
                .and_then(Value::as_str)
                .is_none_or(|provider| !named(provider))
            || object
                .get("model")
                .and_then(Value::as_str)
                .is_none_or(|model| !named(model))
        {
            return Err(value_error(
                "receipt needs an ID, model, provider and settled flag",
            ));
        }
        let settled = match object.get("settled") {
            Some(Value::Bool(flag)) => *flag,
            _ => {
                return Err(value_error(
                    "receipt needs an ID, model, provider and settled flag",
                ));
            }
        };
        // Validate settled costs here, before the caller can return an
        // "unknown" verdict for unscored or open evidence. Malformed evidence,
        // including non-positive, imprecise, or unmeterable costs, stays an
        // integrity failure rather than being downgraded.
        let cost = object
            .get("cost")
            .ok_or_else(|| value_error("a settled receipt reports no cost"))?;
        if settled {
            let Some(amount) = value_to_rational(cost) else {
                return Err(value_error("a settled receipt reports no cost"));
            };
            if amount.is_zero() {
                return Err(value_error("a settled receipt reports no cost"));
            }
            if amount.is_negative() || cost_is_imprecise(Some(cost)) {
                return Err(value_error("invalid reported cost"));
            }
            // A settled cost must also meter to a finite float, so an
            // overflowing lexeme like 1e309 fails closed here instead of
            // waiting for the per-model route checks the "unknown" return
            // skips.
            let Some(decimal) = Decimal::from_value(cost) else {
                return Err(value_error("invalid reported cost"));
            };
            if !meter_float(&decimal).is_finite() {
                return Err(value_error("invalid reported cost"));
            }
        } else if !cost.is_null() {
            return Err(value_error("an open receipt has a cost"));
        }
        output.push(row);
    }
    Ok(output)
}

/// One ledger receipt with the fields every planned run pins.
struct Receipt<'a> {
    value: &'a Value,
    model: &'a str,
}

/// Cell evidence after rows and receipts have been joined.
struct Evidence<'a> {
    passed: Option<bool>,
    receipts: Vec<&'a Value>,
}

/// Validated results joined exactly to the planned roster.
struct Loaded<'a> {
    cells: BTreeMap<Cell, Evidence<'a>>,
    receipts: Vec<&'a Value>,
    setup: Vec<&'a Value>,
}

/// A cell paired with its evidence, grouped under one model.
struct CellRecord<'map, 'data> {
    cell: &'map Cell,
    evidence: &'map Evidence<'data>,
}

/// Partition cells by model once so each verdict scans only its own cells.
fn cells_by_model<'map, 'data>(
    cells: &'map BTreeMap<Cell, Evidence<'data>>,
) -> BTreeMap<&'map str, Vec<CellRecord<'map, 'data>>> {
    let mut grouped: BTreeMap<&'map str, Vec<CellRecord<'map, 'data>>> = BTreeMap::new();
    for (cell, evidence) in cells {
        grouped
            .entry(cell.0.as_str())
            .or_default()
            .push(CellRecord { cell, evidence });
    }
    grouped
}

fn receipt_cell(receipt: &Receipt<'_>) -> Option<Cell> {
    let object = receipt.value.as_object()?;
    let arm = object.get("arm").and_then(Value::as_str)?;
    let task = object.get("task").and_then(Value::as_str)?;
    let repeat = object.get("repeat").and_then(strict_i64)?;
    let repeat = u64::try_from(repeat).ok()?;
    Some((
        receipt.model.to_owned(),
        arm.to_owned(),
        task.to_owned(),
        repeat,
    ))
}

/// Join rows and receipts to the planned roster without dropping any evidence.
#[allow(
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::too_many_lines
)]
fn load<'a>(plan_value: &Value, plan: &Plan, results: &'a Value) -> Result<Loaded<'a>> {
    let plan_object = plan_value
        .as_object()
        .ok_or_else(|| value_error("plan has missing or extra fields"))?;
    let results = results
        .as_object()
        .ok_or_else(|| value_error("results have missing or extra fields"))?;
    exact_fields(results, &RESULTS, "results have missing or extra fields")?;
    if SHARED
        .iter()
        .any(|field| results.get(*field) != plan_object.get(*field))
    {
        return Err(value_error(
            "results use other tasks, settings or another grader",
        ));
    }
    let receipt_rows = bills(
        results
            .get("receipts")
            .ok_or_else(|| value_error("receipts must be a list"))?,
        &["arm", "task", "repeat"],
    )?;
    let mut ledger: BTreeMap<&'a str, Receipt<'a>> = BTreeMap::new();
    for &row in &receipt_rows {
        let object = row
            .as_object()
            .ok_or_else(|| value_error("receipt has missing or extra fields"))?;
        let id = object
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("receipt is charged twice"))?;
        if ledger.contains_key(id) {
            return Err(value_error("a receipt is charged twice"));
        }
        let model = object
            .get("model")
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("receipt uses another provider or model"))?;
        let provider = object
            .get("provider")
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("receipt uses another provider or model"))?;
        if plan.models.get(model).map(String::as_str) != Some(provider) {
            return Err(value_error("receipt uses another provider or model"));
        }
        ledger.insert(id, Receipt { value: row, model });
    }
    let setup_rows = bills(
        results
            .get("setup")
            .ok_or_else(|| value_error("receipts must be a list"))?,
        &[],
    )?;
    if setup_rows.is_empty() {
        return Err(value_error(
            "setup must list the requests that made the candidate",
        ));
    }
    // Reject duplicate or reused setup IDs before the caller can return an
    // "unknown" verdict for unscored evidence. This is intentional fail-closed
    // hardening of the receipt ledger, not a case to relax.
    let mut setup_ids = BTreeSet::new();
    for &row in &setup_rows {
        let id = row
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("a receipt is charged twice"))?;
        if ledger.contains_key(id) || !setup_ids.insert(id) {
            return Err(value_error("a receipt is charged twice"));
        }
    }
    let rows = results
        .get("rows")
        .and_then(Value::as_array)
        .ok_or_else(|| value_error("results need a list of rows"))?;
    let mut cells: BTreeMap<Cell, Evidence<'a>> = BTreeMap::new();
    let mut claimed = BTreeSet::new();
    for row in rows {
        let object = row
            .as_object()
            .ok_or_else(|| value_error("row has missing or extra fields"))?;
        exact_fields(object, &ROW, "row has missing or extra fields")?;
        let model = object
            .get("model")
            .and_then(Value::as_str)
            .filter(|model| named(model))
            .ok_or_else(|| value_error("row does not name its run"))?;
        let arm = object
            .get("arm")
            .and_then(Value::as_str)
            .filter(|arm| named(arm))
            .ok_or_else(|| value_error("row does not name its run"))?;
        let task = object
            .get("task")
            .and_then(Value::as_str)
            .filter(|task| named(task))
            .ok_or_else(|| value_error("row does not name its run"))?;
        let repeat = object
            .get("repeat")
            .and_then(strict_i64)
            .and_then(|repeat| u64::try_from(repeat).ok())
            .ok_or_else(|| value_error("row does not name its run"))?;
        let cell = (model.to_owned(), arm.to_owned(), task.to_owned(), repeat);
        let planned = plan.models.contains_key(model)
            && ARMS.contains(&arm)
            && plan.owner.contains_key(task)
            && repeat < plan.repeats;
        if !planned || cells.contains_key(&cell) {
            return Err(value_error("row is unplanned or repeated"));
        }
        let artifact_ok = match arm {
            "control" => match &plan.control {
                Some(digest) => {
                    object.get("artifact_sha256").and_then(Value::as_str) == Some(digest.as_str())
                }
                None => object.get("artifact_sha256").is_some_and(Value::is_null),
            },
            "candidate" => {
                object.get("artifact_sha256").and_then(Value::as_str)
                    == Some(plan.candidate.as_str())
            }
            _ => false,
        };
        if !artifact_ok {
            return Err(value_error("row used another artifact"));
        }
        let passed = match object.get("passed") {
            Some(Value::Null) => None,
            Some(Value::Bool(flag)) => Some(*flag),
            _ => return Err(value_error("passed must be true, false or null")),
        };
        let requests = names(
            object
                .get("requests")
                .ok_or_else(|| value_error("row must list the requests it sent"))?,
            "row must list the requests it sent",
        )?;
        if requests.is_empty() {
            return Err(value_error("row must list the requests it sent"));
        }
        let mut receipts = Vec::with_capacity(requests.len());
        for key in requests {
            let receipt = ledger
                .get(key.as_str())
                .ok_or_else(|| value_error("a request has no receipt"))?;
            if !claimed.insert(key) {
                return Err(value_error("a receipt belongs to another run"));
            }
            if receipt_cell(receipt) != Some(cell.clone()) {
                return Err(value_error("a receipt belongs to another run"));
            }
            receipts.push(receipt.value);
        }
        cells.insert(cell, Evidence { passed, receipts });
    }
    let repeats = usize::try_from(plan.repeats)
        .map_err(|_| value_error("planned run count exceeds the supported range"))?;
    let expected = plan
        .models
        .len()
        .checked_mul(plan.owner.len())
        .and_then(|count| count.checked_mul(ARMS.len()))
        .and_then(|count| count.checked_mul(repeats))
        .ok_or_else(|| value_error("planned run count exceeds the supported range"))?;
    if cells.len() != expected {
        return Err(value_error("both arms must cover exactly the planned runs"));
    }
    if claimed.len() != ledger.len() {
        return Err(value_error("a receipt belongs to no run"));
    }
    Ok(Loaded {
        cells,
        receipts: receipt_rows,
        setup: setup_rows,
    })
}

/// Exact spend of a receipt group, through the same route checks as workload-mix.
fn cost_of_receipts(
    rows: &[&Value],
    model: &str,
    provider: &str,
    seen: &mut BTreeSet<String>,
) -> Result<BigRational> {
    let mut total = BigRational::zero();
    for row in rows {
        let object = row
            .as_object()
            .ok_or_else(|| value_error("expected request objects"))?;
        let cost = object
            .get("cost")
            .and_then(value_to_rational)
            .ok_or_else(|| value_error("invalid reported cost"))?;
        if cost.is_negative() || (!cost.is_zero() && cost_is_imprecise(object.get("cost"))) {
            return Err(value_error("invalid reported cost"));
        }
        total += cost;
    }
    let mut attempts = Vec::with_capacity(rows.len());
    for row in rows {
        let object = row
            .as_object()
            .ok_or_else(|| value_error("expected request objects"))?;
        let mut clone = object.clone();
        clone.remove("model");
        clone.insert(
            "models".to_owned(),
            Value::Array(vec![Value::String(model.to_owned())]),
        );
        if let Some(cost) = object.get("cost")
            && (decimal_lexeme(cost).is_some()
                || cost
                    .as_number()
                    .is_some_and(|number| !number.is_i64() && !number.is_u64()))
        {
            let Some(decimal) = Decimal::from_value(cost) else {
                return Err(value_error("invalid reported cost"));
            };
            let float = meter_float(&decimal);
            if !float.is_finite() {
                return Err(value_error("invalid reported cost"));
            }
            let Some(number) = Number::from_f64(float) else {
                return Err(value_error("invalid reported cost"));
            };
            clone.insert("cost".to_owned(), Value::Number(number));
        }
        attempts.push(Value::Object(clone));
    }
    let mut grouped = Map::new();
    grouped.insert("attempt".to_owned(), Value::Array(attempts));
    summarize(model, &Value::Object(grouped), &[])?;
    for row in rows {
        if row.get("provider").and_then(Value::as_str) != Some(provider) {
            return Err(value_error("provider mismatch"));
        }
    }
    for row in rows {
        let id = row
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| named(id))
            .ok_or_else(|| value_error("expected unique receipt IDs across both arms"))?;
        if !seen.insert(id.to_owned()) {
            return Err(value_error("expected unique receipt IDs across both arms"));
        }
    }
    Ok(total)
}

fn cost_is_imprecise(cost: Option<&Value>) -> bool {
    let Some(decimal) = cost.and_then(Decimal::from_value) else {
        return true;
    };
    !decimal.within_precision() || decimal.to_rational().is_none()
}

/// Approximate a decimal cost as a finite metering float.
///
/// The summary is used only for route and receipt validation; exact costs are
/// read separately. Very large coefficients can overflow both numerator and
/// denominator even when the value itself is near one, so a non-finite lossy
/// conversion falls back to the value's base-ten magnitude.
fn meter_float(decimal: &Decimal) -> f64 {
    let lossy = decimal.to_f64_lossy();
    if lossy.is_finite() {
        return lossy;
    }
    let adjusted = decimal.adjusted();
    if adjusted > 308 {
        return f64::INFINITY;
    }
    if adjusted < -323 {
        return 0.0;
    }
    // At the largest representable exponent the magnitude can still exceed
    // `f64::MAX`; the base-ten fallback below would hide that overflow as a
    // finite value, so compare the exact rational against the largest finite
    // float first. Smaller magnitudes are below `f64::MAX` by construction.
    if adjusted == 308
        && let Some(max_finite) = BigRational::from_float(f64::MAX)
        && let Some(rational) = decimal.to_rational()
        && rational.abs() > max_finite
    {
        return if decimal.is_negative() {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let exponent = i32::try_from(adjusted).unwrap_or(0);
    10_f64.powi(exponent)
}

fn saving(block: &Block, weight: &BigRational) -> Option<(BigRational, BigRational)> {
    if block[0].is_zero() {
        return None;
    }
    let factor = weight.clone() / block[0].clone();
    let mut values = [
        BigRational::zero(),
        BigRational::zero(),
        BigRational::zero(),
        BigRational::zero(),
    ];
    for index in 0..4 {
        values[index] += factor.clone() * block[index + 1].clone();
    }
    let [spend, successes, other, verified] = values;
    if successes.is_zero() || verified.is_zero() {
        return None;
    }
    let baseline = spend / successes;
    let saving = baseline.clone() - other / verified;
    Some((saving, baseline))
}

fn misses(result: Option<&(BigRational, BigRational)>, floor: i64) -> bool {
    let Some((saving, baseline)) = result else {
        return true;
    };
    saving.is_negative()
        || saving.is_zero()
        || saving.clone() * rat_i64(100) < rat_i64(floor) * baseline.clone()
}

/// P(Binomial(n, p) <= k), exactly.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when `k > n`, when `n` exceeds
/// [`MAX_BINOMIAL_N`], or when `p` is outside the closed unit interval.
pub fn at_most(k: usize, n: usize, p: &BigRational) -> Result<BigRational> {
    if n > MAX_BINOMIAL_N {
        return Err(value_error(format!(
            "binomial count exceeds the supported limit of {MAX_BINOMIAL_N}"
        )));
    }
    if k > n {
        return Err(value_error("invalid count"));
    }
    if p.is_negative() || *p > rat_i64(1) {
        return Err(value_error("invalid probability"));
    }
    let exponent =
        u32::try_from(n).map_err(|_| value_error("binomial count exceeds the supported range"))?;
    if *p == rat_i64(1) {
        return Ok(if k >= n {
            rat_i64(1)
        } else {
            BigRational::zero()
        });
    }
    let one_minus = rat_i64(1) - p;
    let mut term = rational_pow(&one_minus, exponent);
    let mut total = BigRational::zero();
    for index in 0..=k {
        total += term.clone();
        if index == k {
            break;
        }
        term = term * BigRational::from_integer(BigInt::from(n - index))
            / BigRational::from_integer(BigInt::from(index + 1))
            * p.clone()
            / one_minus.clone();
    }
    Ok(total)
}

fn rational_pow(value: &BigRational, exponent: u32) -> BigRational {
    BigRational::new(
        value.numer().clone().pow(exponent),
        value.denom().clone().pow(exponent),
    )
}

#[allow(dead_code)]
fn binomial_tail(n: usize, k: usize) -> Result<BigRational> {
    if n > MAX_BINOMIAL_N {
        return Err(value_error(format!(
            "binomial count exceeds the supported limit of {MAX_BINOMIAL_N}"
        )));
    }
    if k > n {
        return Err(value_error("invalid count"));
    }
    let mut total = BigInt::from(0);
    let mut term = BigInt::from(1);
    let limit = n - k;
    for index in 0..=limit {
        total += &term;
        if index < limit {
            term = term * BigInt::from(n - index) / BigInt::from(index + 1);
        }
    }
    let exponent =
        u32::try_from(n).map_err(|_| value_error("binomial count exceeds the supported range"))?;
    Ok(BigRational::new(total, BigInt::from(2).pow(exponent)))
}

/// Exact lower bound on the median, or `None` when too few families are present.
///
/// This accumulates `C(n, index)` once per family and compares the exact
/// integer `total * alpha.denominator` against `alpha.numerator * 2^n`, which
/// is the same test as `P(Binomial(n, 1/2) >= n - index) > alpha` without
/// rebuilding every tail sum from scratch.
fn median_bound(values: &[BigRational], alpha: &BigRational) -> Result<Option<BigRational>> {
    let n = values.len();
    if n > MAX_BINOMIAL_N {
        return Err(value_error(format!(
            "binomial count exceeds the supported limit of {MAX_BINOMIAL_N}"
        )));
    }
    let mut sorted = values.to_vec();
    sorted.sort();
    let exponent =
        u32::try_from(n).map_err(|_| value_error("binomial count exceeds the supported range"))?;
    let threshold = alpha.numer() * BigInt::from(2).pow(exponent);
    let mut total = BigInt::from(0);
    let mut term = BigInt::from(1);
    let mut best = None;
    for (index, value) in sorted.iter().enumerate() {
        total += &term;
        if &total * alpha.denom() > threshold {
            break;
        }
        best = Some(value.clone());
        if index + 1 < n {
            term = term * BigInt::from(n - index) / BigInt::from(index + 1);
        }
    }
    Ok(best)
}

/// Largest share of families that may do worse, rounded up to 0.1 points.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] when `k > n`, when `n` exceeds
/// [`MAX_BINOMIAL_N`], or when `alpha` is outside the open unit interval.
pub fn loss_bound(k: usize, n: usize, alpha: &BigRational) -> Result<f64> {
    if alpha <= &BigRational::zero() || alpha >= &rat_i64(1) {
        return Err(value_error("invalid probability"));
    }
    if n > MAX_BINOMIAL_N {
        return Err(value_error(format!(
            "binomial count exceeds the supported limit of {MAX_BINOMIAL_N}"
        )));
    }
    let mut low = 0_i32;
    let mut high = 1000_i32;
    while high - low > 1 {
        let mid = i32::midpoint(low, high);
        let share = BigRational::new(BigInt::from(mid), BigInt::from(1000));
        if at_most(k, n, &share)? <= *alpha {
            high = mid;
        } else {
            low = mid;
        }
    }
    Ok(f64::from(high) / 10.0)
}

fn rounded_value(value: &BigRational) -> Result<Value> {
    finite_f64_value(round_two(rational_to_f64(value)?)?)
}

fn percent(saving: Option<&(BigRational, BigRational)>) -> Result<Value> {
    let Some((difference, baseline)) = saving else {
        return Ok(Value::Null);
    };
    if baseline.is_zero() {
        return Ok(Value::Null);
    }
    let fraction = difference.clone() * rat_i64(100) / baseline.clone();
    rounded_value(&fraction)
}

/// One model's verdict.
#[allow(
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::too_many_lines
)]
fn judge(
    plan: &Plan,
    cells: &[CellRecord<'_, '_>],
    model: &str,
    setup: &BigRational,
    seen: &mut BTreeSet<String>,
) -> Result<Value> {
    let mut blocks: BTreeMap<String, Block> = plan
        .families
        .iter()
        .map(|family| (family.clone(), zero_block()))
        .collect();
    let provider = plan
        .models
        .get(model)
        .ok_or_else(|| value_error("plan must map each model to its provider"))?;
    for record in cells {
        let cell = record.cell;
        let evidence = record.evidence;
        let family = plan
            .owner
            .get(&cell.2)
            .ok_or_else(|| value_error("each task needs exactly one family"))?;
        let cost = cost_of_receipts(&evidence.receipts, model, provider, seen)?;
        let passed = evidence
            .passed
            .ok_or_else(|| value_error("unscored rows"))?;
        let block = blocks
            .get_mut(family)
            .ok_or_else(|| value_error("plan needs named task families"))?;
        if cell.1 == "control" {
            block[0] += rat_i64(1);
        }
        let at = if cell.1 == "control" { 1 } else { 3 };
        block[at] += cost;
        if passed {
            block[at + 1] += rat_i64(1);
        }
    }
    let total = blocks.values().fold(zero_block(), |mut total, block| {
        for index in 0..5 {
            total[index] += block[index].clone();
        }
        total
    });
    if !blocks.values().all(|block| !block[1].is_zero()) || total[3].is_zero() {
        return Err(value_error(
            "a family or arm reports no cost: savings cannot be measured",
        ));
    }
    let mut charged = total.clone();
    charged[3] += setup.clone();
    let whole = saving(&charged, &total[0]);
    let family_count = u64::try_from(blocks.len())
        .map_err(|_| value_error("family count exceeds the supported range"))?;
    let mut without = BTreeMap::new();
    for (family, block) in &blocks {
        let result = if blocks.len() > 1 {
            let mut remaining = charged.clone();
            for index in 0..5 {
                remaining[index] -= block[index].clone();
            }
            saving(&remaining, &total[0])
        } else {
            None
        };
        without.insert(family.clone(), result);
    }
    let denominator = BigInt::from(20) * BigInt::from(plan.comparisons);
    let alpha = BigRational::new(BigInt::from(1), denominator);
    let mut worse: Vec<String> = blocks
        .iter()
        .filter(|(_, block)| block[4] < block[2])
        .map(|(family, _)| family.clone())
        .collect();
    worse.sort();
    let family_share = rat_u64(family_count);
    let mut family_savings = Vec::with_capacity(blocks.len());
    for block in blocks.values() {
        let adjusted = block[3].clone() + setup.clone() / family_share.clone();
        family_savings.push(rat_i64(100) * (rat_i64(1) - adjusted / block[1].clone()));
    }
    let bound = median_bound(&family_savings, &alpha)?;
    let floor = plan.min_saving_pct;
    let mut fragile: Vec<String> = without
        .iter()
        .filter(|(_, result)| misses(result.as_ref(), floor))
        .map(|(family, _)| family.clone())
        .collect();
    fragile.sort();
    let margin = BigRational::new(BigInt::from(plan.max_loss_points), BigInt::from(100));
    let mut reasons = Vec::new();
    if total[4] < total[2] {
        reasons.push("solves fewer runs".to_owned());
    }
    if at_most(worse.len(), blocks.len(), &margin)? > alpha {
        reasons.push("too many families may do worse".to_owned());
    }
    if misses(whole.as_ref(), floor) {
        reasons.push("saving per solved run misses the target".to_owned());
    }
    if !fragile.is_empty() {
        reasons.push("saving depends on one family".to_owned());
    }
    if bound.is_none() {
        reasons.push("too few families to bound the saving".to_owned());
    }
    if let Some(bound) = &bound
        && (bound.clone() < rat_i64(floor) || *bound <= BigRational::zero())
    {
        reasons.push("typical family saving may miss the target".to_owned());
    }
    let mut passed = Map::new();
    passed.insert("control".to_owned(), u64_value(rational_u64(&total[2])?));
    passed.insert("candidate".to_owned(), u64_value(rational_u64(&total[4])?));
    let mut cost = Map::new();
    cost.insert(
        "control".to_owned(),
        finite_f64_value(rational_to_f64(&total[1])?)?,
    );
    cost.insert(
        "candidate".to_owned(),
        finite_f64_value(rational_to_f64(&total[3])?)?,
    );
    let without_values = without
        .iter()
        .map(|(family, result)| percent(result.as_ref()).map(|value| (family.clone(), value)))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .collect::<Map<String, Value>>();
    let mut report = Map::new();
    report.insert(
        "reasons".to_owned(),
        Value::Array(reasons.into_iter().map(Value::String).collect()),
    );
    report.insert("runs".to_owned(), u64_value(rational_u64(&total[0])?));
    report.insert("passed".to_owned(), Value::Object(passed));
    report.insert("cost".to_owned(), Value::Object(cost));
    report.insert(
        "setup_share".to_owned(),
        finite_f64_value(rational_to_f64(setup)?)?,
    );
    report.insert("saving_pct_per_solved".to_owned(), percent(whole.as_ref())?);
    report.insert(
        "saving_pct_without_family".to_owned(),
        Value::Object(without_values),
    );
    report.insert(
        "fragile_families".to_owned(),
        Value::Array(fragile.into_iter().map(Value::String).collect()),
    );
    report.insert(
        "median_family_saving_pct_at_least".to_owned(),
        match &bound {
            Some(value) => rounded_value(value)?,
            None => Value::Null,
        },
    );
    report.insert(
        "worse_families".to_owned(),
        Value::Array(worse.iter().cloned().map(Value::String).collect()),
    );
    report.insert(
        "families_worse_pct_at_most".to_owned(),
        finite_f64_value(loss_bound(worse.len(), blocks.len(), &alpha)?)?,
    );
    Ok(Value::Object(report))
}

fn header(plan: &Plan, tasks: usize) -> Result<Map<String, Value>> {
    let family_count = u64::try_from(plan.families.len())
        .map_err(|_| value_error("family count exceeds the supported range"))?;
    let task_count =
        u64::try_from(tasks).map_err(|_| value_error("task count exceeds the supported range"))?;
    let denominator = BigInt::from(20) * BigInt::from(plan.comparisons);
    let confidence = BigRational::new(denominator.clone() - BigInt::from(1), denominator);
    let mut report = Map::new();
    report.insert("scope".to_owned(), Value::from(SCOPE));
    report.insert("families".to_owned(), u64_value(family_count));
    report.insert("tasks".to_owned(), u64_value(task_count));
    report.insert("repeats".to_owned(), u64_value(plan.repeats));
    report.insert(
        "confidence".to_owned(),
        finite_f64_value(rational_to_f64(&confidence)?)?,
    );
    Ok(report)
}

/// Refuse any object carrying the reserved decimal marker key.
///
/// Only `json::parse_decimal` may build marker objects, and it rejects the
/// key in untrusted source text, so a value from any other route that still
/// contains one is a spoofed provenance claim. The walk uses an explicit
/// stack so deeply nested values cannot overflow the call stack.
fn refuse_decimal_markers(value: &Value) -> Result<()> {
    let mut pending = vec![value];
    while let Some(current) = pending.pop() {
        match current {
            Value::Array(items) => pending.extend(items.iter()),
            Value::Object(object) => {
                if object.contains_key(DECIMAL_MARKER) {
                    return Err(value_error("reserved decimal marker key"));
                }
                pending.extend(object.values());
            }
            _ => {}
        }
    }
    Ok(())
}

/// Compare recorded control and candidate runs against a pinned plan.
///
/// This entry point is for callers that built `serde_json` values
/// themselves: it refuses any object carrying the reserved decimal marker
/// key before validating, so a hand-built value cannot pass a tagged cost
/// off as `json::parse_decimal` output. Callers that already parsed with
/// that parser go through `compare_parsed` instead.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for malformed, extra, missing,
/// repeated or contradictory evidence, for any cost that is not a finite
/// positive decimal, and for any object containing the reserved decimal
/// marker key.
pub fn compare(plan: &Value, results: &Value) -> Result<Value> {
    refuse_decimal_markers(plan)?;
    refuse_decimal_markers(results)?;
    compare_parsed(plan, results)
}

/// Compare parsed control and candidate runs against a pinned plan.
///
/// Both documents must come from `json::parse_decimal`: its marker objects
/// are the accepted representation of decimal lexemes, and that parser
/// already refuses the reserved marker key in the source text, so every
/// marker found here was produced from an ordinary decimal literal.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] for malformed, extra, missing,
/// repeated or contradictory evidence, and for any cost that is not a finite
/// positive decimal.
#[allow(
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::too_many_lines
)]
pub(crate) fn compare_parsed(plan: &Value, results: &Value) -> Result<Value> {
    let parsed = check_plan(plan)?;
    let loaded = load(plan, &parsed, results)?;
    let mut report = header(&parsed, parsed.owner.len())?;
    let unscored = loaded
        .cells
        .values()
        .filter(|evidence| evidence.passed.is_none())
        .count();
    let unsettled = loaded
        .receipts
        .iter()
        .chain(loaded.setup.iter())
        .filter(|row| !matches!(row.get("settled").and_then(Value::as_bool), Some(true)))
        .count();
    if unscored > 0 || unsettled > 0 {
        report.insert("decision".to_owned(), Value::from("unknown"));
        report.insert(
            "unscored_runs".to_owned(),
            u64_value(
                u64::try_from(unscored)
                    .map_err(|_| value_error("run count exceeds the supported range"))?,
            ),
        );
        report.insert(
            "open_receipts".to_owned(),
            u64_value(
                u64::try_from(unsettled)
                    .map_err(|_| value_error("run count exceeds the supported range"))?,
            ),
        );
        report.insert("models".to_owned(), Value::Null);
        return Ok(Value::Object(report));
    }
    let mut seen = BTreeSet::new();
    let mut setup_total = BigRational::zero();
    for &row in &loaded.setup {
        let object = row
            .as_object()
            .ok_or_else(|| value_error("expected request objects"))?;
        let model = object
            .get("model")
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("receipt needs an ID, model, provider and settled flag"))?;
        let provider = object
            .get("provider")
            .and_then(Value::as_str)
            .ok_or_else(|| value_error("receipt needs an ID, model, provider and settled flag"))?;
        setup_total += cost_of_receipts(&[row], model, provider, &mut seen)?;
    }
    let setup = setup_total / rat_u64(parsed.uses);
    let grouped = cells_by_model(&loaded.cells);
    let mut models = Map::new();
    let mut hold = false;
    for model in parsed.models.keys() {
        let cells: &[CellRecord<'_, '_>] = grouped.get(model.as_str()).map_or(&[], Vec::as_slice);
        let verdict = judge(&parsed, cells, model, &setup, &mut seen)?;
        if verdict
            .get("reasons")
            .and_then(Value::as_array)
            .is_some_and(|reasons| !reasons.is_empty())
        {
            hold = true;
        }
        models.insert(model.clone(), verdict);
    }
    report.insert(
        "decision".to_owned(),
        Value::from(if hold { "hold" } else { "clears" }),
    );
    report.insert("unscored_runs".to_owned(), u64_value(0));
    report.insert("open_receipts".to_owned(), u64_value(0));
    report.insert("models".to_owned(), Value::Object(models));
    Ok(Value::Object(report))
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;

    use super::binomial_tail;

    fn ratio(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }

    #[test]
    fn binomial_tail_matches_exact_upper_tail_sum() {
        assert_eq!(binomial_tail(4, 4).ok(), Some(ratio(1, 16)));
        assert_eq!(binomial_tail(4, 3).ok(), Some(ratio(5, 16)));
        assert_eq!(binomial_tail(5, 5).ok(), Some(ratio(1, 32)));
        assert_eq!(binomial_tail(20, 15).ok(), Some(ratio(21_700, 1_048_576)));
    }
}
