//! Net modelled input cost of a request-shrinking arm once compaction moves.
//!
//! `compaction-cost PLAN LEDGER [LEDGER ...] --sha256 DIGEST` reads saved
//! request ledgers, plain or gzip JSON Lines, and reprices them under a plan
//! frozen before scoring. Prices are scenario inputs, not a provider bill.
//! Reads are bounded: every ledger file and the decompressed gzip total stay
//! within [`MAX_DOCUMENT_BYTES`], so decompression bombs and oversized files
//! are refused instead of read.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use hermes_evolve_factory::gzip::inflate_gzip_member_offset;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use serde_json::{Map, Value};

use crate::attempt_ledger::LedgerOutcome;
use crate::cli::digests_equal;
use crate::decimal::value_to_rational;
use crate::error::{Result, VerificationError};
use crate::harness::sha256;
use crate::json::{
    canonical_string, dumps_default, parse_unique, py_string_repr, repr_f64, strict_i64, strict_u64,
};
use crate::util::{MAX_DOCUMENT_BYTES, finite_f64_value, rational_to_f64, read_bounded, u64_value};

/// Change parts reported per window and price set, in report order.
const PARTS: [&str; 5] = [
    "matched_reads",
    "matched_new",
    "shift_reads",
    "shift_new",
    "shift_summary",
];
/// Count fields summed per window in the report.
const COUNTS: [&str; 4] = ["compactions", "summaries", "requests", "output_tokens"];

fn value_error(message: impl Into<String>) -> VerificationError {
    VerificationError::Value(message.into())
}

/// Parse the command line: one plan, one or more ledgers, and a pinned digest.
fn parse_command(args: &[String]) -> Result<(String, Vec<String>, String)> {
    let mut positionals: Vec<String> = Vec::new();
    let mut digest: Option<String> = None;
    let mut after_separator = false;
    let mut index = 0_usize;
    while index < args.len() {
        let token = args[index].clone();
        index += 1;
        if after_separator || !token.starts_with("--") {
            positionals.push(token);
            continue;
        }
        if token == "--" {
            after_separator = true;
            continue;
        }
        let value = if let Some(rest) = token.strip_prefix("--sha256=") {
            rest.to_owned()
        } else if token == "--sha256" {
            let Some(next) = args.get(index) else {
                return Err(value_error("expected a value for --sha256"));
            };
            index += 1;
            next.clone()
        } else {
            return Err(value_error(format!("unrecognized option: {token}")));
        };
        if digest.replace(value).is_some() {
            return Err(value_error("repeated option --sha256"));
        }
    }
    let Some(digest) = digest else {
        return Err(value_error("missing required option --sha256"));
    };
    if positionals.len() < 2 {
        return Err(value_error("expected a plan and at least one ledger file"));
    }
    let ledgers = positionals.split_off(1);
    Ok((positionals[0].clone(), ledgers, digest))
}

/// Wrap a failed ledger read with its path, mirroring `Path.read_bytes` errors.
fn bounded_read(path: &str) -> Result<Vec<u8>> {
    read_bounded(Path::new(path), MAX_DOCUMENT_BYTES)
}

/// Split bytes like Python's `bytes.splitlines`: only `\n`, `\r` and `\r\n`.
fn split_lines(data: &[u8]) -> Vec<&[u8]> {
    let mut lines = Vec::new();
    let mut start = 0_usize;
    let mut index = 0_usize;
    while index < data.len() {
        match data[index] {
            b'\n' => {
                lines.push(&data[start..index]);
                index += 1;
                start = index;
            }
            b'\r' => {
                lines.push(&data[start..index]);
                index += 1;
                if data.get(index) == Some(&b'\n') {
                    index += 1;
                }
                start = index;
            }
            _ => index += 1,
        }
    }
    if start < data.len() {
        lines.push(&data[start..]);
    }
    lines
}

/// Decompress one or more concatenated gzip members under the shared byte cap.
fn gunzip_ledger(raw: &[u8], path: &str) -> Result<Vec<u8>> {
    let cap = usize::try_from(MAX_DOCUMENT_BYTES).unwrap_or(usize::MAX);
    let mut output = Vec::new();
    let mut offset = 0usize;
    loop {
        if offset >= raw.len() {
            return Err(value_error(format!(
                "{path}: incomplete or damaged gzip file"
            )));
        }
        let remaining = cap.saturating_sub(output.len());
        if remaining == 0 {
            return Err(value_error(format!(
                "{path}: decompressed ledger exceeds {MAX_DOCUMENT_BYTES} bytes"
            )));
        }
        let (member, consumed) =
            inflate_gzip_member_offset(&raw[offset..], remaining).map_err(|error| {
                let message = error.to_string();
                if message == "decompressed size exceeds hard limit"
                    || message == "decompressed output limit reached"
                {
                    value_error(format!(
                        "{path}: decompressed ledger exceeds {MAX_DOCUMENT_BYTES} bytes"
                    ))
                } else {
                    value_error(format!("{path}: incomplete or damaged gzip file"))
                }
            })?;
        if consumed == 0 || consumed > raw.len() - offset {
            return Err(value_error(format!(
                "{path}: incomplete or damaged gzip file"
            )));
        }
        offset += consumed;
        output.extend_from_slice(&member);
        if offset == raw.len() {
            return Ok(output);
        }
    }
}

/// Read every ledger path, plain or gzip JSON Lines, into run rows.
///
/// Files are read in order, each fully decoded before the next, so errors
/// carry the path and one-based line number of the first broken row.
pub fn read_ledger(paths: &[String]) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    for path in paths {
        let raw = bounded_read(path)?;
        let data = if raw.starts_with(&[0x1f, 0x8b]) {
            gunzip_ledger(&raw, path)?
        } else {
            raw
        };
        let lines = split_lines(&data);
        if lines.is_empty() {
            return Err(value_error(format!("{path}: empty ledger")));
        }
        for (index, line) in lines.iter().copied().enumerate() {
            let number = index + 1;
            let text = std::str::from_utf8(line)
                .map_err(|_| value_error(format!("{path}:{number}: invalid JSON row")))?;
            let row = parse_unique(text)
                .map_err(|_| value_error(format!("{path}:{number}: invalid JSON row")))?;
            if !row.is_object() {
                return Err(value_error(format!(
                    "{path}:{number}: expected one run per line"
                )));
            }
            rows.push(row);
        }
    }
    Ok(rows)
}

/// One frozen price set with exact rational prices.
#[derive(Clone, Debug)]
struct Prices {
    read: BigRational,
    new: BigRational,
    summary: BigRational,
}

/// One planned session: four raw scalar values plus their equality token.
#[derive(Clone, Debug)]
struct SessionKey {
    values: [Value; 4],
    token: String,
}

/// The validated plan: arms, exact prices, floor, and the session roster.
#[derive(Clone, Debug)]
pub struct Plan {
    stock: String,
    candidate: String,
    floor: BigRational,
    prices: Vec<(String, Prices)>,
    roster: Vec<SessionKey>,
}

/// Extract an exact nonnegative rational like Python's `Fraction(str(value))`.
fn number(value: &Value) -> Result<BigRational> {
    let error = || value_error("expected finite nonnegative prices and minimum saving");
    let Some(rational) = value_to_rational(value) else {
        return Err(error());
    };
    if rational < BigRational::zero() {
        return Err(error());
    }
    Ok(rational)
}

/// Hashable equality token for one scalar, mirroring Python's `==` semantics:
/// equal numbers and booleans collide, and strings only equal strings.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn scalar_token(value: &Value) -> Option<String> {
    match value {
        Value::Null => Some("n".to_owned()),
        Value::Bool(flag) => Some(format!("i{}", u8::from(*flag))),
        Value::Number(_) => {
            if let Some(unsigned) = strict_u64(value) {
                Some(format!("i{unsigned}"))
            } else if let Some(signed) = strict_i64(value) {
                Some(format!("i{signed}"))
            } else {
                let float = value.as_f64()?;
                // Exact integral test by IEEE-754 bit equality: the fraction
                // of an integral float is a signed zero. The i128 bracket is
                // [i64::MIN, u64::MAX + 1), so 2^63 gets its own integer token
                // instead of saturating onto i64::MAX.
                let fraction = float.fract().to_bits();
                let integral = float.is_finite() && matches!(fraction, 0 | 0x8000_0000_0000_0000);
                let in_i128_integer_range =
                    (-9_223_372_036_854_775_808.0..18_446_744_073_709_551_616.0).contains(&float);
                if integral && in_i128_integer_range {
                    let int_val = float as i128;
                    let normalized = if float.to_bits() == 0x8000_0000_0000_0000 {
                        0.0_f64
                    } else {
                        float
                    };
                    if (int_val as f64).to_bits() == normalized.to_bits() {
                        return Some(format!("i{int_val}"));
                    }
                }
                Some(format!("f{}", repr_f64(float)))
            }
        }
        Value::String(text) => Some(format!("s{text}")),
        Value::Array(_) | Value::Object(_) => None,
    }
}

/// Build the equality token of a four-value session key.
fn session_token(values: &[Value]) -> Option<String> {
    let tokens: Vec<Value> = values
        .iter()
        .map(|value| scalar_token(value).map(Value::String))
        .collect::<Option<Vec<_>>>()?;
    canonical_string(&Value::Array(tokens)).ok()
}

/// Python `str()` of a scalar window or family value.
fn scalar_text(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(flag) => if *flag { "True" } else { "False" }.to_owned(),
        Value::Number(number) => {
            if let Some(unsigned) = number.as_u64() {
                unsigned.to_string()
            } else if let Some(signed) = number.as_i64() {
                signed.to_string()
            } else if let Some(float) = number.as_f64() {
                repr_f64(float)
            } else {
                number.to_string()
            }
        }
        Value::String(text) => text.clone(),
        Value::Array(_) | Value::Object(_) => String::new(),
    }
}

/// JSON object-key text, matching `json.dumps` for non-string keys.
fn report_key(value: &Value) -> String {
    match value {
        Value::Null => "null".to_owned(),
        Value::Bool(flag) => flag.to_string(),
        _ => scalar_text(value),
    }
}

/// Python `repr()` of a scalar, used inside session diagnostics.
fn scalar_repr(value: &Value) -> String {
    match value {
        Value::String(text) => py_string_repr(text),
        other => scalar_text(other),
    }
}

/// Render a session key like Python's `list(key)`, for example `[1, 'mixed']`.
fn key_display(values: &[Value]) -> String {
    let rendered: Vec<String> = values.iter().map(scalar_repr).collect();
    format!("[{}]", rendered.join(", "))
}

/// Validate the frozen plan before any ledger is read.
pub fn parse_plan(plan: &Value) -> Result<Plan> {
    let fields = ["stock", "candidate", "prices", "minimum_saving", "sessions"];
    let Some(object) = plan.as_object() else {
        return Err(value_error("unexpected plan fields"));
    };
    if object.len() != fields.len() || !fields.iter().all(|field| object.contains_key(*field)) {
        return Err(value_error("unexpected plan fields"));
    }
    let stock = object
        .get("stock")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| value_error("expected two different arms"))?
        .to_owned();
    let candidate = object
        .get("candidate")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| value_error("expected two different arms"))?
        .to_owned();
    if stock == candidate {
        return Err(value_error("expected two different arms"));
    }
    let floor = number(object.get("minimum_saving").unwrap_or(&Value::Null))?;
    let Some(price_map) = object.get("prices").and_then(Value::as_object) else {
        return Err(value_error("expected at least one price set"));
    };
    if price_map.is_empty() {
        return Err(value_error("expected at least one price set"));
    }
    let mut prices = Vec::new();
    for (name, price) in price_map {
        let Some(entries) = price.as_object() else {
            return Err(value_error("each price set needs read, new and summary"));
        };
        let keys = ["read", "new", "summary"];
        if entries.len() != keys.len() || !keys.iter().all(|key| entries.contains_key(*key)) {
            return Err(value_error("each price set needs read, new and summary"));
        }
        let read = number(entries.get("read").unwrap_or(&Value::Null))?;
        let new = number(entries.get("new").unwrap_or(&Value::Null))?;
        let summary = number(entries.get("summary").unwrap_or(&Value::Null))?;
        prices.push((name.clone(), Prices { read, new, summary }));
    }
    let roster_error = "expected distinct [window, family, seed, rep] sessions";
    let Some(sessions) = object.get("sessions").and_then(Value::as_array) else {
        return Err(value_error(roster_error));
    };
    if sessions.is_empty() {
        return Err(value_error(roster_error));
    }
    let mut roster = Vec::new();
    let mut distinct = BTreeSet::new();
    for session in sessions {
        let Some(values) = session.as_array() else {
            return Err(value_error(roster_error));
        };
        if values.len() != 4 {
            return Err(value_error(roster_error));
        }
        let token = session_token(values).ok_or_else(|| value_error(roster_error))?;
        distinct.insert(token.clone());
        let values: Vec<Value> = values.clone();
        let Some(values) = <[Value; 4]>::try_from(values).ok() else {
            return Err(value_error(roster_error));
        };
        roster.push(SessionKey { values, token });
    }
    if distinct.len() != roster.len() {
        return Err(value_error(roster_error));
    }
    Ok(Plan {
        stock,
        candidate,
        floor,
        prices,
        roster,
    })
}

/// Extract a nonnegative integer count, refusing booleans and floats.
fn count(row: &Value, field: &str) -> Result<u64> {
    row.get(field)
        .and_then(strict_u64)
        .ok_or_else(|| value_error(format!("invalid {field} count")))
}

/// Borrow a ledger field that must be a JSON array.
fn array_field<'a>(row: &'a Value, field: &str) -> Result<&'a [Value]> {
    row.get(field)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .ok_or_else(|| value_error(format!("invalid {field} ledger field")))
}

/// Borrow one arm's request list from a run's `led` mapping.
fn ledger_rows<'a>(led: &'a Map<String, Value>, arm: &str) -> Result<&'a [Value]> {
    led.get(arm)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .ok_or_else(|| value_error(format!("missing request ledger for arm {arm}")))
}

/// Total cached and new input; reads cannot exceed the arm's previous request.
fn tokens(rows: &[Value]) -> Result<(u128, u128)> {
    if rows.is_empty() {
        return Err(value_error("empty request ledger"));
    }
    let mut reads = 0_u128;
    let mut new = 0_u128;
    let mut previous = 0_u128;
    for row in rows {
        let size = u128::from(count(row, "inp")?);
        let cached = u128::from(count(row, "cached")?);
        if cached > size.min(previous) {
            return Err(value_error(
                "cached tokens exceed this request or the previous one",
            ));
        }
        let overflow = "token totals exceed the count range";
        reads = reads
            .checked_add(cached)
            .ok_or_else(|| value_error(overflow))?;
        new = new
            .checked_add(size - cached)
            .ok_or_else(|| value_error(overflow))?;
        previous = size;
    }
    Ok((reads, new))
}

/// Check coverage against producer counters, not the accuracy of the producer.
fn coverage(run: &Value, requests: &[Value]) -> Result<()> {
    let requests_sent = count(run, "requests_sent")?;
    let summaries_sent = count(run, "summaries_sent")?;
    let sums = array_field(run, "sums")?;
    let request_total = u64::try_from(requests.len()).unwrap_or(u64::MAX);
    let summary_total = u64::try_from(sums.len()).unwrap_or(u64::MAX);
    if requests_sent != request_total || summaries_sent != summary_total {
        return Err(value_error(
            "request or summary charges missing from ledger",
        ));
    }
    let mut last: i128 = -1;
    for request in requests {
        let round = i128::from(count(request, "q")?);
        let kind = request.get("k").and_then(Value::as_str);
        if kind == Some("main") && round == last + 1 {
            last = round;
        } else if round != last || !matches!(kind, Some("main" | "re")) {
            return Err(value_error("missing or out-of-order work round"));
        }
    }
    if last != i128::from(count(run, "T")?) {
        return Err(value_error(
            "missing terminal round or unexpected extra work",
        ));
    }
    Ok(())
}

/// Exact numeric value of a scalar with booleans counted as zero and one.
fn py_number(value: &Value) -> Option<BigRational> {
    match value {
        Value::Bool(flag) => Some(BigRational::from_integer(BigInt::from(u8::from(*flag)))),
        Value::Number(_) => value_to_rational(value),
        _ => None,
    }
}

/// Python `==` for two scalars: numbers and booleans compare by value.
fn py_equal(left: &Value, right: &Value) -> bool {
    match (py_number(left), py_number(right)) {
        (Some(a), Some(b)) => a == b,
        _ => left == right,
    }
}

/// Whether two request lists agree on every `k` and `q` pair.
fn aligned(base: &[Value], repriced: &[Value]) -> bool {
    base.len() == repriced.len()
        && base.iter().zip(repriced.iter()).all(|(left, right)| {
            let kind = match (left.get("k"), right.get("k")) {
                (Some(l), Some(r)) => py_equal(l, r),
                (None, None) => true,
                _ => false,
            };
            let round = match (left.get("q"), right.get("q")) {
                (Some(l), Some(r)) => py_equal(l, r),
                (None, None) => true,
                _ => false,
            };
            kind && round
        })
}

/// Sum the inclusive input of a run's summary calls.
fn sum_inp(sums: &[Value]) -> Result<u128> {
    sums.iter().try_fold(0_u128, |total, item| {
        let value = u128::from(count(item, "inp")?);
        total
            .checked_add(value)
            .ok_or_else(|| value_error("summary input exceeds the count range"))
    })
}

/// Per-arm compactions, summaries, requests, and output token totals.
fn run_counts(row: &Value, requests: &[Value], sums: &[Value]) -> Result<[u128; 4]> {
    let cuts = array_field(row, "cuts")?;
    let output_tokens = requests
        .iter()
        .chain(sums.iter())
        .try_fold(0_u128, |total, item| {
            let value = u128::from(count(item, "out")?);
            total
                .checked_add(value)
                .ok_or_else(|| value_error("output tokens exceed the count range"))
        })?;
    Ok([
        u128::from(u64::try_from(cuts.len()).unwrap_or(u64::MAX)),
        u128::from(u64::try_from(sums.len()).unwrap_or(u64::MAX)),
        u128::from(u64::try_from(requests.len()).unwrap_or(u64::MAX)),
        output_tokens,
    ])
}

/// Token totals for stock, stock's repriced requests, and the candidate run.
#[derive(Clone)]
struct Session {
    tokens: [(u128, u128); 3],
    summaries: (u128, u128),
    counts: [[u128; 4]; 2],
}

/// Compare the two recorded runs of one planned session.
fn session(runs: &BTreeMap<String, &Value>, stock: &str, candidate: &str) -> Result<Session> {
    let (Some(a), Some(b)) = (runs.get(stock), runs.get(candidate)) else {
        return Err(value_error("missing stock or candidate run"));
    };
    for row in [*a, *b] {
        if !matches!(row.get("ok"), Some(Value::Bool(true))) || count(row, "failed")? != 0 {
            return Err(value_error("a failed run is not comparable work"));
        }
    }
    for field in ["T", "asked", "trigger"] {
        if count(a, field)? != count(b, field)? {
            return Err(value_error("the runs differ in work or compaction trigger"));
        }
    }
    let Some(led_a) = a.get("led").and_then(Value::as_object) else {
        return Err(value_error("missing request ledger"));
    };
    if !led_a.contains_key(candidate) {
        return Err(value_error(
            "stock's requests were not repriced for the candidate",
        ));
    }
    let Some(led_b) = b.get("led").and_then(Value::as_object) else {
        return Err(value_error("missing request ledger"));
    };
    let base = ledger_rows(led_a, stock)?;
    let repriced = ledger_rows(led_a, candidate)?;
    let own = ledger_rows(led_b, candidate)?;
    let tokens = [tokens(base)?, tokens(repriced)?, tokens(own)?];
    coverage(a, base)?;
    coverage(b, own)?;
    if !aligned(base, repriced) {
        return Err(value_error("repriced requests do not line up with stock"));
    }
    let sums_a = array_field(a, "sums")?;
    let sums_b = array_field(b, "sums")?;
    let summaries = (sum_inp(sums_a)?, sum_inp(sums_b)?);
    let counts = [run_counts(a, base, sums_a)?, run_counts(b, own, sums_b)?];
    Ok(Session {
        tokens,
        summaries,
        counts,
    })
}

/// Exact change per part as a share of the session's stock input cost.
fn changes(session: &Session, price: &Prices) -> Result<[BigRational; 5]> {
    let base = &session.tokens[0];
    let repriced = &session.tokens[1];
    let own = &session.tokens[2];
    let rate = |value: u128| BigRational::from_integer(BigInt::from(value));
    let total = &price.read * rate(base.0)
        + &price.new * rate(base.1)
        + &price.summary * rate(session.summaries.0);
    if total.is_zero() {
        return Err(value_error("stock input cost is zero under one price set"));
    }
    let moved = |price: &BigRational, after: u128, before: u128| {
        price.clone() * (rate(after) - rate(before))
    };
    Ok([
        &moved(&price.read, repriced.0, base.0) / &total,
        &moved(&price.new, repriced.1, base.1) / &total,
        &moved(&price.read, own.0, repriced.0) / &total,
        &moved(&price.new, own.1, repriced.1) / &total,
        &moved(&price.summary, session.summaries.1, session.summaries.0) / &total,
    ])
}

/// Exact sum of a change part list.
fn parts_sum(parts: &[BigRational]) -> BigRational {
    parts
        .iter()
        .fold(BigRational::zero(), |total, part| total + part)
}

/// Column-wise exact mean over per-session change parts.
fn mean_columns(rows: &[[BigRational; 5]]) -> [BigRational; 5] {
    let count = BigRational::from_integer(BigInt::from(rows.len()));
    let mut columns: [BigRational; 5] = std::array::from_fn(|_| BigRational::zero());
    for row in rows {
        for (column, part) in columns.iter_mut().zip(row.iter()) {
            *column = &*column + part;
        }
    }
    for column in &mut columns {
        *column = &*column / &count;
    }
    columns
}

/// Change, matched change, and shift change as JSON floats.
fn report_entry(parts: &[BigRational]) -> Result<Map<String, Value>> {
    let sum_of = |slice: &[BigRational]| -> Result<Value> {
        finite_f64_value(rational_to_f64(&parts_sum(slice))?)
    };
    let mut entry = Map::new();
    entry.insert("change".to_owned(), sum_of(parts)?);
    entry.insert("matched_change".to_owned(), sum_of(&parts[..2])?);
    entry.insert("shift_change".to_owned(), sum_of(&parts[2..])?);
    Ok(entry)
}

/// Sort key mirroring Python ordering of window and family names.
enum SortKey {
    Number(BigRational),
    Text(String),
}

/// Sort entries by their scalar display value like Python's `sorted`.
fn py_sorted<T>(items: Vec<T>, key: impl Fn(&T) -> Value) -> Result<Vec<T>> {
    if items.len() <= 1 {
        return Ok(items);
    }
    let mut keyed: Vec<(SortKey, T)> = Vec::with_capacity(items.len());
    for item in items {
        let value = key(&item);
        let sort_key = match &value {
            Value::Bool(_) | Value::Number(_) => SortKey::Number(
                py_number(&value).ok_or_else(|| value_error("unsortable session names"))?,
            ),
            Value::String(text) => SortKey::Text(text.clone()),
            _ => {
                return Err(value_error(
                    "windows and families must be numbers or strings",
                ));
            }
        };
        keyed.push((sort_key, item));
    }
    let texted = matches!(keyed[0].0, SortKey::Text(_));
    if keyed
        .iter()
        .any(|(sort, _)| matches!(sort, SortKey::Text(_)) != texted)
    {
        return Err(value_error(
            "windows and families must be numbers or strings",
        ));
    }
    keyed.sort_by(|left, right| match (&left.0, &right.0) {
        (SortKey::Number(a), SortKey::Number(b)) => a.cmp(b),
        (SortKey::Text(a), SortKey::Text(b)) => a.cmp(b),
        _ => std::cmp::Ordering::Equal,
    });
    Ok(keyed.into_iter().map(|(_, item)| item).collect())
}

/// One family's sessions inside a window.
#[derive(Clone)]
struct FamilyEntry {
    display: Value,
    sessions: Vec<Session>,
}

/// One window's families in first-seen order.
struct WindowEntry {
    display: Value,
    families: Vec<FamilyEntry>,
    family_index: BTreeMap<String, usize>,
}

impl WindowEntry {
    fn new(display: Value) -> Self {
        Self {
            display,
            families: Vec::new(),
            family_index: BTreeMap::new(),
        }
    }

    fn push(&mut self, family: Value, session: Session) {
        let token = token_of(&family);
        if let Some(index) = self.family_index.get(&token) {
            self.families[*index].sessions.push(session);
        } else {
            self.families.push(FamilyEntry {
                display: family,
                sessions: vec![session],
            });
            let index = self.families.len() - 1;
            self.family_index.insert(token, index);
        }
    }
}

/// Equality token of a scalar that already passed plan validation.
fn token_of(value: &Value) -> String {
    scalar_token(value).unwrap_or_default()
}

/// Index every stock and candidate run by session key, refusing repeats.
fn collect_runs<'a>(
    plan: &Plan,
    rows: &'a [Value],
) -> Result<BTreeMap<String, BTreeMap<String, &'a Value>>> {
    let mut runs: BTreeMap<String, BTreeMap<String, &'a Value>> = plan
        .roster
        .iter()
        .map(|key| (key.token.clone(), BTreeMap::new()))
        .collect();
    for row in rows {
        let Some(arm) = row.get("arm") else {
            return Err(value_error("missing run arm"));
        };
        let Some(name) = arm.as_str() else {
            continue;
        };
        if name != plan.stock && name != plan.candidate {
            continue;
        }
        let mut values: Vec<Value> = Vec::with_capacity(4);
        for field in ["window", "family", "seed", "rep"] {
            let Some(value) = row.get(field) else {
                return Err(value_error(format!("missing session field {field}")));
            };
            values.push(value.clone());
        }
        let display = key_display(&values);
        let Some(token) = session_token(&values) else {
            return Err(value_error("session values must be scalars"));
        };
        let Some(arms) = runs.get_mut(&token) else {
            return Err(value_error(format!(
                "unplanned or repeated run: {display} {name}"
            )));
        };
        if arms.contains_key(name) {
            return Err(value_error(format!(
                "unplanned or repeated run: {display} {name}"
            )));
        }
        arms.insert(name.to_owned(), row);
    }
    Ok(runs)
}

/// Build every session and group it by window and family.
fn group_sessions(
    plan: &Plan,
    runs: &BTreeMap<String, BTreeMap<String, &Value>>,
) -> Result<Vec<WindowEntry>> {
    let mut windows: Vec<WindowEntry> = Vec::new();
    let mut window_index: BTreeMap<String, usize> = BTreeMap::new();
    for key in &plan.roster {
        let arms = runs
            .get(&key.token)
            .ok_or_else(|| value_error("session values must be scalars"))?;
        let session = session(arms, &plan.stock, &plan.candidate).map_err(|error| {
            value_error(format!("session {}: {error}", key_display(&key.values)))
        })?;
        let token = token_of(&key.values[0]);
        let index = if let Some(index) = window_index.get(&token) {
            *index
        } else {
            windows.push(WindowEntry::new(key.values[0].clone()));
            let index = windows.len() - 1;
            window_index.insert(token, index);
            index
        };
        windows[index].push(key.values[1].clone(), session);
    }
    Ok(windows)
}

/// Assemble the report: per-window totals, per-price details, and reasons.
fn score(plan: &Plan, windows: Vec<WindowEntry>) -> Result<Value> {
    let mut reasons: Vec<String> = Vec::new();
    let mut totals: BTreeMap<String, Value> = BTreeMap::new();
    let mut report: BTreeMap<String, BTreeMap<String, Value>> = BTreeMap::new();
    let sorted = py_sorted(windows, |window: &WindowEntry| window.display.clone())?;
    for window in &sorted {
        let sessions: Vec<&Session> = window
            .families
            .iter()
            .flat_map(|family| family.sessions.iter())
            .collect();
        totals.insert(
            report_key(&window.display),
            Value::Object(window_totals(&sessions)?),
        );
        for (name, price) in &plan.prices {
            let families = py_sorted(window.families.clone(), |family: &FamilyEntry| {
                family.display.clone()
            })?;
            let mut detail = Map::new();
            let mut means: Vec<[BigRational; 5]> = Vec::new();
            for family in &families {
                let changes = family
                    .sessions
                    .iter()
                    .map(|session| changes(session, price))
                    .collect::<Result<Vec<_>>>()?;
                let nets: Vec<BigRational> = changes.iter().map(|parts| parts_sum(parts)).collect();
                let mean = mean_columns(&changes);
                means.push(mean.clone());
                detail.insert(
                    report_key(&family.display),
                    Value::Object(family_entry(family, &mean, &nets)?),
                );
                if parts_sum(&mean).is_positive() {
                    reasons.push(format!(
                        "{name}, window {}: {} costs more",
                        scalar_text(&window.display),
                        scalar_text(&family.display)
                    ));
                }
            }
            let overall = mean_columns(&means);
            let total_change = parts_sum(&overall);
            if !total_change.is_negative() || -total_change < plan.floor {
                reasons.push(format!(
                    "{name}, window {}: mean saving is below the minimum",
                    scalar_text(&window.display)
                ));
            }
            let mut parts = Map::new();
            for (part, value) in PARTS.iter().zip(overall.iter()) {
                parts.insert(
                    (*part).to_owned(),
                    finite_f64_value(rational_to_f64(value)?)?,
                );
            }
            let mut entry = report_entry(&overall)?;
            entry.insert("parts".to_owned(), Value::Object(parts));
            entry.insert("families".to_owned(), Value::Object(detail));
            report
                .entry(name.clone())
                .or_default()
                .insert(report_key(&window.display), Value::Object(entry));
        }
    }
    let distinct: BTreeSet<String> = plan
        .roster
        .iter()
        .map(|key| session_token(&key.values[1..]).unwrap_or_default())
        .collect();
    let json_count = |len: usize| u64_value(u64::try_from(len).unwrap_or(u64::MAX));
    let mut prices = Map::new();
    for (name, windows) in report {
        let mut entry = Map::new();
        for (window, value) in windows {
            entry.insert(window, value);
        }
        prices.insert(name, Value::Object(entry));
    }
    let decision = if reasons.is_empty() {
        "cheaper_in_model"
    } else {
        "hold"
    };
    let mut result = Map::new();
    result.insert("decision".to_owned(), Value::String(decision.to_owned()));
    result.insert(
        "reasons".to_owned(),
        Value::Array(reasons.into_iter().map(Value::String).collect()),
    );
    result.insert("distinct_sessions".to_owned(), json_count(distinct.len()));
    result.insert(
        "session_window_pairs".to_owned(),
        json_count(plan.roster.len()),
    );
    result.insert(
        "windows".to_owned(),
        Value::Object(totals.into_iter().collect()),
    );
    result.insert("prices".to_owned(), Value::Object(prices));
    Ok(Value::Object(result))
}

/// Per-arm window totals over every count field.
fn window_totals(sessions: &[&Session]) -> Result<Map<String, Value>> {
    let mut totals = Map::new();
    for (field_index, field) in COUNTS.iter().enumerate() {
        let mut per_arm = Map::new();
        for (arm_index, arm) in ["stock", "candidate"].iter().enumerate() {
            let total = sessions.iter().try_fold(0_u128, |total, session| {
                total
                    .checked_add(session.counts[arm_index][field_index])
                    .ok_or_else(|| value_error("window counts exceed the count range"))
            })?;
            let value = u64::try_from(total)
                .map_err(|_| value_error("window counts exceed the JSON integer range"))?;
            per_arm.insert((*arm).to_owned(), u64_value(value));
        }
        totals.insert((*field).to_owned(), Value::Object(per_arm));
    }
    Ok(totals)
}

/// One family's report entry: mean change, session counts, and worst session.
fn family_entry(
    family: &FamilyEntry,
    mean: &[BigRational; 5],
    nets: &[BigRational],
) -> Result<Map<String, Value>> {
    let cheaper = nets.iter().filter(|net| net.is_negative()).count();
    let worst = nets
        .iter()
        .max()
        .ok_or_else(|| value_error("family has no sessions"))?;
    let mut entry = report_entry(mean)?;
    entry.insert(
        "sessions".to_owned(),
        u64_value(u64::try_from(family.sessions.len()).unwrap_or(u64::MAX)),
    );
    entry.insert(
        "cheaper".to_owned(),
        u64_value(u64::try_from(cheaper).unwrap_or(u64::MAX)),
    );
    entry.insert(
        "worst".to_owned(),
        finite_f64_value(rational_to_f64(worst)?)?,
    );
    Ok(entry)
}

/// Weight sessions equally within a family and families equally per window.
pub fn compare(plan: &Plan, rows: &[Value]) -> Result<Value> {
    let runs = collect_runs(plan, rows)?;
    let windows = group_sessions(plan, &runs)?;
    score(plan, windows)
}

/// Run one compaction-cost comparison and capture its output.
///
/// `compaction-cost PLAN LEDGER [LEDGER ...] --sha256 DIGEST` verifies the
/// plan digest, validates the frozen plan, reads the ledgers in order, and
/// prints the report. Exit 0 means `cheaper_in_model`, 1 means `hold`, and 2
/// refuses broken or incomparable evidence.
pub fn run_with_output(args: &[String]) -> LedgerOutcome {
    let result = (|| -> Result<LedgerOutcome> {
        let (plan_path, ledger_paths, digest) = parse_command(args)?;
        let raw = bounded_read(&plan_path)?;
        if !digests_equal(&sha256(&raw), &digest) {
            return Err(value_error("compaction plan digest mismatch"));
        }
        let text = std::str::from_utf8(&raw)
            .map_err(|error| value_error(format!("invalid utf-8: {error}")))?;
        let plan_value = parse_unique(text)?;
        let plan = parse_plan(&plan_value)?;
        let rows = read_ledger(&ledger_paths)?;
        let result = compare(&plan, &rows)?;
        let hold = result.get("decision").and_then(Value::as_str) == Some("hold");
        Ok(LedgerOutcome {
            exit_code: i32::from(hold),
            stdout: format!("{}\n", dumps_default(&result)?),
            stderr: String::new(),
        })
    })();
    match result {
        Ok(outcome) => outcome,
        Err(error) => LedgerOutcome {
            exit_code: 2,
            stdout: String::new(),
            stderr: format!("integrity failure: {}: {}\n", error.kind_name(), error),
        },
    }
}
