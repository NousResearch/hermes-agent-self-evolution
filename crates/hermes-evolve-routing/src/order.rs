//! Counterbalanced catalog-order stress test with same-order repeat controls.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Index;
use std::path::Path;

use hermes_evolve_core::PyRandom;
use hermes_evolve_core::digest::sha256_str;
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

use crate::catalog::SkillCatalog;
use crate::dataset::{RoutingDataset, RoutingExample};
use crate::error::{Result, RoutingError};
use crate::evaluate::is_correct;
use crate::selectors::{Decision, parse_selection, selection_prompt};
use crate::shortlist::trace_model;
use crate::surface::{Roster, SurfaceCoverage, coverage};
use crate::util::{read_bounded_lines, split_lines, value_map};

/// Maximum order trace file size accepted from disk.
pub const MAX_ORDER_FILE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum line length accepted in an order trace file.
pub const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;
/// Maximum number of rows accepted from an order trace file.
pub const MAX_ROWS: usize = 500_000;

/// Planned request tuple: example, arm label, and visible catalog pool.
pub type PlannedOrder = (RoutingExample, String, SkillCatalog);

/// Summary of an order-stress replay.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OrderReport {
    /// Recorded identity shared by every row, when present.
    pub model: Option<String>,
    /// Whether prompt digests were present and verified.
    pub prompt_verified: bool,
    /// Number of distinct requests.
    pub requests: usize,
    /// Correct count per arm label.
    pub correct: BTreeMap<String, usize>,
    /// Decisions carrying an unknown output.
    pub unknown_outputs: usize,
    /// Requests with a stable order flip.
    pub stable_order_flips: usize,
    /// Requests whose repeats disagreed.
    pub repeat_disagreements: usize,
    /// Stable flips that favored the reversed listing.
    pub reverse_wins_stable: usize,
    /// Stable flips that favored the original listing.
    pub reverse_losses_stable: usize,
    /// Request identifiers with stable order flips.
    pub flip_ids: Vec<String>,
    /// Request identifiers with repeat disagreements.
    pub noisy_ids: Vec<String>,
    /// Opt-in surface split by expected-skill availability.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub surface: Option<SurfaceCoverage>,
    #[serde(skip)]
    raw: BTreeMap<String, Value>,
}

impl OrderReport {
    /// Renders the report as a JSON object.
    pub fn as_dict(&self) -> Value {
        Value::Object(self.raw.clone().into_iter().collect())
    }

    /// Stores the serialized form backing `Index<&str>` lookups.
    fn with_raw(mut self) -> Self {
        self.raw = value_map(&self);
        self
    }
}

impl Index<&str> for OrderReport {
    type Output = Value;

    fn index(&self, key: &str) -> &Value {
        &self.raw[key]
    }
}

/// Builds the counterbalanced collection plan for a dataset and catalog.
///
/// Requests are shuffled with seed 401. Each request is repeated twice, with
/// the original and reversed catalog order alternating on consecutive rows.
pub fn plan(dataset: &RoutingDataset, catalog: &SkillCatalog) -> Result<Vec<PlannedOrder>> {
    let mut examples = dataset.examples.clone();
    let ids: BTreeSet<&str> = examples.iter().map(|example| example.id.as_str()).collect();
    if examples.is_empty() || ids.len() != examples.len() {
        return Err(RoutingError::Value(
            "need nonempty unique request IDs".to_owned(),
        ));
    }
    let mut rng = PyRandom::from_seed_i64(401);
    rng.shuffle(&mut examples);
    let reversed_entries: Vec<_> = catalog.entries.iter().rev().cloned().collect();
    let reverse = SkillCatalog::new(reversed_entries)?;
    let mut planned = Vec::with_capacity(examples.len() * 4);
    for repeat in 0..2 {
        for (index, example) in examples.iter().enumerate() {
            let mut pair = [("original", catalog.clone()), ("reverse", reverse.clone())];
            if (index + repeat) % 2 == 1 {
                pair.swap(0, 1);
            }
            for (arm, pool) in pair {
                planned.push((example.clone(), format!("{arm}{repeat}"), pool));
            }
        }
    }
    Ok(planned)
}

/// Returns the lowercase SHA-256 digest of a prompt string.
pub fn prompt_digest(prompt: &str) -> String {
    sha256_str(prompt)
}

/// Replays an order trace with legacy prompt handling.
pub fn replay(
    dataset: &RoutingDataset,
    catalog: &SkillCatalog,
    rows: &[Value],
) -> Result<OrderReport> {
    replay_with_prompt(dataset, catalog, rows, false)
}

/// Replays an order trace and adds an opt-in surface split.
///
/// The roster only labels the same decisions; scores and denominators are
/// unchanged.
pub fn replay_with_roster(
    dataset: &RoutingDataset,
    catalog: &SkillCatalog,
    rows: &[Value],
    roster: &Roster,
) -> Result<OrderReport> {
    replay_with_prompt_and_roster(dataset, catalog, rows, false, Some(roster))
}

/// Replays an order trace, optionally requiring prompt digests.
pub fn replay_with_prompt(
    dataset: &RoutingDataset,
    catalog: &SkillCatalog,
    rows: &[Value],
    require_prompt: bool,
) -> Result<OrderReport> {
    replay_with_prompt_and_roster(dataset, catalog, rows, require_prompt, None)
}

/// Replays an order trace with optional prompt binding and surface coverage.
pub fn replay_with_prompt_and_roster(
    dataset: &RoutingDataset,
    catalog: &SkillCatalog,
    rows: &[Value],
    require_prompt: bool,
    roster: Option<&Roster>,
) -> Result<OrderReport> {
    let planned = plan(dataset, catalog)?;
    if rows.len() != planned.len() {
        return Err(RoutingError::Value(
            "trace does not match the frozen collection plan".to_owned(),
        ));
    }
    let pin = dataset.digest();
    let mut bound = require_prompt;
    let mut first = true;
    let mut decisions: BTreeMap<String, BTreeMap<String, Decision>> = dataset
        .examples
        .iter()
        .map(|example| (example.id.clone(), BTreeMap::new()))
        .collect();
    let mut hits: BTreeMap<String, usize> = BTreeMap::new();
    let mut unknown_outputs = 0usize;
    for ((example, arm, pool), row) in planned.iter().zip(rows) {
        let same = row.as_object().is_some_and(|object| {
            object.get("id").and_then(Value::as_str) == Some(example.id.as_str())
                && object.get("arm").and_then(Value::as_str) == Some(arm.as_str())
                && object.get("catalog").and_then(Value::as_str) == Some(pool.digest().as_str())
                && object.get("dataset").and_then(Value::as_str) == Some(pin.as_str())
        });
        if !same {
            return Err(RoutingError::Value(
                "trace does not match the frozen collection plan".to_owned(),
            ));
        }
        let Some(object) = row.as_object() else {
            return Err(RoutingError::Value(
                "trace does not match the frozen collection plan".to_owned(),
            ));
        };
        let has_prompt = object.contains_key("prompt_sha");
        if first && !require_prompt {
            bound = has_prompt;
        }
        first = false;
        if has_prompt != bound {
            return Err(RoutingError::Value(
                "missing or inconsistent prompt digests".to_owned(),
            ));
        }
        if bound {
            let expected = prompt_digest(&selection_prompt(&example.query, pool));
            if object.get("prompt_sha").and_then(Value::as_str) != Some(expected.as_str()) {
                return Err(RoutingError::Value(
                    "prompt digest does not match the planned request".to_owned(),
                ));
            }
        }
        let Some(output) = object.get("output").and_then(Value::as_str) else {
            return Err(RoutingError::Value("incomplete prediction".to_owned()));
        };
        if output.trim().is_empty() {
            return Err(RoutingError::Value("incomplete prediction".to_owned()));
        }
        let decision = parse_selection(output, pool);
        if let Some(entry) = decisions.get_mut(&example.id) {
            entry.insert(arm.clone(), decision.clone());
        }
        let hit_entry = hits.entry(arm.clone()).or_insert(0);
        if is_correct(example, &decision) {
            *hit_entry += 1;
        }
        if decision.unknown.is_some() {
            unknown_outputs += 1;
        }
    }
    let model = trace_model(rows)?;
    let summary = summarize_requests(dataset, &decisions)?;
    let surface = match roster {
        Some(roster) => Some(coverage(&dataset.examples, &decisions, roster, catalog)?),
        None => None,
    };
    Ok(OrderReport {
        model,
        prompt_verified: bound,
        requests: decisions.len(),
        correct: hits,
        unknown_outputs,
        stable_order_flips: summary.flip_ids.len(),
        repeat_disagreements: summary.noisy_ids.len(),
        reverse_wins_stable: summary.wins,
        reverse_losses_stable: summary.losses,
        flip_ids: summary.flip_ids,
        noisy_ids: summary.noisy_ids,
        surface,
        raw: BTreeMap::new(),
    }
    .with_raw())
}

/// Per-request order summary.
struct OrderSummary {
    flip_ids: Vec<String>,
    noisy_ids: Vec<String>,
    wins: usize,
    losses: usize,
}

/// Computes stable flips and repeat disagreements for each request.
fn summarize_requests(
    dataset: &RoutingDataset,
    decisions: &BTreeMap<String, BTreeMap<String, Decision>>,
) -> Result<OrderSummary> {
    let mut flip_ids = Vec::new();
    let mut noisy_ids = Vec::new();
    let mut wins = 0usize;
    let mut losses = 0usize;
    for example in &dataset.examples {
        let Some(arms) = decisions.get(&example.id) else {
            continue;
        };
        let (Some(original0), Some(original1), Some(reverse0), Some(reverse1)) = (
            arms.get("original0"),
            arms.get("original1"),
            arms.get("reverse0"),
            arms.get("reverse1"),
        ) else {
            return Err(RoutingError::Value(
                "trace does not match the frozen collection plan".to_owned(),
            ));
        };
        if original0 != original1 || reverse0 != reverse1 {
            noisy_ids.push(example.id.clone());
            continue;
        }
        let all_known = [original0, original1, reverse0, reverse1]
            .iter()
            .all(|decision| decision.unknown.is_none());
        if original0 != reverse0 && all_known {
            flip_ids.push(example.id.clone());
            let original_ok = is_correct(example, original0);
            let reverse_ok = is_correct(example, reverse0);
            if reverse_ok && !original_ok {
                wins += 1;
            } else if original_ok && !reverse_ok {
                losses += 1;
            }
        }
    }
    Ok(OrderSummary {
        flip_ids,
        noisy_ids,
        wins,
        losses,
    })
}

/// Parses JSONL text, rejecting duplicate object keys at any nesting level.
pub fn read_rows<I, S>(lines: I) -> Result<Vec<Value>>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut rows = Vec::new();
    for line in lines {
        if rows.len() >= MAX_ROWS {
            return Err(RoutingError::Value(format!(
                "order trace row count exceeds {MAX_ROWS}"
            )));
        }
        rows.push(parse_unique_line(line.as_ref())?);
    }
    Ok(rows)
}

/// Reads JSONL rows from a file, rejecting duplicate object keys.
pub fn read_rows_from_path(path: &Path) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    read_bounded_lines(
        path,
        MAX_ORDER_FILE_BYTES,
        MAX_LINE_BYTES,
        MAX_ROWS,
        false,
        |_number, line| {
            rows.push(parse_unique_line(line)?);
            Ok(())
        },
    )?;
    Ok(rows)
}

/// Parses JSONL rows from a text block, rejecting duplicate object keys.
pub fn read_rows_text(text: &str) -> Result<Vec<Value>> {
    read_rows(split_lines(text))
}

/// Parses one JSON value while rejecting duplicate object keys.
fn parse_unique_line(line: &str) -> Result<Value> {
    match serde_json::from_str::<UniqueValue>(line) {
        Ok(UniqueValue(value)) => Ok(value),
        Err(error) => {
            let message = error.to_string();
            if message.starts_with("duplicate JSON key") {
                Err(RoutingError::Value("duplicate JSON key".to_owned()))
            } else {
                Err(RoutingError::Json(error))
            }
        }
    }
}

/// JSON value wrapper whose visitor rejects duplicate object keys.
struct UniqueValue(Value);

impl<'de> Deserialize<'de> for UniqueValue {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(UniqueVisitor)
    }
}

/// Visitor that builds JSON values with unique object keys.
struct UniqueVisitor;

impl<'de> Visitor<'de> for UniqueVisitor {
    type Value = UniqueValue;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value with unique object keys")
    }

    fn visit_bool<E>(self, value: bool) -> std::result::Result<Self::Value, E> {
        Ok(UniqueValue(Value::Bool(value)))
    }

    fn visit_i64<E>(self, value: i64) -> std::result::Result<Self::Value, E> {
        Ok(UniqueValue(Value::Number(value.into())))
    }

    fn visit_u64<E>(self, value: u64) -> std::result::Result<Self::Value, E> {
        Ok(UniqueValue(Value::Number(value.into())))
    }

    fn visit_f64<E>(self, value: f64) -> std::result::Result<Self::Value, E> {
        Ok(UniqueValue(
            serde_json::Number::from_f64(value).map_or(Value::Null, Value::Number),
        ))
    }

    fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(UniqueValue(Value::String(value.to_owned())))
    }

    fn visit_string<E>(self, value: String) -> std::result::Result<Self::Value, E> {
        Ok(UniqueValue(Value::String(value)))
    }

    fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(UniqueValue(Value::Null))
    }

    fn visit_seq<A>(self, mut sequence: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut values = Vec::new();
        while let Some(UniqueValue(value)) = sequence.next_element::<UniqueValue>()? {
            values.push(value);
        }
        Ok(UniqueValue(Value::Array(values)))
    }

    fn visit_map<A>(self, mut access: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut object = Map::new();
        while let Some(key) = access.next_key::<String>()? {
            if object.contains_key(&key) {
                return Err(de::Error::custom("duplicate JSON key"));
            }
            let UniqueValue(value) = access.next_value::<UniqueValue>()?;
            object.insert(key, value);
        }
        Ok(UniqueValue(Value::Object(object)))
    }
}
