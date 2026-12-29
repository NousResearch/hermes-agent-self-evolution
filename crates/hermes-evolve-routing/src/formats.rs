//! Fixed public routing ablations across prompt formats.
//!
//! The module holds the deterministic decoding, request planning, and trace
//! scoring helpers. Completion itself is supplied by the caller.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::path::Path;

use hermes_evolve_core::PyRandom;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::catalog::SkillCatalog;
use crate::dataset::RoutingDataset;
use crate::error::{Result, RoutingError};
use crate::evaluate::{is_correct, mcnemar_p_checked, score};
use crate::selectors::{Decision, parse_selection, selection_prompt};
use crate::shortlist::trace_model;
use crate::util::{json_string, normalize_float_exponent};

const FORMAT_ARMS: &[&str] = &["name", "index", "enum"];
const INTENT_ARMS: &[&str] = &["name", "example", "cue"];
const REPLICATE_ARMS: &[&str] = &["name", "cue"];
const JSON_ARMS: &[&str] = &["name", "quoted", "guided"];

/// Study names mapped to their ordered arm lists.
pub const ARMS: &[(&str, &[&str])] = &[
    ("format", FORMAT_ARMS),
    ("intent", INTENT_ARMS),
    ("replicate", REPLICATE_ARMS),
    ("json", JSON_ARMS),
];

/// Shared prompt cue for the intent study arm.
pub const CUE: &str = "Match the intent, even when the request uses synonyms or omits the product name. Choose the most relevant skill. Only answer NONE for unrelated tasks.";

/// Returns the ordered arms for a study, or `None` when the study is unknown.
pub fn study_arms(study: &str) -> Option<&'static [&'static str]> {
    ARMS.iter()
        .find(|(name, _)| *name == study)
        .map(|(_, arms)| *arms)
}

/// One planned format-ablation request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannedRequest {
    /// Example identifier.
    pub id: String,
    /// Study arm name.
    pub arm: String,
    /// Fully rendered prompt text.
    pub prompt: String,
    /// Optional allowed choice list for structured output.
    pub choices: Option<Vec<String>>,
}

/// Metrics recorded for one completed request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompletionRecord {
    /// Recorded identity value, when present.
    pub model: Option<String>,
    /// Raw completion text.
    pub output: String,
    /// Elapsed seconds.
    pub seconds: f64,
    /// Input token count.
    pub input_tokens: u64,
    /// Output token count.
    pub output_tokens: u64,
    /// Prefill duration in nanoseconds.
    pub prefill_ns: u64,
}

/// Decodes one raw arm output into a decision.
pub fn decode(arm: &str, raw: &str, catalog: &SkillCatalog) -> Decision {
    if arm == "index" {
        let stripped = raw.trim();
        if stripped == "0" {
            return Decision::abstain();
        }
        for (position, entry) in catalog.entries.iter().enumerate() {
            if (position + 1).to_string() == stripped {
                return Decision::select(entry.name.clone());
            }
        }
        return Decision::rejection(raw);
    }
    if matches!(arm, "enum" | "quoted" | "guided") {
        let Ok(value) = serde_json::from_str::<Value>(raw) else {
            return Decision::rejection(raw);
        };
        let Some(text) = value.as_str() else {
            return Decision::rejection(raw);
        };
        let allowed = text == "NONE" || catalog.entries.iter().any(|entry| entry.name == text);
        if !allowed {
            return Decision::rejection(raw);
        }
        return parse_selection(text, catalog);
    }
    parse_selection(raw, catalog)
}

/// Renders the numbered listing used by the index arm.
pub fn numbered_listing(catalog: &SkillCatalog) -> String {
    catalog
        .entries
        .iter()
        .enumerate()
        .map(|(position, entry)| format!("{}: {}: {}", position + 1, entry.name, entry.description))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Returns the structured choice list for enum and guided arms.
pub fn choices(catalog: &SkillCatalog) -> Vec<String> {
    let mut values = vec!["NONE".to_owned()];
    values.extend(catalog.entries.iter().map(|entry| entry.name.clone()));
    values
}

/// Returns a catalog with one training example appended to each description.
pub fn augmented_catalog(catalog: &SkillCatalog, train: &RoutingDataset) -> Result<SkillCatalog> {
    let mut examples: BTreeMap<String, String> = BTreeMap::new();
    for example in &train.examples {
        if example.kind == "positive"
            && let Some(expected) = &example.expected
        {
            examples.insert(expected.clone(), example.query.clone());
        }
    }
    let mut descriptions: BTreeMap<String, String> = BTreeMap::new();
    for entry in &catalog.entries {
        let Some(query) = examples.get(&entry.name) else {
            return Err(RoutingError::Value(format!(
                "missing positive example for skill {}",
                crate::util::python_repr(&entry.name)
            )));
        };
        descriptions.insert(
            entry.name.clone(),
            format!("{} Example: {query}", entry.description),
        );
    }
    catalog.with_descriptions(descriptions)
}

/// Plans every prompt and choice list for a set of arms.
pub fn plan_requests(
    catalog: &SkillCatalog,
    data: &RoutingDataset,
    train: &RoutingDataset,
    arms: &[&str],
) -> Result<Vec<PlannedRequest>> {
    let mut prompts = data.examples.clone();
    let mut rng = PyRandom::from_seed_i64(297);
    rng.shuffle(&mut prompts);
    let augmented = augmented_catalog(catalog, train)?;
    let numbered = numbered_listing(catalog);
    let all_choices = choices(catalog);
    let mut planned = Vec::new();
    for &arm in arms {
        for example in &prompts {
            let (prompt, choices) = if arm == "index" {
                (index_prompt(&numbered, &example.query), None)
            } else {
                let pool = if arm == "example" {
                    &augmented
                } else {
                    catalog
                };
                let base = selection_prompt(&example.query, pool);
                let prompt = transform_prompt(arm, &base);
                let choices = if matches!(arm, "enum" | "guided") {
                    Some(all_choices.clone())
                } else {
                    None
                };
                (prompt, choices)
            };
            planned.push(PlannedRequest {
                id: example.id.clone(),
                arm: arm.to_owned(),
                prompt,
                choices,
            });
        }
    }
    Ok(planned)
}

/// Renders the index-arm prompt.
fn index_prompt(numbered: &str, query: &str) -> String {
    format!(
        "Pick the single skill whose description best matches the request, or answer 0 \
         if no skill applies. Reply with the exact skill number only.\n\nSkills:\n{numbered}\n\nRequest: {query}\nSkill:"
    )
}

/// Applies the arm-specific prompt wording transformations.
fn transform_prompt(arm: &str, prompt: &str) -> String {
    if arm == "cue" {
        let rest = prompt
            .split_once("\n\n")
            .map_or("", |(_, remainder)| remainder);
        return format!("{CUE} Reply with the exact skill name only.\n\n{rest}");
    }
    if matches!(arm, "quoted" | "guided") {
        return prompt.replace(
            "Reply with the exact skill name only.",
            "Reply with a JSON string, e.g. \"NONE\" or a double-quoted skill name.",
        );
    }
    prompt.to_owned()
}

/// Writes every planned request by calling a caller-supplied completion closure.
pub fn collect<F>(
    path: &Path,
    arms: &[&str],
    catalog: &SkillCatalog,
    data: &RoutingDataset,
    train: &RoutingDataset,
    mut complete: F,
) -> Result<()>
where
    F: FnMut(&PlannedRequest) -> Result<CompletionRecord>,
{
    let planned = plan_requests(catalog, data, train, arms)?;
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    let mut writer = std::io::BufWriter::new(file);
    for request in &planned {
        let record = complete(request)?;
        let line = completion_line(&request.id, &request.arm, &record)?;
        writeln!(writer, "{line}")?;
    }
    writer.flush()?;
    Ok(())
}

/// Encodes one completed trace row with the reference field names.
fn completion_line(id: &str, arm: &str, record: &CompletionRecord) -> Result<String> {
    if !record.seconds.is_finite() || record.seconds < 0.0 {
        return Err(RoutingError::Value("invalid seconds".to_owned()));
    }
    let model = record
        .model
        .as_deref()
        .map_or_else(|| "null".to_owned(), |text| json_string(text, true));
    let seconds_text = serde_json::to_string(&record.seconds)?;
    let seconds = normalize_float_exponent(&seconds_text);
    Ok(format!(
        "{{\"id\": {}, \"arm\": {}, \"model\": {model}, \"output\": {}, \"seconds\": {seconds}, \"input_tokens\": {}, \"output_tokens\": {}, \"prefill_ns\": {}}}",
        json_string(id, true),
        json_string(arm, true),
        json_string(&record.output, true),
        record.input_tokens,
        record.output_tokens,
        record.prefill_ns,
    ))
}

/// Extracts the pair of identifier fields from one trace row.
fn row_pair(row: &Value) -> Option<(String, String)> {
    let id = row.get("id")?.as_str()?.to_owned();
    let arm = row.get("arm")?.as_str()?.to_owned();
    Some((id, arm))
}

/// Validates trace rows against the arms and dataset.
fn trace_index<'a>(
    arms: &[&str],
    data: &RoutingDataset,
    rows: &'a [Value],
) -> Result<BTreeMap<(String, String), &'a Value>> {
    let mut index = BTreeMap::new();
    for row in rows {
        let Some((id, arm)) = row_pair(row) else {
            return Err(RoutingError::Value(
                "duplicate, missing or extra predictions".to_owned(),
            ));
        };
        index.insert((arm, id), row);
    }
    let mut expected = BTreeSet::new();
    for arm in arms {
        for example in &data.examples {
            expected.insert(((*arm).to_owned(), example.id.clone()));
        }
    }
    if index.len() != rows.len() || index.len() != expected.len() {
        return Err(RoutingError::Value(
            "duplicate, missing or extra predictions".to_owned(),
        ));
    }
    for (arm, id) in &expected {
        if !index.contains_key(&(arm.clone(), id.clone())) {
            return Err(RoutingError::Value(
                "duplicate, missing or extra predictions".to_owned(),
            ));
        }
    }
    for row in rows {
        let complete = row
            .get("output")
            .and_then(Value::as_str)
            .is_some_and(|output| !output.trim().is_empty());
        if !complete {
            return Err(RoutingError::Value("incomplete prediction".to_owned()));
        }
    }
    Ok(index)
}

/// Reads a required exact non-negative integer from a trace row.
fn non_negative_integer(row: &Value, key: &str) -> Result<u64> {
    let Some(value) = row.get(key) else {
        return Err(RoutingError::Value(format!("invalid {key}")));
    };
    let Some(number) = value.as_number() else {
        return Err(RoutingError::Value(format!("invalid {key}")));
    };
    if let Some(unsigned) = number.as_u64() {
        return Ok(unsigned);
    }
    if let Some(signed) = number.as_i64()
        && let Ok(unsigned) = u64::try_from(signed)
    {
        return Ok(unsigned);
    }
    Err(RoutingError::Value(format!("invalid {key}")))
}

/// Validates optional timing and duration metrics on a trace row.
fn validate_timing(row: &Value) -> Result<()> {
    if row.get("prefill_ns").is_some() {
        let _ = non_negative_integer(row, "prefill_ns")?;
    }
    if let Some(value) = row.get("seconds") {
        let Some(seconds) = value.as_f64() else {
            return Err(RoutingError::Value("invalid seconds".to_owned()));
        };
        if !seconds.is_finite() || seconds < 0.0 {
            return Err(RoutingError::Value("invalid seconds".to_owned()));
        }
    }
    Ok(())
}

/// Adds one non-negative counter to a running total, rejecting overflow.
fn checked_metric_sum(total: u64, value: u64, key: &str) -> Result<u64> {
    total
        .checked_add(value)
        .ok_or_else(|| RoutingError::Value(format!("{key} overflow")))
}

/// Builds the report entry for one arm.
fn arm_entry(
    arm: &str,
    catalog: &SkillCatalog,
    data: &RoutingDataset,
    index: &BTreeMap<(String, String), &Value>,
    model: Option<&str>,
    base: &mut Option<Vec<bool>>,
) -> Result<Value> {
    let mut predictions = Vec::with_capacity(data.examples.len());
    let mut observations = Vec::with_capacity(data.examples.len());
    for example in &data.examples {
        let Some(row) = index.get(&(arm.to_owned(), example.id.clone())) else {
            return Err(RoutingError::Value(
                "duplicate, missing or extra predictions".to_owned(),
            ));
        };
        let Some(output) = row.get("output").and_then(Value::as_str) else {
            return Err(RoutingError::Value("incomplete prediction".to_owned()));
        };
        predictions.push(decode(arm, output, catalog));
        observations.push(*row);
    }
    let metrics = score(data, catalog, &predictions)?;
    let correct: Vec<bool> = data
        .examples
        .iter()
        .zip(&predictions)
        .map(|(example, decision)| is_correct(example, decision))
        .collect();
    if arm == "name" {
        *base = Some(correct.clone());
    }
    let Some(baseline) = base.as_ref() else {
        return Err(RoutingError::Value(
            "baseline arm must precede compared arms".to_owned(),
        ));
    };
    let mut wins = 0usize;
    let mut losses = 0usize;
    for (old, new) in baseline.iter().zip(&correct) {
        if !*old && *new {
            wins += 1;
        } else if *old && !*new {
            losses += 1;
        }
    }
    let mut input_tokens = 0u64;
    let mut output_tokens = 0u64;
    for row in observations {
        validate_timing(row)?;
        let input = non_negative_integer(row, "input_tokens")?;
        let output_count = non_negative_integer(row, "output_tokens")?;
        input_tokens = checked_metric_sum(input_tokens, input, "input_tokens")?;
        output_tokens = checked_metric_sum(output_tokens, output_count, "output_tokens")?;
    }
    let p_value = mcnemar_p_checked(
        u64::try_from(wins).unwrap_or(u64::MAX),
        u64::try_from(losses).unwrap_or(u64::MAX),
    )?;
    Ok(json!({
        "model": model,
        "correct": correct.iter().filter(|value| **value).count(),
        "n": correct.len(),
        "wins": wins,
        "losses": losses,
        "p": p_value,
        "false_load": metrics.false_load_rate,
        "unknown": metrics.unknown_rate,
        "per_kind": metrics.per_kind,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }))
}

/// Scores a trace file for a set of arms, reproducing the reference report.
pub fn summarize_trace(
    arms: &[&str],
    catalog: &SkillCatalog,
    data: &RoutingDataset,
    rows: &[Value],
) -> Result<Value> {
    let index = trace_index(arms, data, rows)?;
    let model = trace_model(rows)?;
    let mut report = Map::new();
    let mut base: Option<Vec<bool>> = None;
    for &arm in arms {
        let entry = arm_entry(arm, catalog, data, &index, model.as_deref(), &mut base)?;
        report.insert(arm.to_owned(), entry);
    }
    Ok(Value::Object(report))
}
