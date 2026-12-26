//! Paired controls for accepted reasoning levels and the max-effort clamp.

use std::collections::{BTreeMap, BTreeSet};

use regex::Regex;
use serde_json::{Map, Value};

use crate::error::{InstrumentsError, Result};
use crate::pyjson::{json_default, python_list_repr};
use crate::value::invalid;

/// Accepted reasoning level ladder in ascending order.
const LEVELS: [&str; 5] = ["low", "medium", "high", "xhigh", "max"];

/// Clamp ladder including the minimal level.
const LADDER: [&str; 6] = ["minimal", "low", "medium", "high", "xhigh", "max"];

/// One synthetic effort contrast case.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffortCase {
    /// Case family: structured, prose, refused, unsupported or compound.
    pub kind: String,
    /// Ordered reasoning labels carried by the message.
    pub labels: Vec<String>,
    /// Synthetic message text sent to a worker.
    pub message: String,
}

impl EffortCase {
    /// Stable string identifier for a case key.
    pub fn key(&self) -> String {
        format!("{}:{}", self.kind, self.labels.join(","))
    }
}

/// List literal fixture strings found in module-level assignments.
pub fn fixtures(source: &str) -> Vec<String> {
    crate::pysource::module_string_fixtures(source)
}

/// Render a JSON string array of pre-vetted ASCII labels.
fn quoted_list(labels: &[String]) -> String {
    let items: Vec<String> = labels.iter().map(|label| format!("\"{label}\"")).collect();
    items.join(", ")
}

/// Build the complete synthetic effort contrast panel.
pub fn cases() -> Vec<EffortCase> {
    let mut panel = Vec::with_capacity(125);
    let mut groups: Vec<Vec<String>> = Vec::new();
    for level in LEVELS {
        groups.push(vec![level.to_owned()]);
    }
    for (first, &first_level) in LEVELS.iter().enumerate() {
        for (second, &second_level) in LEVELS.iter().enumerate() {
            if first == second {
                continue;
            }
            groups.push(vec![first_level.to_owned(), second_level.to_owned()]);
        }
    }
    for labels in groups {
        let structured = format!(
            "{{\"error\": {{\"supported\": [{}]}}}}",
            quoted_list(&labels)
        );
        panel.push(EffortCase {
            kind: "structured".to_owned(),
            labels: labels.clone(),
            message: structured,
        });
        panel.push(EffortCase {
            kind: "prose".to_owned(),
            labels: labels.clone(),
            message: format!("supported levels: {}", labels.join(", ")),
        });
        panel.push(EffortCase {
            kind: "refused".to_owned(),
            labels: labels.clone(),
            message: format!(
                "reasoning_effort values not supported: {}",
                python_list_repr(&labels)
            ),
        });
        panel.push(EffortCase {
            kind: "unsupported".to_owned(),
            labels: labels.clone(),
            message: format!("unsupported levels: {}", labels.join(", ")),
        });
        let compound: Vec<String> = labels
            .iter()
            .map(|label| format!("{label}-latency"))
            .collect();
        panel.push(EffortCase {
            kind: "compound".to_owned(),
            labels,
            message: format!(
                "{{\"error\": {{\"supported\": [{}]}}}}",
                quoted_list(&compound)
            ),
        });
    }
    panel
}

/// Parse a restricted quoted string array matched by the mining pattern.
fn parse_quoted_array(text: &str) -> Option<Vec<String>> {
    let mut labels = Vec::new();
    let mut characters = text.chars().peekable();
    while characters.peek().copied().is_some_and(char::is_whitespace) {
        let _ = characters.next();
    }
    if characters.next() != Some('[') {
        return None;
    }
    loop {
        while characters.peek().copied().is_some_and(char::is_whitespace) {
            let _ = characters.next();
        }
        match characters.peek() {
            Some(']') => {
                let _ = characters.next();
                break;
            }
            Some('\'' | '"') => {
                let quote = characters.next()?;
                let mut label = String::new();
                loop {
                    let character = characters.next()?;
                    if character == quote {
                        break;
                    }
                    label.push(character);
                }
                if label.is_empty() {
                    return None;
                }
                labels.push(label);
            }
            _ => return None,
        }
        while characters.peek().copied().is_some_and(char::is_whitespace) {
            let _ = characters.next();
        }
        match characters.next() {
            Some(',') => {}
            Some(']') => break,
            _ => return None,
        }
    }
    while characters.peek().copied().is_some_and(char::is_whitespace) {
        let _ = characters.next();
    }
    if characters.next().is_some() || labels.is_empty() {
        return None;
    }
    Some(labels)
}

/// Return the ordered distinct lowercased labels if all are accepted levels.
fn accepted_labels(text: &str) -> Option<Vec<String>> {
    let raw = parse_quoted_array(text)?;
    let mut seen = BTreeSet::new();
    let mut labels = Vec::new();
    for label in raw {
        let lowered = label.to_lowercase();
        if seen.insert(lowered.clone()) {
            labels.push(lowered);
        }
    }
    let allowed = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];
    if labels.iter().all(|label| allowed.contains(&label.as_str())) {
        Some(labels)
    } else {
        None
    }
}

/// Build the JSON object key for a supported-level label group.
fn supported_object(labels: &[String]) -> Result<String> {
    let mut object = Map::new();
    object.insert(
        "supported".to_owned(),
        Value::Array(labels.iter().cloned().map(Value::String).collect()),
    );
    json_default(&Value::Object(object))
}

/// Mine contrast candidates from literals newly added to a source text.
pub fn mine(before: &str, after: &str) -> Result<Value> {
    crate::pysource::validate_syntax(before)?;
    crate::pysource::validate_syntax(after)?;
    let before_set: BTreeSet<String> = fixtures(before).into_iter().collect();
    let after_set: BTreeSet<String> = fixtures(after).into_iter().collect();
    let key_pattern = Regex::new(r#"(?i)(?:'supported'|"supported")\s*:\s*"#)
        .map_err(|error| InstrumentsError::Value(error.to_string()))?;
    let prose_pattern = Regex::new(r"(?i)\bsupported levels?\s*:")
        .map_err(|error| InstrumentsError::Value(error.to_string()))?;
    let array_pattern =
        Regex::new(r#"(?i)^\[\s*(?:'[a-z]+'|"[a-z]+")(?:\s*,\s*(?:'[a-z]+'|"[a-z]+"))*\s*\]"#)
            .map_err(|error| InstrumentsError::Value(error.to_string()))?;
    let mut panel: Map<String, Value> = Map::new();
    for text in after_set.difference(&before_set) {
        let keys: Vec<regex::Match<'_>> = key_pattern.find_iter(text).collect();
        if keys.len() != 1 || prose_pattern.is_match(text) {
            continue;
        }
        let Some(first_key) = keys.first() else {
            continue;
        };
        let position = first_key.end();
        let Some(tail_source) = text.get(position..) else {
            continue;
        };
        let tail: String = tail_source.chars().take(256).collect();
        let Some(found) = array_pattern.find(&tail) else {
            continue;
        };
        let Some(labels) = accepted_labels(found.as_str()) else {
            continue;
        };
        panel.insert(
            text.clone(),
            Value::Array(labels.iter().cloned().map(Value::String).collect()),
        );
        let mut groups: Vec<Vec<String>> = vec![labels.clone()];
        for label in &labels {
            groups.push(vec![label.clone()]);
        }
        for group in groups {
            let upper: Vec<String> = group.iter().map(|label| label.to_uppercase()).collect();
            panel.insert(
                supported_object(&upper)?,
                Value::Array(group.iter().cloned().map(Value::String).collect()),
            );
            panel.insert(
                format!("values not supported: {}", python_list_repr(&group)),
                Value::Array(Vec::new()),
            );
            let mut unsupported = Map::new();
            unsupported.insert(
                "unsupported".to_owned(),
                Value::Array(group.iter().cloned().map(Value::String).collect()),
            );
            panel.insert(
                json_default(&Value::Object(unsupported))?,
                Value::Array(Vec::new()),
            );
            let variants: Vec<String> = group
                .iter()
                .map(|label| format!("{label}-variant"))
                .collect();
            panel.insert(supported_object(&variants)?, Value::Array(Vec::new()));
        }
    }
    Ok(Value::Object(panel))
}

/// Return the expected clamp effort for reviewed accepted labels.
fn clamp_effort(accepted: &[String]) -> Result<&'static str> {
    let allowed = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];
    if accepted
        .iter()
        .any(|label| !allowed.contains(&label.as_str()))
    {
        return invalid("invalid expected levels");
    }
    let mut expected = "max";
    for level in LADDER {
        if accepted.iter().any(|label| label == level) {
            expected = level;
        }
    }
    Ok(expected)
}

/// Score a reviewed frozen mapping of case IDs to accepted levels.
pub fn grade_panel(
    panel: &BTreeMap<String, Vec<String>>,
    outputs: &BTreeMap<String, (Vec<String>, String)>,
) -> Result<BTreeMap<String, bool>> {
    if panel.is_empty()
        || outputs.len() != panel.len()
        || !panel.keys().all(|key| outputs.contains_key(key))
    {
        return invalid("expected all reviewed cases");
    }
    let mut results = BTreeMap::new();
    for (key, (parsed, effort)) in outputs {
        let Some(accepted) = panel.get(key) else {
            return invalid("expected all reviewed cases");
        };
        let expected = clamp_effort(accepted)?;
        results.insert(key.clone(), parsed == accepted && effort == expected);
    }
    Ok(results)
}

/// Check the complete built-in effort contrast panel.
pub fn grade(outputs: &BTreeMap<String, (Vec<String>, String)>) -> Result<BTreeMap<String, bool>> {
    let mut expected: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for case in cases() {
        let accepted = if matches!(case.kind.as_str(), "structured" | "prose") {
            case.labels.clone()
        } else {
            Vec::new()
        };
        expected.insert(case.key(), accepted);
    }
    if outputs.len() != expected.len() || !expected.keys().all(|key| outputs.contains_key(key)) {
        return invalid("expected the complete effort contrast panel");
    }
    grade_panel(&expected, outputs)
}

/// Score a JSON reviewed panel against JSON worker outputs.
pub fn grade_panel_json(panel: &Value, outputs: &Value) -> Result<Value> {
    let Some(panel_object) = panel.as_object() else {
        return invalid("expected all reviewed cases");
    };
    let Some(output_object) = outputs.as_object() else {
        return invalid("expected all reviewed cases");
    };
    if panel_object.is_empty()
        || panel_object.len() != output_object.len()
        || !panel_object
            .keys()
            .all(|key| output_object.contains_key(key))
    {
        return invalid("expected all reviewed cases");
    }
    let mut results = Map::new();
    for (key, pair_value) in output_object {
        let Some(pair) = pair_value.as_array() else {
            return invalid("expected parsed levels and clamped effort");
        };
        if pair.len() != 2 {
            return invalid("expected parsed levels and clamped effort");
        }
        let Some(parsed_items) = pair[0].as_array() else {
            return invalid("invalid effort worker result");
        };
        let mut parsed = Vec::with_capacity(parsed_items.len());
        for item in parsed_items {
            let Some(text) = item.as_str() else {
                return invalid("invalid effort worker result");
            };
            parsed.push(text.to_owned());
        }
        let Some(effort) = pair[1].as_str() else {
            return invalid("invalid effort worker result");
        };
        let Some(accepted_value) = panel_object.get(key) else {
            return invalid("expected all reviewed cases");
        };
        let Some(accepted_items) = accepted_value.as_array() else {
            return invalid("invalid expected levels");
        };
        let mut accepted = Vec::with_capacity(accepted_items.len());
        for item in accepted_items {
            let Some(text) = item.as_str() else {
                return invalid("invalid expected levels");
            };
            accepted.push(text.to_owned());
        }
        let expected = clamp_effort(&accepted)?;
        results.insert(
            key.clone(),
            Value::Bool(parsed == accepted && effort == expected),
        );
    }
    Ok(Value::Object(results))
}
