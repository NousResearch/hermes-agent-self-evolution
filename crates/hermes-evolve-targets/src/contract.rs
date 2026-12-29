//! Objective decision contracts for tool-description and prompt-section suites.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::Path;

use hermes_evolve_core::pyrand::PyRandom;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{Result, TargetsError};
use crate::fsutil;
use crate::util::{
    parse_py_float, parse_py_int, py_value_repr, py_value_str, python_repr, trim_py,
};

/// Maximum accepted suite file size in bytes.
pub const MAX_SUITE_BYTES: u64 = 16 * 1024 * 1024;

/// Target kinds accepted by the suite contract.
pub const KINDS: [&str; 2] = ["tool_description", "prompt_section"];

/// Default character ceiling for an evolved target text.
pub const DEFAULT_MAX_CHARS: i64 = 600;
/// Default allowed growth over the baseline text.
pub const DEFAULT_MAX_GROWTH: f64 = 1.0;
/// Default training split ratio.
pub const DEFAULT_TRAIN_RATIO: f64 = 0.5;
/// Default validation split ratio.
pub const DEFAULT_VAL_RATIO: f64 = 0.25;

/// Lowercase `text`, keep Unicode word runs, and join them with single spaces.
pub fn normalize_request(text: &str) -> String {
    let lowered: String = text.to_lowercase();
    let lowered_for_scan = lowered.as_str();
    let mut words: Vec<&str> = Vec::new();
    let mut start: Option<usize> = None;
    for (index, character) in lowered_for_scan.char_indices() {
        let is_word = character.is_alphanumeric() || character == '_';
        if is_word {
            if start.is_none() {
                start = Some(index);
            }
        } else if let Some(begin) = start.take() {
            words.push(&lowered_for_scan[begin..index]);
        }
    }
    if let Some(begin) = start {
        words.push(&lowered_for_scan[begin..]);
    }
    words.join(" ")
}

/// One request with its single gold label.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionExample {
    /// Stable example identifier.
    pub id: String,
    /// Request text presented to the policy.
    pub request: String,
    /// Label the policy must choose.
    pub gold: String,
    /// Optional group identity; empty means the example is its own group.
    #[serde(default)]
    pub group: String,
    /// Optional condition name within a declared multi-variant scenario.
    #[serde(default)]
    pub variant: String,
}

impl DecisionExample {
    /// Return the explicit group or a stable identifier-derived key.
    pub fn group_key(&self) -> String {
        if self.group.is_empty() {
            format!("__id_{}", self.id)
        } else {
            self.group.clone()
        }
    }
}

/// The one text component that may change.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Target {
    /// Either `tool_description` or `prompt_section`.
    pub kind: String,
    /// Human-readable component name.
    pub name: String,
    /// Label whose card is the target text.
    pub label: String,
    /// Frozen baseline text.
    pub text: String,
    /// Absolute character ceiling.
    pub max_chars: i64,
    /// Allowed growth over the baseline, as a fraction of its length.
    pub max_growth: f64,
    /// Literal phrases that must still appear in a candidate.
    pub protected: Vec<String>,
}

impl Default for Target {
    fn default() -> Self {
        Self {
            kind: String::new(),
            name: String::new(),
            label: String::new(),
            text: String::new(),
            max_chars: DEFAULT_MAX_CHARS,
            max_growth: DEFAULT_MAX_GROWTH,
            protected: Vec::new(),
        }
    }
}

/// A frozen decision suite.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Suite {
    /// Target component contract.
    pub target: Target,
    /// Frozen card text keyed by label.
    pub cards: BTreeMap<String, String>,
    /// Fixed handwritten competitors keyed by name.
    pub alternatives: BTreeMap<String, String>,
    /// Alternative names in declaration order, used for contender tie breaks.
    #[serde(skip)]
    pub alternative_order: Vec<String>,
    /// Requests with one gold label each.
    pub examples: Vec<DecisionExample>,
    /// Seed for the group-aware split.
    #[serde(default)]
    pub seed: i64,
    /// Training split ratio.
    #[serde(default = "default_train_ratio")]
    pub train_ratio: f64,
    /// Validation split ratio.
    #[serde(default = "default_val_ratio")]
    pub val_ratio: f64,
    /// Conditions every scenario must cover, one row each.
    #[serde(default)]
    pub required_variants: Option<Vec<String>>,
}

impl PartialEq for Suite {
    fn eq(&self, other: &Self) -> bool {
        self.target == other.target
            && self.cards == other.cards
            && self.alternatives == other.alternatives
            && self.examples == other.examples
            && self.seed == other.seed
            && self.train_ratio.partial_cmp(&other.train_ratio) == Some(Ordering::Equal)
            && self.val_ratio.partial_cmp(&other.val_ratio) == Some(Ordering::Equal)
            && self.required_variants == other.required_variants
    }
}

fn default_train_ratio() -> f64 {
    DEFAULT_TRAIN_RATIO
}

fn default_val_ratio() -> f64 {
    DEFAULT_VAL_RATIO
}

impl Suite {
    /// Return every declared label in sorted order.
    pub fn labels(&self) -> Vec<String> {
        self.cards.keys().cloned().collect()
    }

    /// Return a copy of the cards with the target label replaced by `text`.
    pub fn cards_with(&self, text: &str) -> BTreeMap<String, String> {
        let mut cards = self.cards.clone();
        cards.insert(self.target.label.clone(), text.to_owned());
        cards
    }

    /// Return alternatives in declaration order, followed by map-only entries
    /// in sorted order.
    pub fn alternative_entries(&self) -> Vec<(&str, &str)> {
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        let mut entries = Vec::with_capacity(self.alternatives.len());
        for name in &self.alternative_order {
            if let Some(text) = self.alternatives.get(name)
                && seen.insert(name.as_str())
            {
                entries.push((name.as_str(), text.as_str()));
            }
        }
        for (name, text) in &self.alternatives {
            if seen.insert(name.as_str()) {
                entries.push((name.as_str(), text.as_str()));
            }
        }
        entries
    }
}

/// Deterministic train, validation, and test partitions.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Splits {
    /// Training examples.
    pub train: Vec<DecisionExample>,
    /// Validation examples.
    pub val: Vec<DecisionExample>,
    /// Held-out test examples.
    pub test: Vec<DecisionExample>,
}

fn malformed_missing(key: &str) -> TargetsError {
    TargetsError::Contract(format!("malformed suite: missing {}", python_repr(key)))
}

fn required<'a>(object: &'a Map<String, Value>, key: &str) -> Result<&'a Value> {
    object.get(key).ok_or_else(|| malformed_missing(key))
}

fn required_text(object: &Map<String, Value>, key: &str) -> Result<String> {
    match required(object, key)? {
        Value::String(text) => Ok(text.clone()),
        _ => Err(TargetsError::Contract(format!(
            "malformed suite: {} must be a string",
            python_repr(key)
        ))),
    }
}

#[allow(clippy::cast_possible_truncation)]
fn coerce_int(value: &Value) -> Result<i64> {
    match value {
        Value::Bool(flag) => Ok(i64::from(*flag)),
        Value::Number(number) => {
            if let Some(signed) = number.as_i64() {
                Ok(signed)
            } else if let Some(unsigned) = number.as_u64() {
                i64::try_from(unsigned).map_err(|_| malformed_missing("int"))
            } else if let Some(float) = number.as_f64() {
                if float.is_finite() {
                    Ok(float.trunc() as i64)
                } else {
                    Err(malformed_missing("int"))
                }
            } else {
                Err(malformed_missing("int"))
            }
        }
        Value::String(text) => parse_py_int(text)
            .ok_or_else(|| TargetsError::Contract("invalid int literal".to_owned())),
        _ => Err(malformed_missing("int")),
    }
}

fn coerce_float(value: &Value) -> Result<f64> {
    match value {
        Value::Bool(flag) => Ok(if *flag { 1.0 } else { 0.0 }),
        Value::Number(number) => number.as_f64().ok_or_else(|| malformed_missing("float")),
        Value::String(text) => parse_py_float(text)
            .ok_or_else(|| TargetsError::Contract("invalid float literal".to_owned())),
        _ => Err(malformed_missing("float")),
    }
}

fn coerce_protected(value: &Value) -> Result<Vec<String>> {
    let items: Vec<Value> = match value {
        Value::Array(items) => items.clone(),
        Value::String(text) => vec![Value::String(text.clone())],
        Value::Object(map) => map.keys().map(|key| Value::String(key.clone())).collect(),
        _ => return Err(malformed_missing("protected")),
    };
    let mut protected = Vec::with_capacity(items.len());
    for item in items {
        if let Value::String(text) = &item {
            protected.push(text.clone());
        } else {
            return Err(TargetsError::Contract(format!(
                "protected pattern {} does not match the baseline",
                py_value_repr(&item)
            )));
        }
    }
    Ok(protected)
}

fn parse_target(value: &Value) -> Result<Target> {
    let target = value
        .as_object()
        .ok_or_else(|| malformed_missing("target"))?;
    let kind = required_text(target, "kind")?;
    let name = required_text(target, "name")?;
    let label = required_text(target, "label")?;
    let text = required_text(target, "text")?;
    let max_chars = match target.get("max_chars") {
        Some(raw) => coerce_int(raw)?,
        None => DEFAULT_MAX_CHARS,
    };
    let max_growth = match target.get("max_growth") {
        Some(raw) => coerce_float(raw)?,
        None => DEFAULT_MAX_GROWTH,
    };
    let protected = match target.get("protected") {
        Some(raw) => coerce_protected(raw)?,
        None => Vec::new(),
    };
    Ok(Target {
        kind,
        name,
        label,
        text,
        max_chars,
        max_growth,
        protected,
    })
}

fn parse_examples(
    root: &Map<String, Value>,
    strict_variant_names: bool,
) -> Result<Vec<DecisionExample>> {
    let raw_examples = required(root, "examples")?;
    let entries = raw_examples
        .as_array()
        .ok_or_else(|| malformed_missing("examples"))?;
    let mut examples = Vec::with_capacity(entries.len());
    for entry in entries {
        let object = entry
            .as_object()
            .ok_or_else(|| malformed_missing("examples"))?;
        let id = py_value_str(required(object, "id")?);
        let request = py_value_str(required(object, "request")?);
        let gold = py_value_str(required(object, "gold")?);
        if strict_variant_names {
            for key in ["group", "variant"] {
                if object.get(key).is_some_and(|value| !value.is_string()) {
                    return Err(TargetsError::Contract(
                        "group and variant must be strings".to_owned(),
                    ));
                }
            }
            let group = object
                .get("group")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let variant = object
                .get("variant")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            examples.push(DecisionExample {
                id,
                request,
                gold,
                group,
                variant,
            });
        } else {
            let group = object.get("group").map_or_else(String::new, py_value_str);
            let variant = object.get("variant").map_or_else(String::new, py_value_str);
            examples.push(DecisionExample {
                id,
                request,
                gold,
                group,
                variant,
            });
        }
    }
    Ok(examples)
}

fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|number| number != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(items) => !items.is_empty(),
    }
}

fn parse_required_variants(root: &Map<String, Value>) -> Option<Vec<String>> {
    let raw = root.get("required_variants")?;
    if !py_truthy(raw) {
        return Some(Vec::new());
    }
    let Some(items) = raw.as_array() else {
        return Some(Vec::new());
    };
    let mut names = Vec::with_capacity(items.len());
    for item in items {
        let Some(name) = item.as_str() else {
            return Some(Vec::new());
        };
        names.push(name.to_owned());
    }
    Some(names)
}

fn parse_string_map(value: &Value, name: &str) -> Result<BTreeMap<String, String>> {
    let object = value.as_object().ok_or_else(|| {
        TargetsError::Contract(format!("malformed suite: {name} must be an object"))
    })?;
    let mut output = BTreeMap::new();
    for (key, item) in object {
        output.insert(key.clone(), py_value_str(item));
    }
    Ok(output)
}

fn parse_string_map_ordered(
    value: &Value,
    name: &str,
) -> Result<(BTreeMap<String, String>, Vec<String>)> {
    let object = value.as_object().ok_or_else(|| {
        TargetsError::Contract(format!("malformed suite: {name} must be an object"))
    })?;
    let mut output = BTreeMap::new();
    let mut order = Vec::with_capacity(object.len());
    for (key, item) in object {
        order.push(key.clone());
        output.insert(key.clone(), py_value_str(item));
    }
    Ok((output, order))
}

/// Parse and validate one decoded suite document.
pub fn parse_suite(raw: &Value) -> Result<Suite> {
    let root = raw.as_object().ok_or_else(|| malformed_missing("target"))?;
    let target = parse_target(required(root, "target")?)?;
    let cards = parse_string_map(required(root, "labels")?, "labels")?;
    let required_declared = root.contains_key("required_variants");
    let examples = parse_examples(root, required_declared)?;
    let required_variants = parse_required_variants(root);
    let (alternatives, alternative_order) = match root.get("alternatives") {
        Some(value) => parse_string_map_ordered(value, "alternatives")?,
        None => (BTreeMap::new(), Vec::new()),
    };
    let mut seed = 0_i64;
    let mut train_ratio = DEFAULT_TRAIN_RATIO;
    let mut val_ratio = DEFAULT_VAL_RATIO;
    if let Some(split_value) = root.get("split") {
        let split = split_value.as_object().ok_or_else(|| {
            TargetsError::Contract("malformed suite: split must be an object".to_owned())
        })?;
        if let Some(raw) = split.get("seed") {
            seed = coerce_int(raw)?;
        }
        if let Some(raw) = split.get("train") {
            train_ratio = coerce_float(raw)?;
        }
        if let Some(raw) = split.get("val") {
            val_ratio = coerce_float(raw)?;
        }
    }
    let suite = Suite {
        target,
        cards,
        alternatives,
        alternative_order,
        examples,
        seed,
        train_ratio,
        val_ratio,
        required_variants,
    };
    validate_suite(&suite)?;
    Ok(suite)
}

fn suite_too_large(path: &Path) -> TargetsError {
    TargetsError::Contract(format!(
        "{} exceeds maximum suite size of {MAX_SUITE_BYTES} bytes",
        path.display()
    ))
}

fn read_suite_text(path: &Path) -> Result<String> {
    let file = fsutil::open_regular_file(path)?;
    let metadata = file.metadata()?;
    if metadata.len() > MAX_SUITE_BYTES {
        return Err(suite_too_large(path));
    }
    let mut limited = file.take(MAX_SUITE_BYTES + 1);
    let mut bytes = Vec::new();
    limited.read_to_end(&mut bytes)?;
    let cap = usize::try_from(MAX_SUITE_BYTES).unwrap_or(usize::MAX);
    if bytes.len() > cap {
        return Err(suite_too_large(path));
    }
    String::from_utf8(bytes).map_err(|error| {
        TargetsError::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, error))
    })
}

/// Read, parse, and validate a suite JSON file.
pub fn load_suite(path: impl AsRef<Path>) -> Result<Suite> {
    let path = path.as_ref();
    let text = read_suite_text(path)?;
    let raw: Value = serde_json::from_str(&text)?;
    parse_suite(&raw)
}

/// Require exactly one distinguishable row per declared variant in every scenario.
pub fn validate_variants(required: Option<&[String]>, examples: &[DecisionExample]) -> Result<()> {
    let Some(required) = required else {
        return Ok(());
    };
    let names_valid = required.len() >= 2
        && required.iter().all(|name| !trim_py(name).is_empty())
        && required.iter().collect::<BTreeSet<_>>().len() == required.len();
    if !names_valid {
        return Err(TargetsError::Contract(
            "required_variants must list at least two distinct nonempty names".to_owned(),
        ));
    }
    let declared: BTreeSet<&str> = required.iter().map(String::as_str).collect();
    let mut scenarios: BTreeMap<&str, Vec<&DecisionExample>> = BTreeMap::new();
    for example in examples {
        if trim_py(&example.group).is_empty() {
            return Err(TargetsError::Contract(format!(
                "example {}: required_variants needs an explicit group",
                example.id
            )));
        }
        if !declared.contains(example.variant.as_str()) {
            return Err(TargetsError::Contract(format!(
                "example {}: missing or unknown variant {}",
                example.id,
                python_repr(&example.variant)
            )));
        }
        scenarios
            .entry(example.group.as_str())
            .or_default()
            .push(example);
    }
    for (group, rows) in scenarios {
        let seen: BTreeSet<&str> = rows
            .iter()
            .map(|example| example.variant.as_str())
            .collect();
        if seen.len() != rows.len() {
            return Err(TargetsError::Contract(format!(
                "group {}: repeated variant",
                python_repr(group)
            )));
        }
        let missing: Vec<&str> = required
            .iter()
            .map(String::as_str)
            .filter(|variant| !seen.contains(variant))
            .collect();
        if !missing.is_empty() {
            let rendered = missing
                .iter()
                .map(|variant| python_repr(variant))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(TargetsError::Contract(format!(
                "group {}: missing variants [{rendered}]",
                python_repr(group)
            )));
        }
        let unique_requests: BTreeSet<&str> = rows
            .iter()
            .map(|example| example.request.as_str())
            .collect();
        if unique_requests.len() != rows.len() {
            return Err(TargetsError::Contract(format!(
                "group {}: variants have identical requests",
                python_repr(group)
            )));
        }
    }
    Ok(())
}

/// Whether every row of each scenario is correct; lengths must match exactly.
pub fn complete_scenarios(
    examples: &[DecisionExample],
    scores: &[f64],
) -> Result<BTreeMap<String, bool>> {
    if examples.len() != scores.len() {
        let message = if scores.len() < examples.len() {
            "zip() argument 2 is shorter than argument 1"
        } else {
            "zip() argument 2 is longer than argument 1"
        };
        return Err(TargetsError::Contract(message.to_owned()));
    }
    let mut complete: BTreeMap<String, bool> = BTreeMap::new();
    for (example, score) in examples.iter().zip(scores) {
        let done = complete.entry(example.group.clone()).or_insert(true);
        *done = *done && score.to_bits() == 1.0_f64.to_bits();
    }
    Ok(complete)
}

fn example_identity(example: &DecisionExample) -> (&str, &str, &str, &str, &str) {
    (
        example.id.as_str(),
        example.request.as_str(),
        example.gold.as_str(),
        example.group.as_str(),
        example.variant.as_str(),
    )
}

/// Compare two example sequences as multisets, including every field.
pub fn same_example_multiset<'a>(
    left: &'a [DecisionExample],
    right: &'a [DecisionExample],
) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut counts: BTreeMap<(&str, &str, &str, &str, &str), isize> = BTreeMap::new();
    for example in left {
        *counts.entry(example_identity(example)).or_insert(0) += 1;
    }
    for example in right {
        let Some(count) = counts.get_mut(&example_identity(example)) else {
            return false;
        };
        *count -= 1;
    }
    counts.values().all(|count| *count == 0)
}

/// Reject suites that cannot support an objective comparison.
pub fn validate_suite(suite: &Suite) -> Result<()> {
    let target = &suite.target;
    if !KINDS.contains(&target.kind.as_str()) {
        return Err(TargetsError::Contract(format!(
            "target.kind must be one of ('tool_description', 'prompt_section'), got {}",
            python_repr(&target.kind)
        )));
    }
    if !suite.cards.contains_key(&target.label) {
        return Err(TargetsError::Contract(format!(
            "target.label {} is not a declared label",
            python_repr(&target.label)
        )));
    }
    if suite.cards.len() < 2 {
        return Err(TargetsError::Contract(
            "need at least two labels for a decision".to_owned(),
        ));
    }
    if trim_py(&target.text).is_empty() {
        return Err(TargetsError::Contract(
            "baseline target text is empty".to_owned(),
        ));
    }
    if target.max_chars < 0 {
        return Err(TargetsError::Contract(
            "max_chars must be a non-negative integer".to_owned(),
        ));
    }
    if !target.max_growth.is_finite() || target.max_growth < 0.0 {
        return Err(TargetsError::Contract(
            "max_growth must be a finite non-negative number".to_owned(),
        ));
    }
    for pattern in &target.protected {
        if pattern.is_empty() || !target.text.contains(pattern.as_str()) {
            return Err(TargetsError::Contract(format!(
                "protected pattern {} does not match the baseline",
                python_repr(pattern)
            )));
        }
    }
    let train_valid = suite.train_ratio > 0.0 && suite.train_ratio < 1.0;
    let val_valid = suite.val_ratio > 0.0 && suite.val_ratio < 1.0 - suite.train_ratio;
    if !(train_valid && val_valid) {
        return Err(TargetsError::Contract("invalid split ratios".to_owned()));
    }
    if suite.examples.iter().any(|example| {
        trim_py(&example.id).is_empty() || normalize_request(&example.request).is_empty()
    }) {
        return Err(TargetsError::Contract("empty id or request".to_owned()));
    }
    let mut ids: BTreeSet<&str> = BTreeSet::new();
    for example in &suite.examples {
        if !ids.insert(example.id.as_str()) {
            return Err(TargetsError::Contract("duplicate example ids".to_owned()));
        }
    }
    for example in &suite.examples {
        if !suite.cards.contains_key(&example.gold) {
            return Err(TargetsError::Contract(format!(
                "example {}: gold {} is not a declared label",
                example.id,
                python_repr(&example.gold)
            )));
        }
    }
    validate_variants(suite.required_variants.as_deref(), &suite.examples)?;
    if suite.alternatives.is_empty() {
        return Err(TargetsError::Contract(
            "declare at least one fixed handwritten alternative".to_owned(),
        ));
    }
    for (name, text) in suite.alternative_entries() {
        if trim_py(text).is_empty() {
            return Err(TargetsError::Contract(format!(
                "alternative {} is empty",
                python_repr(name)
            )));
        }
    }
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn target_size(total: usize, ratio: f64) -> f64 {
    total as f64 * ratio
}

#[allow(clippy::cast_precision_loss)]
fn target_deficit(target: f64, count: usize) -> f64 {
    target - count as f64
}

/// Deterministic group-aware split; duplicate requests share one group.
pub fn make_splits(suite: &Suite) -> Result<Splits> {
    let mut norm_group: BTreeMap<String, String> = BTreeMap::new();
    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (index, example) in suite.examples.iter().enumerate() {
        let key = if example.group.is_empty() {
            norm_group
                .entry(normalize_request(&example.request))
                .or_insert_with(|| format!("req:{}", example.id))
                .clone()
        } else {
            example.group.clone()
        };
        groups
            .entry(format!("group:{key}"))
            .or_default()
            .push(index);
    }
    let mut ordered: Vec<Vec<usize>> = groups.into_values().collect();
    let mut rng = PyRandom::from_seed_i64(suite.seed);
    rng.shuffle(&mut ordered);
    ordered.sort_by_key(|group| Reverse(group.len()));

    let total = suite.examples.len();
    let holdout_ratio = (1.0 - suite.train_ratio - suite.val_ratio).max(0.0);
    let targets = [
        target_size(total, suite.train_ratio),
        target_size(total, suite.val_ratio),
        target_size(total, holdout_ratio),
    ];
    let mut slots: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (slot, group) in ordered.iter().take(3).enumerate() {
        slots[slot].extend(group.iter().copied());
    }
    for group in ordered.iter().skip(3) {
        let mut best = 0_usize;
        let mut best_deficit = target_deficit(targets[0], slots[0].len());
        for slot in 1..3 {
            let deficit = target_deficit(targets[slot], slots[slot].len());
            if deficit > best_deficit {
                best = slot;
                best_deficit = deficit;
            }
        }
        slots[best].extend(group.iter().copied());
    }

    let mut by_id: BTreeMap<&str, usize> = BTreeMap::new();
    for (index, example) in suite.examples.iter().enumerate() {
        by_id.insert(example.id.as_str(), index);
    }
    let map_indices = |indices: Vec<usize>| -> Vec<DecisionExample> {
        indices
            .into_iter()
            .filter_map(|index| {
                let id = suite.examples.get(index)?.id.as_str();
                let target_index = *by_id.get(id)?;
                suite.examples.get(target_index).cloned()
            })
            .collect()
    };
    let [train_indices, val_indices, test_indices] = slots;
    let splits = Splits {
        train: map_indices(train_indices),
        val: map_indices(val_indices),
        test: map_indices(test_indices),
    };
    assert_disjoint(&splits)?;
    for (name, part) in [
        ("train", &splits.train),
        ("val", &splits.val),
        ("test", &splits.test),
    ] {
        if part.is_empty() {
            return Err(TargetsError::Contract(format!(
                "{name} split is empty; add more independent groups"
            )));
        }
    }
    Ok(splits)
}

/// Assert that no group or normalized request straddles two partitions.
pub fn assert_disjoint(splits: &Splits) -> Result<()> {
    let parts = [
        ("train", &splits.train),
        ("val", &splits.val),
        ("test", &splits.test),
    ];
    let mut seen_group: BTreeMap<String, String> = BTreeMap::new();
    let mut seen_req: BTreeMap<String, String> = BTreeMap::new();
    let mut request_groups: BTreeMap<String, String> = BTreeMap::new();
    for (name, part) in parts {
        for example in part {
            let request = normalize_request(&example.request);
            if let Some(previous_group) = request_groups.get(&request) {
                if previous_group != &example.group {
                    return Err(TargetsError::Contract(
                        "group leak: normalized request has conflicting groups".to_owned(),
                    ));
                }
            } else {
                request_groups.insert(request.clone(), example.group.clone());
            }
            let group_key = example.group_key();
            if let Some(previous) = seen_group.get(&group_key) {
                if previous != name {
                    return Err(TargetsError::Contract(format!(
                        "split leak: {} in both {previous} and {name}",
                        python_repr(&group_key)
                    )));
                }
            } else {
                seen_group.insert(group_key, name.to_owned());
            }
            if let Some(previous) = seen_req.get(&request) {
                if previous != name {
                    return Err(TargetsError::Contract(format!(
                        "split leak: {} in both {previous} and {name}",
                        python_repr(&request)
                    )));
                }
            } else {
                seen_req.insert(request, name.to_owned());
            }
        }
    }
    Ok(())
}
