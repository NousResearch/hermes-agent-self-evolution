//! Observe bound argument modes of one synchronous target per panel.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Number, Value};

/// Python-typed argument value reduced to the shape vocabulary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PyValue {
    /// `None`.
    None,
    /// Boolean scalar.
    Bool(bool),
    /// List with visible emptiness.
    List(bool),
    /// Tuple with visible emptiness.
    Tuple(bool),
    /// Dictionary with visible emptiness.
    Dict(bool),
    /// Set with visible emptiness.
    Set(bool),
    /// Frozen set with visible emptiness.
    FrozenSet(bool),
    /// Text with visible emptiness.
    Str(bool),
    /// Byte string with visible emptiness.
    Bytes(bool),
    /// Any other object type.
    Other,
}

/// Return the reference shape label for one argument value.
pub fn shape(value: &PyValue) -> &'static str {
    match value {
        PyValue::None => "none",
        PyValue::Bool(true) => "true",
        PyValue::Bool(false) => "false",
        PyValue::List(true) => "list:present",
        PyValue::List(false) => "list:empty",
        PyValue::Tuple(true) => "tuple:present",
        PyValue::Tuple(false) => "tuple:empty",
        PyValue::Dict(true) => "dict:present",
        PyValue::Dict(false) => "dict:empty",
        PyValue::Set(true) => "set:present",
        PyValue::Set(false) => "set:empty",
        PyValue::FrozenSet(true) => "frozenset:present",
        PyValue::FrozenSet(false) => "frozenset:empty",
        PyValue::Str(true) => "str:present",
        PyValue::Str(false) => "str:empty",
        PyValue::Bytes(true) => "bytes:present",
        PyValue::Bytes(false) => "bytes:empty",
        PyValue::Other => "other",
    }
}

/// Build the recorded call signature from bound argument shapes.
pub fn record_signature(arguments: &[PyValue]) -> String {
    let shapes: Vec<&str> = arguments.iter().map(shape).collect();
    format!("call:{}", shapes.join(","))
}

/// Collector for call signatures observed during one synchronous scope.
#[derive(Clone, Debug, Default)]
pub struct ModeObserver {
    /// Distinct call signatures recorded so far.
    signatures: BTreeSet<String>,
}

impl ModeObserver {
    /// Create an empty observer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one bound call argument list.
    pub fn record(&mut self, arguments: &[PyValue]) {
        self.signatures.insert(record_signature(arguments));
    }

    /// Borrow the distinct recorded call signatures.
    pub fn seen(&self) -> &BTreeSet<String> {
        &self.signatures
    }

    /// Consume the observer and return its recorded signatures.
    pub fn into_seen(self) -> BTreeSet<String> {
        self.signatures
    }
}

/// Run a synchronous target while collecting explicitly bound call shapes.
pub fn observe<F, R>(target: F) -> (BTreeSet<String>, R)
where
    F: FnOnce(&mut ModeObserver) -> R,
{
    let mut observer = ModeObserver::new();
    let result = target(&mut observer);
    (observer.into_seen(), result)
}

/// Produce the profile and event columns for trace audits, including misses.
pub fn panel(cases: &[BTreeSet<String>]) -> Value {
    let mut profiles: Vec<Vec<String>> = Vec::new();
    let mut profile_index: BTreeMap<Vec<String>, usize> = BTreeMap::new();
    let mut events: Vec<usize> = Vec::with_capacity(cases.len());
    for seen in cases {
        let key: Vec<String> = if seen.is_empty() {
            vec!["not-called".to_owned()]
        } else {
            seen.iter().cloned().collect()
        };
        let index = if let Some(existing) = profile_index.get(&key) {
            *existing
        } else {
            let index = profiles.len();
            profiles.push(key.clone());
            profile_index.insert(key, index);
            index
        };
        events.push(index);
    }
    let profile_values: Vec<Value> = profiles
        .into_iter()
        .map(|profile| {
            Value::Array(
                profile
                    .into_iter()
                    .map(Value::String)
                    .collect::<Vec<Value>>(),
            )
        })
        .collect();
    let event_values: Vec<Value> = events
        .into_iter()
        .map(|event| Value::Number(Number::from(u64::try_from(event).unwrap_or(u64::MAX))))
        .collect();
    let mut output = Map::new();
    output.insert("profiles".to_owned(), Value::Array(profile_values));
    output.insert("events".to_owned(), Value::Array(event_values));
    Value::Object(output)
}
