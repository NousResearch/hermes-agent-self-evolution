//! Pure digest and report helpers for a single-process pytest evidence run.
//!
//! The Rust crate does not host a pytest plugin process. These helpers build
//! the same stable digests and bindings from trusted observations so callers
//! can assemble or inspect report documents deterministically.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::error::Result;
use crate::harness::sha256;
use crate::json::{dumps_default, py_string_repr};
use crate::util::{MAX_SOURCE_BYTES, read_bounded};

/// Hash an exception identity and its ordered frame chain.
///
/// Exception text, locals, and absolute paths are intentionally excluded.
pub fn failure_site(
    exception_module: &str,
    exception_qualname: &str,
    frames: &[(Option<String>, String, u64)],
) -> Option<String> {
    if frames.is_empty() {
        return None;
    }
    let frame_values: Vec<Value> = frames
        .iter()
        .map(|(module, qualname, lineno)| {
            Value::Array(vec![
                module.clone().map_or(Value::Null, Value::String),
                Value::String(qualname.clone()),
                json!(lineno),
            ])
        })
        .collect();
    let payload = Value::Array(vec![
        Value::String(exception_module.to_owned()),
        Value::String(exception_qualname.to_owned()),
        Value::Array(frame_values),
    ]);
    dumps_default(&payload)
        .ok()
        .map(|text| sha256(text.as_bytes()))
}

/// Hash a sorted mapping of relative file names to file contents.
pub fn inputs_digest(files: &BTreeMap<String, Vec<u8>>) -> String {
    let pairs: Vec<Value> = files
        .iter()
        .map(|(name, bytes)| {
            Value::Array(vec![
                Value::String(name.clone()),
                Value::String(sha256(bytes)),
            ])
        })
        .collect();
    match dumps_default(&Value::Array(pairs)) {
        Ok(text) => sha256(text.as_bytes()),
        Err(_) => sha256(b"[]"),
    }
}

/// Read bounded files and hash their sorted name-to-content mapping.
pub fn inputs_digest_paths(files: &BTreeMap<String, PathBuf>) -> Result<String> {
    let mut contents = BTreeMap::new();
    for (name, path) in files {
        contents.insert(name.clone(), read_bounded(path, MAX_SOURCE_BYTES)?);
    }
    Ok(inputs_digest(&contents))
}

/// Hash the observed source file and optional co-sources.
pub fn source_digest(source: &Path, co_sources: &BTreeMap<String, PathBuf>) -> Result<String> {
    let bytes = read_bounded(source, MAX_SOURCE_BYTES)?;
    let digest = sha256(&bytes);
    if co_sources.is_empty() {
        return Ok(digest);
    }
    let co_digest = inputs_digest_paths(co_sources)?;
    let payload = Value::Array(vec![Value::String(digest), Value::String(co_digest)]);
    let text = dumps_default(&payload)?;
    Ok(sha256(text.as_bytes()))
}

/// Hash pytest policy, plugin inventory, and conftest file contents.
pub fn fixture_digest(
    policy: &Value,
    plugins: &Value,
    conftests: &BTreeMap<String, Vec<u8>>,
) -> Result<String> {
    let payload = Value::Array(vec![
        policy.clone(),
        plugins.clone(),
        Value::String(inputs_digest(conftests)),
    ]);
    Ok(sha256(dumps_default(&payload)?.as_bytes()))
}

/// Format a value the way Python prints tuples for sorting.
fn python_tuple_repr(values: &[Value]) -> String {
    let parts: Vec<String> = values
        .iter()
        .map(|value| match value {
            Value::Null => "None".to_owned(),
            Value::String(text) => py_string_repr(text),
            Value::Bool(flag) => {
                if *flag {
                    "True".to_owned()
                } else {
                    "False".to_owned()
                }
            }
            other => other.to_string(),
        })
        .collect();
    format!("({})", parts.join(", "))
}

/// Canonicalize plugin module entries and distribution pairs.
pub fn plugin_set(rows: &[(String, Option<String>)], dists: &[(String, String)]) -> Value {
    let mut module_rows: BTreeMap<String, Value> = BTreeMap::new();
    for (name, digest) in rows {
        let pair = Value::Array(vec![
            Value::String(name.clone()),
            digest.clone().map_or(Value::Null, Value::String),
        ]);
        let ordering = python_tuple_repr(&pair.as_array().cloned().unwrap_or_default());
        module_rows.insert(ordering, pair);
    }
    let sorted_rows: Vec<Value> = module_rows.into_values().collect();
    let mut unique_dists: BTreeSet<(String, String)> = BTreeSet::new();
    for pair in dists {
        unique_dists.insert(pair.clone());
    }
    let dist_values: Vec<Value> = unique_dists
        .into_iter()
        .map(|(name, version)| Value::Array(vec![Value::String(name), Value::String(version)]))
        .collect();
    Value::Array(vec![Value::Array(sorted_rows), Value::Array(dist_values)])
}

/// Compute the hashed environment-read binding for one variable.
pub fn environment_read_fingerprint(key: &str, value: Option<&str>) -> Result<(String, String)> {
    let name_digest = sha256(key.as_bytes());
    let payload = Value::Array(vec![
        Value::String(key.to_owned()),
        value.map_or(Value::Null, |text| Value::String(text.to_owned())),
    ]);
    let value_digest = sha256(dumps_default(&payload)?.as_bytes());
    Ok((name_digest, value_digest))
}

/// Build the stable import key for one module name and relative path.
pub fn local_import_key(module: &str, relative: &str) -> Result<String> {
    dumps_default(&Value::Array(vec![
        Value::String(module.to_owned()),
        Value::String(relative.to_owned()),
    ]))
}

/// Build the report mapping of hashed import keys to hashed file contents.
pub fn imports_report_map(files: &BTreeMap<String, Vec<u8>>) -> Value {
    let entries: Map<String, Value> = files
        .iter()
        .map(|(key, bytes)| (sha256(key.as_bytes()), Value::String(sha256(bytes))))
        .collect();
    Value::Object(entries)
}
