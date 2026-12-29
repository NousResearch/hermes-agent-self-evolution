//! Derive code-span and separator controls from trusted Markdown cell fixtures.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::value::trim_py;

/// Maximum number of Markdown cells accepted for variant expansion.
pub const MAX_PIPE_CELLS: usize = 256;

/// Return an empty panel for unavailable or ambiguous inputs.
fn empty_panel() -> Value {
    Value::Object(serde_json::Map::new())
}

/// Expand trusted Markdown cell fixtures into proposed row checks.
///
/// Empty output means no supported seed was found.
pub fn expand(cells: &Value) -> Value {
    let Some(items) = cells.as_array() else {
        return empty_panel();
    };
    if items.is_empty() || items.len() > MAX_PIPE_CELLS {
        return empty_panel();
    }
    let mut texts = Vec::with_capacity(items.len());
    for item in items {
        let Some(text) = item.as_str() else {
            return empty_panel();
        };
        if text != trim_py(text) || text.contains('\n') || text.contains('\r') {
            return empty_panel();
        }
        texts.push(text.to_owned());
    }
    let mut targets: Vec<(usize, Vec<String>)> = Vec::new();
    for (index, cell) in texts.iter().enumerate() {
        if !cell.contains('`') {
            let replaced = cell.replace("\\|", "");
            if replaced.contains('|') || cell.contains("\\\\") {
                return empty_panel();
            }
            continue;
        }
        if cell.matches('`').count() != 2 || !cell.starts_with('`') || !cell.ends_with('`') {
            return empty_panel();
        }
        let inner = cell.get(1..cell.len().saturating_sub(1)).unwrap_or("");
        let parts: Vec<String> = inner.split('|').map(str::to_owned).collect();
        if cell.contains('\\')
            || parts
                .iter()
                .any(|part| part.is_empty() || part != trim_py(part))
        {
            return empty_panel();
        }
        if parts.len() > 1 {
            targets.push((index, parts));
        }
    }
    let mut panel: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (index, parts) in targets {
        let code = format!("`{}`", parts.join(" | "));
        for replacement in [vec![code], parts] {
            let mut expected = Vec::with_capacity(texts.len() + replacement.len());
            expected.extend(texts.get(..index).unwrap_or(&[]).iter().cloned());
            expected.extend(replacement.iter().cloned());
            expected.extend(
                texts
                    .get(index.saturating_add(1)..)
                    .unwrap_or(&[])
                    .iter()
                    .cloned(),
            );
            let key = format!("| {} |", expected.join(" | "));
            panel.insert(key, expected);
        }
    }
    let mut object = serde_json::Map::new();
    for (key, expected) in panel {
        object.insert(
            key,
            Value::Array(expected.into_iter().map(Value::String).collect()),
        );
    }
    Value::Object(object)
}
