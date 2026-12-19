//! Optional single-file ordering for fast historical failure reproduction.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use hermes_evolve_python_src::lexer::{self, BlockKind};

use crate::error::Result;
use crate::fsutil::{MAX_FILE_BYTES, read_bounded_text};
use crate::pysource::{enclosing_class, function_fingerprint, validate_syntax};

/// Maximum size of a test definition file accepted for ordering.
pub const MAX_DEFINITION_FILE_BYTES: usize = MAX_FILE_BYTES;

/// Identity of one top-level function or direct class method.
pub type DefinitionKey = (Option<String>, String);

/// Minimal collection item shape needed to reproduce the ordering key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TestItem {
    /// Path of the collected test file.
    pub path: PathBuf,
    /// Enclosing class name, when the test is a method.
    pub class: Option<String>,
    /// Original function name before parametrisation.
    pub originalname: Option<String>,
}

/// Build definition fingerprints from source text.
fn definitions_from_source(source: &str) -> BTreeMap<DefinitionKey, String> {
    let source = source.strip_prefix('\u{feff}').unwrap_or(source);
    let tokens = lexer::scan(source);
    let blocks = lexer::scan_blocks(source);
    let mut definitions = BTreeMap::new();
    for (index, block) in blocks.iter().enumerate() {
        if !matches!(block.kind, BlockKind::Function | BlockKind::AsyncFunction) {
            continue;
        }
        let key = if block.indent == 0 {
            (None, block.name.clone())
        } else if let Some(class_name) = enclosing_class(&blocks, index) {
            (Some(class_name), block.name.clone())
        } else {
            continue;
        };
        let fingerprint = function_fingerprint(source, &tokens, block, false);
        definitions.insert(key, fingerprint);
    }
    definitions
}

/// Load top-level function and direct class method fingerprints from a file.
pub fn definitions(path: &Path) -> Result<BTreeMap<DefinitionKey, String>> {
    let source = read_bounded_text(path, MAX_DEFINITION_FILE_BYTES)?;
    validate_syntax(&source)?;
    Ok(definitions_from_source(&source))
}

/// Return definitions present or changed in `after` relative to `before`.
pub fn changed_keys(before: &Path, after: &Path) -> Result<BTreeSet<DefinitionKey>> {
    let prior = definitions(before)?;
    let current = definitions(after)?;
    Ok(current
        .into_iter()
        .filter(|(key, value)| prior.get(key) != Some(value))
        .map(|(key, _)| key)
        .collect())
}

/// Move changed or newly added definitions first, preserving collection order.
///
/// Any unavailable or unreadable input leaves the item order unchanged.
pub fn prioritize(items: &mut [TestItem], prior: Option<&Path>) {
    let Some(prior) = prior else {
        return;
    };
    if items.is_empty() {
        return;
    }
    let paths: BTreeSet<&PathBuf> = items.iter().map(|item| &item.path).collect();
    if paths.len() != 1 {
        return;
    }
    let Some(after_path) = paths.into_iter().next() else {
        return;
    };
    let Ok(prior_definitions) = definitions(prior) else {
        return;
    };
    let Ok(after_definitions) = definitions(after_path) else {
        return;
    };
    let changed: BTreeSet<DefinitionKey> = after_definitions
        .into_iter()
        .filter(|(key, value)| prior_definitions.get(key) != Some(value))
        .map(|(key, _)| key)
        .collect();
    items.sort_by_key(|item| match &item.originalname {
        Some(name) => !changed.contains(&(item.class.clone(), name.clone())),
        None => true,
    });
}
