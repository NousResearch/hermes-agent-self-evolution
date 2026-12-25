//! Optional test ordering that reproduces a likely failure sooner. It never
//! drops a test.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use hermes_evolve_python_src::lexer::{self, BlockKind};

use crate::error::Result;
use crate::fsutil::{MAX_FILE_BYTES, read_bounded_bytes, read_bounded_text};
use crate::pyjson::python_str_repr;
use crate::pysource::{enclosing_class, function_fingerprint, validate_syntax};
use crate::value::invalid;

/// Maximum size of a test definition file accepted for ordering.
pub const MAX_DEFINITION_FILE_BYTES: usize = MAX_FILE_BYTES;
/// Maximum size of a changed-line map accepted for ordering.
pub const MAX_LINE_MAP_BYTES: usize = MAX_FILE_BYTES;

/// Source lines each test ran, keyed by node ID.
pub type LineMap = BTreeMap<String, Vec<(String, i64)>>;

/// Tier of tests that neither ran a changed line nor match a changed module's
/// test file.
const OTHER_TIER: u8 = 3;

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

/// One edited source range, numbered as in the revision that was mapped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChangedLine {
    /// Source file, normalised as a POSIX path.
    pub path: String,
    /// First edited line.
    pub first: u64,
    /// Last edited line.
    pub last: u64,
}

impl ChangedLine {
    /// Parse `FILE:LINE` or `FILE:FIRST-LAST` for ordering only.
    ///
    /// Line numbers are ASCII digits that fit in a `u64`; the first line is at
    /// least 1 and never after the last line.
    pub fn parse(text: &str) -> Result<Self> {
        let (path, span) = text.rsplit_once(':').unwrap_or(("", text));
        let (first, last) = span.split_once('-').unwrap_or((span, ""));
        let first = parse_line(first);
        let last = if last.is_empty() {
            first
        } else {
            parse_line(last)
        };
        if let (Some(first), Some(last)) = (first, last)
            && !path.is_empty()
            && (1..=last).contains(&first)
        {
            return Ok(Self {
                path: normalise(path),
                first,
                last,
            });
        }
        invalid(&format!(
            "expected FILE:LINE or FILE:FIRST-LAST, got {}",
            python_str_repr(text)
        ))
    }
}

/// Load the optional JSON map `{node ID: [[source file, line], ...]}`.
///
/// A missing option, or an unreadable, oversized or malformed map, yields
/// `None`, which leaves only file names for ordering. Lines are exact integers
/// within `i64`, and the file is UTF-8 JSON, optionally starting with a byte
/// order mark.
pub fn line_map(path: Option<&Path>) -> Option<LineMap> {
    let path = path?;
    let bytes = read_bounded_bytes(path, MAX_LINE_MAP_BYTES).ok()?;
    let bytes = bytes
        .strip_prefix(b"\xef\xbb\xbf")
        .unwrap_or(bytes.as_slice());
    serde_json::from_slice(bytes).ok()
}

/// Collection summary reported after changed-line ordering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CollectionNote {
    /// Tests that ran a changed line, with or without the file name signal.
    pub mapped: usize,
    /// Tests matching a changed module's test file name alone.
    pub named: usize,
    /// Every other test.
    pub other: usize,
    /// Whether the line map listed at least one collected test.
    pub usable_line_map: bool,
}

impl CollectionNote {
    /// Return the line the plugin reports when collection finishes.
    pub fn report(&self) -> String {
        let Self {
            mapped,
            named,
            other,
            usable_line_map,
        } = self;
        let mut text = format!("changed-first: {mapped} mapped, {named} named, {other} other");
        if !*usable_line_map {
            text.push_str(" (no usable line map)");
        }
        text
    }
}

/// Stable-sort collected node IDs around changed source lines and report the
/// tiers.
///
/// Every node is kept, including repeats. The result is `None` when no changed
/// line was given, as the plugin then reports nothing. A map that lists none of
/// the collected tests counts as unusable.
pub fn prioritize_changed_lines<S: AsRef<str>>(
    nodes: &mut [S],
    changed: &[ChangedLine],
    lines: Option<&LineMap>,
) -> Option<CollectionNote> {
    if changed.is_empty() {
        return None;
    }
    Some(order(nodes, changed, lines))
}

/// Order node IDs for `(file, first, last)` source edits.
///
/// Ties, and duplicates, keep their order.
pub fn rank<S: AsRef<str>>(
    nodes: &[S],
    changed: &[ChangedLine],
    lines: Option<&LineMap>,
) -> Vec<String> {
    let mut ordered: Vec<String> = nodes.iter().map(|node| node.as_ref().to_owned()).collect();
    order(&mut ordered, changed, lines);
    ordered
}

/// Sort by tier, then count each tier over the sorted nodes.
fn order<S: AsRef<str>>(
    nodes: &mut [S],
    changed: &[ChangedLine],
    lines: Option<&LineMap>,
) -> CollectionNote {
    let collected: BTreeSet<String> = nodes.iter().map(|node| node.as_ref().to_owned()).collect();
    let lines = lines.filter(|lines| lines.keys().any(|node| collected.contains(node)));
    let tiers = tiers(&collected, changed, lines);
    nodes.sort_by_key(|node| tiers.get(node.as_ref()).copied().unwrap_or(OTHER_TIER));
    let mut note = CollectionNote {
        mapped: 0,
        named: 0,
        other: 0,
        usable_line_map: lines.is_some(),
    };
    for node in nodes.iter() {
        match tiers.get(node.as_ref()).copied().unwrap_or(OTHER_TIER) {
            0..=1 => note.mapped += 1,
            2 => note.named += 1,
            _ => note.other += 1,
        }
    }
    note
}

/// Tier each node ID: 0 with both signals, 1 by the map alone, 2 by the file
/// name alone and 3 for the rest.
fn tiers(
    nodes: &BTreeSet<String>,
    changed: &[ChangedLine],
    lines: Option<&LineMap>,
) -> BTreeMap<String, u8> {
    let files: BTreeSet<&str> = nodes.iter().map(String::as_str).map(file_part).collect();
    let mut named: BTreeSet<String> = BTreeSet::new();
    let mut spans: BTreeMap<&str, Vec<(u64, u64)>> = BTreeMap::new();
    for edit in changed {
        let folder = parent_name(&edit.path);
        let wanted = format!("test_{}", base_name(&edit.path));
        let mut same: Vec<&str> = Vec::new();
        let mut near: Vec<&str> = Vec::new();
        for file in files.iter().copied() {
            if base_name(file) != wanted.as_str() {
                continue;
            }
            same.push(file);
            if parent_name(file) == folder {
                near.push(file);
            }
        }
        let chosen = if near.is_empty() { &same } else { &near };
        for file in chosen {
            named.insert(normalise(file));
        }
        spans
            .entry(edit.path.as_str())
            .or_default()
            .push((edit.first, edit.last));
    }
    let mapped: BTreeSet<&str> = lines.map_or_default(|lines| {
        lines
            .iter()
            .filter_map(|(node, hits)| {
                hits.iter()
                    .any(|(path, line)| {
                        spans.get(path.as_str()).is_some_and(|edits| {
                            edits
                                .iter()
                                .any(|(first, last)| ran_changed_line(*first, *last, *line))
                        })
                    })
                    .then_some(node.as_str())
            })
            .collect()
    });
    let mut result = BTreeMap::new();
    for node in nodes {
        // Names are stored normalised while file parts are compared as written,
        // which is how the reference matches them.
        let outside_map = !mapped.contains(node.as_str());
        let outside_name = !named.contains(file_part(node));
        result.insert(
            node.clone(),
            2 * u8::from(outside_map) + u8::from(outside_name),
        );
    }
    result
}

/// Check whether a mapped line falls inside one edited range.
fn ran_changed_line(first: u64, last: u64, line: i64) -> bool {
    u64::try_from(line).is_ok_and(|line| (first..=last).contains(&line))
}

/// Parse a line number: ASCII digits only, so no sign, space or separator.
fn parse_line(text: &str) -> Option<u64> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// File part of a node ID: everything before the first `::`.
fn file_part(node: &str) -> &str {
    node.split_once("::").map_or(node, |(file, _)| file)
}

/// Path components `PurePosixPath` keeps: non-empty and other than `.`.
fn components(path: &str) -> impl DoubleEndedIterator<Item = &str> {
    path.split('/')
        .filter(|part| !part.is_empty() && *part != ".")
}

/// Final path component, the way `PurePosixPath.name` reports it.
fn base_name(path: &str) -> &str {
    components(path).next_back().unwrap_or("")
}

/// Name of the logical parent folder, as `PurePosixPath(path).parent.name`.
fn parent_name(path: &str) -> &str {
    components(path).rev().nth(1).unwrap_or("")
}

/// Render a path the way `str(PurePosixPath(path))` does.
fn normalise(path: &str) -> String {
    let bytes = path.as_bytes();
    let (root, rest) = if bytes.starts_with(b"//") && !bytes.starts_with(b"///") {
        ("//", &path[2..])
    } else if bytes.starts_with(b"/") {
        ("/", &path[1..])
    } else {
        ("", path)
    };
    let mut text = String::from(root);
    for part in components(rest) {
        if !text.is_empty() && !text.ends_with('/') {
            text.push('/');
        }
        text.push_str(part);
    }
    if text.is_empty() {
        ".".to_owned()
    } else {
        text
    }
}
