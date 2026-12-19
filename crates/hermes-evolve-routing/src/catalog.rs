//! Skill catalog snapshots: the descriptions that compete in a shared listing.
//!
//! Document parsing is self-contained. YAML anchors, aliases, and merge keys
//! are rejected before parsing so an untrusted document cannot expand into an
//! unbounded structure.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

use hermes_evolve_core::digest::sha256_str;
use serde::{Deserialize, Serialize};
use serde_yaml_ng::{Mapping, Value as YamlValue};

use crate::error::{Result, RoutingError};
use crate::util::{json_string, python_list_repr, python_repr, read_bounded_text, split_lines};

/// Maximum raw YAML frontmatter size accepted before structural parsing.
const MAX_YAML_BYTES: usize = 256 * 1024;
/// Maximum number of YAML nodes accepted in one frontmatter mapping.
const MAX_YAML_NODES: usize = 100_000;
/// Maximum YAML nesting depth accepted in one frontmatter mapping.
const MAX_YAML_DEPTH: usize = 128;
/// Maximum number of skill documents collected from one directory tree.
pub const MAX_CATALOG_FILES: usize = 10_000;
/// Maximum directory depth visited when collecting skill documents.
pub const MAX_CATALOG_DEPTH: usize = 32;
/// Maximum raw size of one skill document accepted from disk.
pub const MAX_CATALOG_FILE_BYTES: usize = 16 * 1024 * 1024;
/// File name that defines a skill document.
const SKILL_FILE: &str = "SKILL.md";

/// One skill entry in a catalog snapshot.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillEntry {
    /// Stable skill name.
    pub name: String,
    /// Short description shown in the shared listing.
    pub description: String,
    /// Optional family or category label.
    pub category: String,
    /// Relative location of the skill document.
    pub path: String,
    /// Document body used for ablation field views.
    pub body: String,
}

impl SkillEntry {
    /// Creates an entry with a name and description.
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            category: String::new(),
            path: String::new(),
            body: String::new(),
        }
    }

    /// Sets the category label.
    pub fn with_category(mut self, category: impl Into<String>) -> Self {
        self.category = category.into();
        self
    }

    /// Sets the relative document location.
    pub fn with_path(mut self, path: impl Into<String>) -> Self {
        self.path = path.into();
        self
    }

    /// Sets the body text.
    pub fn with_body(mut self, body: impl Into<String>) -> Self {
        self.body = body.into();
        self
    }

    /// Renders the single listing line for this entry.
    pub fn listing_line(&self) -> String {
        format!("- {}: {}", self.name, self.description)
    }
}

/// Immutable snapshot of the skill entries available to a selector.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillCatalog {
    /// Ordered entries in the snapshot.
    pub entries: Vec<SkillEntry>,
}

impl SkillCatalog {
    /// Builds a catalog, rejecting empty or duplicate skill names.
    pub fn new(entries: Vec<SkillEntry>) -> Result<Self> {
        let mut seen = BTreeSet::new();
        for entry in &entries {
            if entry.name.is_empty() || !seen.insert(entry.name.clone()) {
                return Err(RoutingError::Value(format!(
                    "invalid or duplicate skill name: {}",
                    python_repr(&entry.name)
                )));
            }
        }
        Ok(Self { entries })
    }

    /// Returns the set of skill names, sorted for deterministic iteration.
    pub fn names(&self) -> BTreeSet<String> {
        self.entries
            .iter()
            .map(|entry| entry.name.clone())
            .collect()
    }

    /// Looks up one entry by exact name.
    pub fn get(&self, name: &str) -> Option<&SkillEntry> {
        self.entries.iter().find(|entry| entry.name == name)
    }

    /// Renders the compact listing shown to a selector.
    pub fn listing(&self) -> String {
        self.entries
            .iter()
            .map(SkillEntry::listing_line)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Approximate token count of the shared listing (characters divided by 4).
    pub fn token_cost(&self) -> usize {
        self.listing().chars().count().div_ceil(4)
    }

    /// Returns the first 16 hexadecimal characters of the catalog content hash.
    pub fn digest(&self) -> String {
        let rows: Vec<String> = self
            .entries
            .iter()
            .map(|entry| {
                format!(
                    "[{}, {}]",
                    json_string(&entry.name, false),
                    json_string(&entry.description, false)
                )
            })
            .collect();
        let payload = format!("[{}]", rows.join(", "));
        sha256_str(&payload).chars().take(16).collect()
    }

    /// Groups skill names by category, preserving entry order inside a group.
    pub fn families(&self) -> BTreeMap<String, Vec<String>> {
        let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for entry in &self.entries {
            let key = if entry.category.is_empty() {
                "uncategorized".to_owned()
            } else {
                entry.category.clone()
            };
            out.entry(key).or_default().push(entry.name.clone());
        }
        out
    }

    /// Returns the category of a skill, `uncategorized` for an empty category,
    /// and an empty string when the skill is absent.
    pub fn family_of(&self, name: &str) -> String {
        self.get(name).map_or_else(String::new, |entry| {
            if entry.category.is_empty() {
                "uncategorized".to_owned()
            } else {
                entry.category.clone()
            }
        })
    }

    /// Returns a copy with the supplied descriptions replaced.
    pub fn with_descriptions<I, K, V>(&self, descriptions: I) -> Result<Self>
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<str>,
        V: AsRef<str>,
    {
        let mut replacements: BTreeMap<String, String> = BTreeMap::new();
        for (name, description) in descriptions {
            replacements.insert(name.as_ref().to_owned(), description.as_ref().to_owned());
        }
        let names = self.names();
        let unknown: Vec<String> = replacements
            .keys()
            .filter(|name| !names.contains(name.as_str()))
            .cloned()
            .collect();
        if !unknown.is_empty() {
            return Err(RoutingError::Value(format!(
                "candidate describes skills not in catalog: {}",
                python_list_repr(&unknown)
            )));
        }
        let entries = self
            .entries
            .iter()
            .map(|entry| {
                let mut next = entry.clone();
                if let Some(description) = replacements.get(&entry.name) {
                    next.description.clone_from(description);
                }
                next
            })
            .collect();
        Self::new(entries)
    }

    /// Keeps only the entries whose names appear in `names`, preserving order.
    pub fn restrict<I, S>(&self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let keep: BTreeSet<String> = names
            .into_iter()
            .map(|name| name.as_ref().to_owned())
            .collect();
        let entries = self
            .entries
            .iter()
            .filter(|entry| keep.contains(entry.name.as_str()))
            .cloned()
            .collect();
        Self { entries }
    }

    /// Loads a catalog from every `SKILL.md` document below `skills_dir`.
    ///
    /// Documents that are symlinks are refused. Documents with missing or
    /// invalid frontmatter are skipped, matching the reference loader.
    pub fn from_skills_dir(skills_dir: &Path) -> Result<Self> {
        let mut files = Vec::new();
        collect_skill_files(skills_dir, 0, &mut files)?;
        files.sort_by(|left, right| left.as_os_str().cmp(right.as_os_str()));
        let mut entries = Vec::new();
        for path in files {
            if let Some(entry) = load_skill_document(&path, skills_dir)? {
                entries.push(entry);
            }
        }
        Self::new(entries)
    }
}

/// Loads one skill document, returning `None` when it has no usable metadata.
fn load_skill_document(path: &Path, skills_dir: &Path) -> Result<Option<SkillEntry>> {
    let metadata = std::fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() {
        return Err(RoutingError::Value(format!(
            "refusing symlink: {}",
            path.display()
        )));
    }
    let raw = read_bounded_text(path, MAX_CATALOG_FILE_BYTES)?;
    let (frontmatter, body) = split_frontmatter(&raw);
    let Some(mapping) = parse_yaml_mapping(&frontmatter) else {
        return Ok(None);
    };
    let mut name_value = None;
    let mut description_value = None;
    for (key, value) in &mapping {
        if let YamlValue::String(key) = key {
            if key == "name" {
                name_value = Some(value);
            } else if key == "description" {
                description_value = Some(value);
            }
        }
    }
    let Some(name_source) = name_value.filter(|value| yaml_truthy(value)) else {
        return Ok(None);
    };
    let description_source = description_value.filter(|value| yaml_truthy(value));
    let relative = relative_components(path, skills_dir)?;
    let category = if relative.len() > 2 {
        relative[0].clone()
    } else {
        String::new()
    };
    Ok(Some(SkillEntry {
        name: yaml_text(name_source).trim().to_owned(),
        description: description_source
            .map_or_default(yaml_text)
            .trim()
            .to_owned(),
        category,
        path: relative.join("/"),
        body,
    }))
}

/// Splits a document into frontmatter text and trimmed body.
fn split_frontmatter(raw: &str) -> (String, String) {
    let lines = split_lines(raw);
    let mut start = 0;
    while start < lines.len() && lines[start].trim().is_empty() {
        start += 1;
    }
    if start >= lines.len() || lines[start].trim() != "---" {
        return (String::new(), raw.trim().to_owned());
    }
    for (index, line) in lines.iter().enumerate().skip(start + 1) {
        if line.trim() == "---" {
            let frontmatter = lines[start + 1..index].join("\n");
            let body = lines[index + 1..].join("\n").trim().to_owned();
            return (frontmatter, body);
        }
    }
    (String::new(), raw.trim().to_owned())
}

/// Parses frontmatter YAML into a mapping, returning `None` on any problem.
fn parse_yaml_mapping(frontmatter: &str) -> Option<Mapping> {
    if frontmatter.is_empty()
        || frontmatter.len() > MAX_YAML_BYTES
        || has_disallowed_yaml_construct(frontmatter)
    {
        return None;
    }
    let parsed: YamlValue = serde_yaml_ng::from_str(frontmatter).ok()?;
    if !yaml_within_limits(&parsed) {
        return None;
    }
    match parsed {
        YamlValue::Mapping(mapping) => Some(mapping),
        _ => None,
    }
}

/// Rejects YAML anchors, aliases, and merge keys before parser expansion.
fn has_disallowed_yaml_construct(input: &str) -> bool {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut in_comment = false;
    let mut prev_delim = true;
    let bytes = input.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        if in_comment {
            if byte == b'\n' || byte == b'\r' {
                in_comment = false;
                prev_delim = true;
            }
            index += 1;
            continue;
        }
        if in_single {
            if byte == b'\'' {
                if bytes.get(index + 1) == Some(&b'\'') {
                    index += 2;
                    continue;
                }
                in_single = false;
                prev_delim = false;
            }
            index += 1;
            continue;
        }
        if in_double {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_double = false;
                prev_delim = false;
            }
            index += 1;
            continue;
        }
        match byte {
            b'#' if prev_delim => in_comment = true,
            b'\'' if prev_delim => in_single = true,
            b'"' if prev_delim => in_double = true,
            b'&' | b'*' if prev_delim => {
                if let Some(&next) = bytes.get(index + 1)
                    && !matches!(next, b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}')
                {
                    return true;
                }
                prev_delim = false;
            }
            b'<' if prev_delim && bytes.get(index + 1) == Some(&b'<') => {
                let mut probe = index + 2;
                while matches!(bytes.get(probe), Some(b' ' | b'\t')) {
                    probe += 1;
                }
                if bytes.get(probe) == Some(&b':') {
                    return true;
                }
                prev_delim = false;
            }
            b' ' | b'\t' | b'\r' | b'\n' | b':' | b',' | b'[' | b']' | b'{' | b'}' | b'-' => {
                prev_delim = true;
            }
            _ => prev_delim = false,
        }
        index += 1;
    }
    false
}

/// Bounds the node count and nesting depth of a parsed YAML value.
fn yaml_within_limits(root: &YamlValue) -> bool {
    let mut stack: Vec<(&YamlValue, usize)> = vec![(root, 0)];
    let mut nodes = 0usize;
    while let Some((value, depth)) = stack.pop() {
        if depth > MAX_YAML_DEPTH {
            return false;
        }
        nodes += 1;
        if nodes > MAX_YAML_NODES {
            return false;
        }
        match value {
            YamlValue::Sequence(items) => {
                for item in items {
                    stack.push((item, depth + 1));
                }
            }
            YamlValue::Mapping(mapping) => {
                for (key, item) in mapping {
                    stack.push((key, depth + 1));
                    stack.push((item, depth + 1));
                }
            }
            YamlValue::Tagged(tagged) => stack.push((&tagged.value, depth + 1)),
            _ => {}
        }
    }
    true
}

/// Applies Python truthiness to a YAML value.
#[allow(clippy::float_cmp)]
fn yaml_truthy(value: &YamlValue) -> bool {
    match value {
        YamlValue::Null => false,
        YamlValue::Bool(flag) => *flag,
        YamlValue::Number(number) => number.as_f64().is_some_and(|float| float != 0.0),
        YamlValue::String(text) => !text.is_empty(),
        YamlValue::Sequence(items) => !items.is_empty(),
        YamlValue::Mapping(mapping) => !mapping.is_empty(),
        YamlValue::Tagged(tagged) => yaml_truthy(&tagged.value),
    }
}

/// Converts a YAML scalar to the text Python's `str()` would produce.
#[allow(clippy::float_cmp)]
fn yaml_text(value: &YamlValue) -> String {
    match value {
        YamlValue::Null => "None".to_owned(),
        YamlValue::Bool(true) => "True".to_owned(),
        YamlValue::Bool(false) => "False".to_owned(),
        YamlValue::Number(number) => {
            if let Some(value) = number.as_i64() {
                value.to_string()
            } else if let Some(value) = number.as_u64() {
                value.to_string()
            } else if let Some(value) = number.as_f64() {
                if value.fract() == 0.0 {
                    format!("{value:.1}")
                } else {
                    format!("{value}")
                }
            } else {
                String::new()
            }
        }
        YamlValue::String(text) => text.clone(),
        YamlValue::Sequence(items) => {
            let rendered: Vec<String> = items.iter().map(yaml_text).collect();
            format!("[{}]", rendered.join(", "))
        }
        YamlValue::Mapping(_) => "{}".to_owned(),
        YamlValue::Tagged(tagged) => yaml_text(&tagged.value),
    }
}

/// Computes path components relative to the catalog root.
fn relative_components(path: &Path, root: &Path) -> Result<Vec<String>> {
    let relative = path.strip_prefix(root).map_err(|_| {
        RoutingError::Value(format!("path is not relative to root: {}", path.display()))
    })?;
    Ok(relative
        .components()
        .filter_map(|component| match component {
            Component::Normal(part) => Some(part.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect())
}

/// Collects every `SKILL.md` file below a directory without following links.
fn collect_skill_files(directory: &Path, depth: usize, files: &mut Vec<PathBuf>) -> Result<()> {
    if depth > MAX_CATALOG_DEPTH {
        return Err(RoutingError::Value(format!(
            "catalog directory depth exceeds {MAX_CATALOG_DEPTH}: {}",
            directory.display()
        )));
    }
    let Ok(entries) = std::fs::read_dir(directory) else {
        return Ok(());
    };
    for entry in entries.filter_map(std::result::Result::ok) {
        let file_name = entry.file_name();
        let is_skill_file = file_name.as_os_str() == std::ffi::OsStr::new(SKILL_FILE);
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_dir() {
            collect_skill_files(&entry.path(), depth + 1, files)?;
        } else if is_skill_file && (file_type.is_file() || file_type.is_symlink()) {
            if files.len() >= MAX_CATALOG_FILES {
                return Err(RoutingError::Value(format!(
                    "catalog file count exceeds {MAX_CATALOG_FILES}"
                )));
            }
            files.push(entry.path());
        }
    }
    Ok(())
}

/// Reports description-only contract violations between two catalogs.
pub fn validate_candidate(
    baseline: &SkillCatalog,
    candidate: &SkillCatalog,
    max_desc_chars: usize,
) -> Vec<String> {
    let mut problems = Vec::new();
    let baseline_names: Vec<&str> = baseline
        .entries
        .iter()
        .map(|entry| entry.name.as_str())
        .collect();
    let candidate_names: Vec<&str> = candidate
        .entries
        .iter()
        .map(|entry| entry.name.as_str())
        .collect();
    if baseline_names == candidate_names {
        let descriptions: BTreeMap<String, String> = candidate
            .entries
            .iter()
            .map(|entry| (entry.name.clone(), entry.description.clone()))
            .collect();
        match baseline.with_descriptions(descriptions) {
            Ok(updated) if updated != *candidate => {
                problems.push("candidate may change descriptions only".to_owned());
            }
            Ok(_) => {}
            Err(_) => problems.push("candidate may change descriptions only".to_owned()),
        }
    } else {
        problems.push("candidate must keep the exact skill name set and order".to_owned());
    }
    for entry in &candidate.entries {
        if entry.description.trim().is_empty() {
            problems.push(format!("{}: empty description", entry.name));
        }
        let length = entry.description.chars().count();
        if length > max_desc_chars {
            problems.push(format!(
                "{}: description {length} chars > {max_desc_chars}",
                entry.name
            ));
        }
    }
    problems
}
