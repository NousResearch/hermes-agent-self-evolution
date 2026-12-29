//! Self-contained routing primitives required by the catalog benchmark.
//!
//! This mirrors the subset of `evolution.routing` used by the reference
//! `evolution.factory.catalog` module: skill catalogs, labelled routing
//! datasets, the deterministic BM25 lexical selector, abstention calibration,
//! split integrity checks, and description-only candidate validation.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::hash::BuildHasher;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use hermes_evolve_text::frontmatter::{parse_frontmatter, split_frontmatter, split_lines};
use serde_json::{Map, Number, Value};

use crate::json::{
    DumpOptions, PyJson, digest_pyjson, dump_python, python_str_value, repr_str, round_f64,
    truthy_value,
};
use crate::{FactoryError, Result};

/// Split names understood by routing datasets.
pub const SPLITS: [&str; 3] = ["train", "dev", "test"];
/// Example kind names understood by routing datasets.
pub const KINDS: [&str; 3] = ["positive", "hard_negative", "no_skill"];

/// Maximum bytes accepted for one `SKILL.md` document.
pub const MAX_SKILL_BYTES: usize = 16 * 1024 * 1024;
/// Maximum bytes accepted for a routing dataset JSONL file.
pub const MAX_DATASET_BYTES: usize = 64 * 1024 * 1024;
/// Maximum entries permitted in one directory during skill discovery.
pub const MAX_DIR_ENTRIES: usize = 10_000;
/// Maximum recursion depth permitted during skill directory discovery.
pub const MAX_DIR_DEPTH: usize = 32;

/// Selector stop words (matches `evolution.routing.selectors._STOP`).
pub const STOP_WORDS: [&str; 41] = [
    "a", "an", "the", "to", "and", "or", "of", "for", "in", "on", "my", "me", "i", "it", "with",
    "via", "from", "is", "this", "that", "can", "you", "your", "be", "please", "need", "want",
    "help", "some", "all", "any", "what", "how", "do", "does", "use", "using", "into", "out", "up",
    "get",
];

/// Stop words excluded from the blinding description-overlap check.
pub const INTEGRITY_STOP: [&str; 22] = [
    "a", "an", "the", "to", "and", "or", "of", "for", "in", "on", "my", "me", "i", "it", "with",
    "via", "from", "is", "this", "that", "can", "you",
];

/// One skill record from a skill catalog.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SkillEntry {
    /// Skill identifier.
    pub name: String,
    /// Description visible to the router.
    pub description: String,
    /// Optional category family.
    pub category: String,
    /// Path relative to the skills directory.
    pub path: String,
    /// Skill body (not visible to Hermes routing).
    pub body: String,
}

impl SkillEntry {
    /// Construct an entry with empty category, path, and body.
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            category: String::new(),
            path: String::new(),
            body: String::new(),
        }
    }

    /// The compact listing line for this skill.
    pub fn listing_line(&self) -> String {
        format!("- {}: {}", self.name, self.description)
    }
}

/// An immutable ordered set of skill entries.
#[derive(Clone, Debug, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub struct SkillCatalog {
    /// Catalog entries in listing order.
    pub entries: Vec<SkillEntry>,
}

impl SkillCatalog {
    /// Validate and build a catalog with unique non-empty skill names.
    pub fn new(entries: Vec<SkillEntry>) -> Result<Self> {
        let mut seen = HashSet::new();
        for entry in &entries {
            if entry.name.is_empty() || !seen.insert(entry.name.clone()) {
                return Err(FactoryError::Value(format!(
                    "invalid or duplicate skill name: {}",
                    repr_str(&entry.name)
                )));
            }
        }
        Ok(Self { entries })
    }

    /// Return the set of skill names.
    pub fn names(&self) -> BTreeSet<String> {
        self.entries
            .iter()
            .map(|entry| entry.name.clone())
            .collect()
    }

    /// Find a skill by exact name.
    pub fn get(&self, name: &str) -> Option<&SkillEntry> {
        self.entries
            .iter()
            .find(|entry| entry.name.as_str() == name)
    }

    /// Render the router-visible listing.
    pub fn listing(&self) -> String {
        self.entries
            .iter()
            .map(SkillEntry::listing_line)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Approximate tokens of the shared listing (`chars/4`, deterministic).
    pub fn token_cost(&self) -> usize {
        let chars = self.listing().chars().count();
        chars.saturating_add(3) / 4
    }

    /// Content digest of the ordered `[name, description]` pairs.
    pub fn digest(&self) -> String {
        let payload = PyJson::Array(
            self.entries
                .iter()
                .map(|entry| {
                    PyJson::Array(vec![
                        PyJson::String(entry.name.clone()),
                        PyJson::String(entry.description.clone()),
                    ])
                })
                .collect(),
        );
        let options = DumpOptions {
            ensure_ascii: false,
            sort_keys: false,
            indent: None,
            compact: false,
            allow_nan: true,
        };
        let raw = dump_python(&payload, &options).unwrap_or_default();
        let full = hermes_evolve_core::digest::sha256_str(&raw);
        full.chars().take(16).collect()
    }

    /// Group skill names by category (uncategorized when category is empty).
    pub fn families(&self) -> BTreeMap<String, Vec<String>> {
        let mut output: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for entry in &self.entries {
            let key = if entry.category.is_empty() {
                "uncategorized".to_owned()
            } else {
                entry.category.clone()
            };
            output.entry(key).or_default().push(entry.name.clone());
        }
        output
    }

    /// Return the family of a named skill, or an empty string if absent.
    pub fn family_of(&self, name: &str) -> String {
        match self.get(name) {
            Some(entry) => {
                if entry.category.is_empty() {
                    "uncategorized".to_owned()
                } else {
                    entry.category.clone()
                }
            }
            None => String::new(),
        }
    }

    /// Replace descriptions for existing skills; unknown names raise an error.
    pub fn with_descriptions<S: BuildHasher>(
        &self,
        descriptions: &HashMap<String, String, S>,
    ) -> Result<Self> {
        let names = self.names();
        let mut unknown: Vec<String> = descriptions
            .keys()
            .filter(|name| !names.contains(*name))
            .cloned()
            .collect();
        if !unknown.is_empty() {
            unknown.sort();
            let rendered = unknown
                .iter()
                .map(|name| repr_str(name))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(FactoryError::Value(format!(
                "candidate describes skills not in catalog: [{rendered}]"
            )));
        }
        let entries = self
            .entries
            .iter()
            .map(|entry| {
                let mut next = entry.clone();
                if let Some(description) = descriptions.get(&entry.name) {
                    next.description.clone_from(description);
                }
                next
            })
            .collect();
        Self::new(entries)
    }

    /// Keep only the named skills, preserving catalog order.
    pub fn restrict<I, S>(&self, names: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let keep: HashSet<String> = names
            .into_iter()
            .map(|name| name.as_ref().to_owned())
            .collect();
        let entries = self
            .entries
            .iter()
            .filter(|entry| keep.contains(&entry.name))
            .cloned()
            .collect();
        Self::new(entries)
    }

    /// Load every `SKILL.md` under a directory, mirroring the reference glob.
    pub fn from_skills_dir(skills_dir: &Path) -> Result<Self> {
        let mut files = Vec::new();
        collect_skill_files(skills_dir, &mut files, true, 0)?;
        files.sort();
        let mut entries = Vec::new();
        for path in files {
            let raw = read_bounded_text(&path, MAX_SKILL_BYTES, "skill file")?;
            let (frontmatter, body) = split_frontmatter(&raw);
            let meta = if frontmatter.trim().is_empty() {
                Value::Object(Map::new())
            } else {
                parse_frontmatter(&frontmatter)
            };
            let Some(object) = meta.as_object() else {
                continue;
            };
            let Some(name_value) = object.get("name") else {
                continue;
            };
            if !truthy_value(name_value) {
                continue;
            }
            let name = python_str_value(name_value).trim().to_owned();
            let description = match object.get("description") {
                Some(value) if truthy_value(value) => python_str_value(value).trim().to_owned(),
                _ => String::new(),
            };
            let relative = path.strip_prefix(skills_dir).unwrap_or(&path);
            let parts: Vec<String> = relative
                .components()
                .map(|component| component.as_os_str().to_string_lossy().into_owned())
                .filter(|part| !part.is_empty())
                .collect();
            let category = if parts.len() > 2 {
                parts[0].clone()
            } else {
                String::new()
            };
            entries.push(SkillEntry {
                name,
                description,
                category,
                path: parts.join("/"),
                body,
            });
        }
        Self::new(entries)
    }
}

fn collect_skill_files(
    directory: &Path,
    output: &mut Vec<PathBuf>,
    is_root: bool,
    depth: usize,
) -> Result<()> {
    if depth > MAX_DIR_DEPTH {
        return Err(FactoryError::Value(format!(
            "directory depth exceeds {MAX_DIR_DEPTH}: {}",
            directory.display()
        )));
    }
    let metadata = match fs::symlink_metadata(directory) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(FactoryError::Io(error)),
    };
    if metadata.file_type().is_symlink() {
        if is_root {
            return Err(FactoryError::Value(format!(
                "refusing symlink: {}",
                directory.display()
            )));
        }
        return Ok(());
    }
    if !metadata.is_dir() {
        return Ok(());
    }
    let mut children: Vec<PathBuf> = Vec::new();
    for item in fs::read_dir(directory)? {
        if children.len() >= MAX_DIR_ENTRIES {
            return Err(FactoryError::Value(format!(
                "directory entry count exceeds {MAX_DIR_ENTRIES}: {}",
                directory.display()
            )));
        }
        children.push(item?.path());
    }
    children.sort();
    for path in children {
        let metadata = fs::symlink_metadata(&path)?;
        let file_type = metadata.file_type();
        let is_skill_file = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name == "SKILL.md");
        if file_type.is_symlink() {
            if is_skill_file {
                output.push(path);
            }
            continue;
        }
        if file_type.is_dir() {
            collect_skill_files(&path, output, false, depth + 1)?;
        } else if is_skill_file {
            output.push(path);
        }
    }
    Ok(())
}

fn read_bounded_text(path: &Path, max_bytes: usize, label: &str) -> Result<String> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() {
        return Err(FactoryError::Value(format!(
            "refusing symlink: {}",
            path.display()
        )));
    }
    let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    if metadata.len() > limit {
        return Err(size_limit_error(path, label, max_bytes));
    }
    // The shared reader opens without following a link or blocking on a FIFO
    // and bounds the read, so nothing can be swapped in after the checks above.
    let bytes =
        hermes_evolve_core::fs::read_regular_file_bounded(path, max_bytes).map_err(|error| {
            match error.kind() {
                std::io::ErrorKind::InvalidData => size_limit_error(path, label, max_bytes),
                std::io::ErrorKind::InvalidInput => FactoryError::Value(format!(
                    "refusing symbolic link or non-regular file: {}",
                    path.display()
                )),
                _ => FactoryError::Io(error),
            }
        })?;
    String::from_utf8(bytes).map_err(|error| {
        FactoryError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{}: {}", path.display(), error.utf8_error()),
        ))
    })
}

fn size_limit_error(path: &Path, label: &str, max_bytes: usize) -> FactoryError {
    FactoryError::Value(format!(
        "{}: {label} exceeds {max_bytes} bytes",
        path.display()
    ))
}

/// Description-only mutation contract for routing candidates.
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
        let descriptions: HashMap<String, String> = candidate
            .entries
            .iter()
            .map(|entry| (entry.name.clone(), entry.description.clone()))
            .collect();
        match baseline.with_descriptions(&descriptions) {
            Ok(projected) if projected == *candidate => {}
            _ => problems.push("candidate may change descriptions only".to_owned()),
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

/// One labelled routing request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoutingExample {
    /// Immutable request identifier.
    pub id: String,
    /// Literal user query.
    pub query: String,
    /// Expected skill, or `None` for abstention.
    pub expected: Option<String>,
    /// Split name (`train`, `dev`, or `test`).
    pub split: String,
    /// Example kind.
    pub kind: String,
    /// Optional decoy skill for hard negatives.
    pub decoy: Option<String>,
    /// Provenance label.
    pub source: String,
    /// Free-form notes.
    pub notes: String,
}

impl RoutingExample {
    /// Construct an example using the dataclass defaults.
    pub fn new(
        id: impl Into<String>,
        query: impl Into<String>,
        expected: Option<&str>,
        split: &str,
    ) -> Self {
        Self {
            id: id.into(),
            query: query.into(),
            expected: expected.map(ToOwned::to_owned),
            split: split.to_owned(),
            kind: "positive".to_owned(),
            decoy: None,
            source: "golden".to_owned(),
            notes: String::new(),
        }
    }

    /// Set the example kind.
    pub fn with_kind(mut self, kind: impl Into<String>) -> Self {
        self.kind = kind.into();
        self
    }

    /// Set the decoy label.
    pub fn with_decoy(mut self, decoy: impl Into<String>) -> Self {
        self.decoy = Some(decoy.into());
        self
    }

    /// Encode in dataclass field order.
    pub fn to_pyjson(&self) -> PyJson {
        PyJson::object(vec![
            ("id", PyJson::String(self.id.clone())),
            ("query", PyJson::String(self.query.clone())),
            (
                "expected",
                match &self.expected {
                    Some(value) => PyJson::String(value.clone()),
                    None => PyJson::Null,
                },
            ),
            ("split", PyJson::String(self.split.clone())),
            ("kind", PyJson::String(self.kind.clone())),
            (
                "decoy",
                match &self.decoy {
                    Some(value) => PyJson::String(value.clone()),
                    None => PyJson::Null,
                },
            ),
            ("source", PyJson::String(self.source.clone())),
            ("notes", PyJson::String(self.notes.clone())),
        ])
    }

    /// Convert to a `serde_json` value.
    pub fn to_value(&self) -> Result<Value> {
        self.to_pyjson().to_value()
    }

    /// Build an example from a JSON object.
    pub fn from_value(value: &Value) -> Result<Self> {
        let Some(object) = value.as_object() else {
            return Err(FactoryError::Value(
                "routing example must be a JSON object".to_owned(),
            ));
        };
        let id = object
            .get("id")
            .ok_or_else(|| FactoryError::Value("missing key 'id'".to_owned()))?;
        let query = object
            .get("query")
            .ok_or_else(|| FactoryError::Value("missing key 'query'".to_owned()))?;
        let expected = match object.get("expected") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Some(text.clone()),
            Some(other) => Some(python_str_value(other)),
        };
        let decoy = match object.get("decoy") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Some(text.clone()),
            Some(other) => Some(python_str_value(other)),
        };
        let text_field = |key: &str, default: &str| -> String {
            match object.get(key) {
                Some(Value::String(text)) => text.clone(),
                Some(other) if !other.is_null() => python_str_value(other),
                _ => default.to_owned(),
            }
        };
        Ok(Self {
            id: python_str_value(id),
            query: python_str_value(query),
            expected,
            split: text_field("split", "test"),
            kind: text_field("kind", "positive"),
            decoy,
            source: text_field("source", "golden"),
            notes: text_field("notes", ""),
        })
    }
}

/// An ordered dataset of labelled routing requests.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct RoutingDataset {
    /// Examples in file order.
    pub examples: Vec<RoutingExample>,
}

impl RoutingDataset {
    /// Load a JSONL routing dataset.
    pub fn load(path: &Path) -> Result<Self> {
        let raw = read_bounded_text(path, MAX_DATASET_BYTES, "dataset")?;
        let mut examples = Vec::new();
        for (line_number, line) in split_lines(&raw).into_iter().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let parsed: Value = serde_json::from_str(line).map_err(|error| {
                FactoryError::Value(format!(
                    "{}:{}: bad routing example: {error}",
                    path.display(),
                    line_number + 1
                ))
            })?;
            let example = RoutingExample::from_value(&parsed).map_err(|error| {
                FactoryError::Value(format!(
                    "{}:{}: bad routing example: {error}",
                    path.display(),
                    line_number + 1
                ))
            })?;
            examples.push(example);
        }
        Ok(Self { examples })
    }

    /// Save as JSONL using Python `json.dumps(..., ensure_ascii=False)`.
    ///
    /// The file is replaced atomically and a target reached through a
    /// symbolic link is refused.
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let mut text = String::new();
        let options = DumpOptions::python_default(false);
        for example in &self.examples {
            text.push_str(&dump_python(&example.to_pyjson(), &options)?);
            text.push('\n');
        }
        hermes_evolve_core::fs::write_atomic(path, text.as_bytes())
            .map_err(|error| FactoryError::Value(error.to_string()))
    }

    /// Select examples belonging to one split, preserving order.
    pub fn split(&self, name: &str) -> Self {
        Self {
            examples: self
                .examples
                .iter()
                .filter(|example| example.split == name)
                .cloned()
                .collect(),
        }
    }

    /// Full canonical SHA-256 over all ordered example dictionaries.
    pub fn digest(&self) -> String {
        let payload = PyJson::Array(
            self.examples
                .iter()
                .map(RoutingExample::to_pyjson)
                .collect(),
        );
        digest_pyjson(&payload).unwrap_or_default()
    }
}

/// Lowercase ASCII alphanumeric runs joined by single spaces.
pub fn normalize(text: &str) -> String {
    lower_runs(text).join(" ")
}

fn lower_runs(text: &str) -> Vec<String> {
    let lowered = text.to_lowercase();
    let mut runs = Vec::new();
    let mut current = String::new();
    for character in lowered.chars() {
        if character.is_ascii_lowercase() || character.is_ascii_digit() {
            current.push(character);
        } else if !current.is_empty() {
            runs.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        runs.push(current);
    }
    runs
}

fn routing_tokens(text: &str) -> HashSet<String> {
    lower_runs(text).into_iter().collect()
}

/// Apply the reference suffix stemmer to one lowercase token.
pub fn stem(token: &str) -> String {
    for suffix in ["ings", "ing", "ers", "ies", "ed", "es", "er", "s"] {
        if token.len() > suffix.len() + 3 && token.ends_with(suffix) {
            let base = &token[..token.len() - suffix.len()];
            if suffix == "ies" {
                return format!("{base}y");
            }
            return base.to_owned();
        }
    }
    token.to_owned()
}

/// Tokenize text for lexical scoring and catalog edit discovery.
pub fn tokenize(text: &str) -> Vec<String> {
    lower_runs(text)
        .into_iter()
        .filter(|token| !STOP_WORDS.contains(&token.as_str()))
        .map(|token| stem(&token))
        .collect()
}

/// Split integrity and label validation report.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IntegrityReport {
    /// Hard errors that block development or benchmarking.
    pub errors: Vec<String>,
    /// Non-blocking warnings.
    pub warnings: Vec<String>,
    /// Summary counters matching the reference report keys.
    pub counts: BTreeMap<String, Value>,
}

impl IntegrityReport {
    /// Whether the dataset passed every hard check.
    pub fn ok(&self) -> bool {
        self.errors.is_empty()
    }
}

/// Check a dataset with the default Jaccard threshold and blinding enabled.
pub fn check_integrity(
    dataset: &RoutingDataset,
    catalog: Option<&SkillCatalog>,
) -> IntegrityReport {
    check_integrity_with(dataset, catalog, 0.8, true)
}

/// Check split integrity, label validity, leakage, and optional blinding.
pub fn check_integrity_with(
    dataset: &RoutingDataset,
    catalog: Option<&SkillCatalog>,
    near_dup_jaccard: f64,
    blind: bool,
) -> IntegrityReport {
    let mut report = IntegrityReport::default();
    let names: BTreeSet<String> = catalog.map_or_else(BTreeSet::new, SkillCatalog::names);
    let mut ids: HashSet<String> = HashSet::new();
    let mut by_split: BTreeMap<String, Vec<&RoutingExample>> = BTreeMap::new();
    for example in &dataset.examples {
        if ids.contains(&example.id) {
            report.errors.push(format!("duplicate id {}", example.id));
        }
        ids.insert(example.id.clone());
        if !SPLITS.contains(&example.split.as_str()) {
            report.errors.push(format!(
                "{}: unknown split {}",
                example.id,
                repr_str(&example.split)
            ));
        }
        if !KINDS.contains(&example.kind.as_str()) {
            report.errors.push(format!(
                "{}: unknown kind {}",
                example.id,
                repr_str(&example.kind)
            ));
        }
        if example.kind == "no_skill" && example.expected.is_some() {
            report.errors.push(format!(
                "{}: no_skill example must have expected=null",
                example.id
            ));
        }
        if example.kind == "positive" && example.expected.is_none() {
            report.errors.push(format!(
                "{}: positive example needs an expected skill",
                example.id
            ));
        }
        if example.kind == "hard_negative" && example.decoy.as_deref().is_none_or(str::is_empty) {
            report
                .errors
                .push(format!("{}: hard_negative needs a decoy skill", example.id));
        }
        if let (Some(decoy), Some(expected)) = (&example.decoy, &example.expected)
            && decoy == expected
        {
            report
                .errors
                .push(format!("{}: decoy equals expected", example.id));
        }
        if catalog.is_some() {
            for (label, what) in [(&example.expected, "expected"), (&example.decoy, "decoy")] {
                if let Some(skill) = label
                    && !names.contains(skill)
                {
                    report.errors.push(format!(
                        "{}: {} skill {} not in catalog",
                        example.id,
                        what,
                        repr_str(skill)
                    ));
                }
            }
        }
        by_split
            .entry(example.split.clone())
            .or_default()
            .push(example);
    }

    let mut seen: HashMap<String, (String, String)> = HashMap::new();
    for example in &dataset.examples {
        let key = normalize(&example.query);
        if let Some((seen_id, seen_split)) = seen.get(&key) {
            if seen_split != &example.split {
                report.errors.push(format!(
                    "{}: identical query also in split {} ({})",
                    example.id, seen_split, seen_id
                ));
            }
        } else {
            seen.insert(key, (example.id.clone(), example.split.clone()));
        }
    }

    let split_names: Vec<String> = by_split.keys().cloned().collect();
    if split_names.len() > 1 {
        for left_index in 0..split_names.len() {
            for right_index in (left_index + 1)..split_names.len() {
                let left_name = &split_names[left_index];
                let right_name = &split_names[right_index];
                let Some(left_rows) = by_split.get(left_name) else {
                    continue;
                };
                let Some(right_rows) = by_split.get(right_name) else {
                    continue;
                };
                for left in left_rows {
                    let left_tokens = routing_tokens(&left.query);
                    if left_tokens.is_empty() {
                        continue;
                    }
                    let left_normalized = normalize(&left.query);
                    for right in right_rows {
                        let right_tokens = routing_tokens(&right.query);
                        if right_tokens.is_empty() {
                            continue;
                        }
                        let intersection = left_tokens.intersection(&right_tokens).count();
                        let union = left_tokens.union(&right_tokens).count();
                        if union == 0 {
                            continue;
                        }
                        let ratio = intersection as f64 / union as f64;
                        if ratio >= near_dup_jaccard && left_normalized != normalize(&right.query) {
                            report.errors.push(format!(
                                "near-duplicate across splits: {}({}) ~ {}({})",
                                left.id, left_name, right.id, right_name
                            ));
                        }
                    }
                }
            }
        }
    }

    if let Some(catalog) = catalog {
        let stop: HashSet<&str> = INTEGRITY_STOP.iter().copied().collect();
        let patterns: Vec<(String, String)> = catalog
            .entries
            .iter()
            .filter(|entry| entry.name.chars().count() > 3)
            .map(|entry| (entry.name.clone(), normalize(&entry.name)))
            .collect();
        let mut overlaps = Vec::new();
        for example in &dataset.examples {
            if example.kind != "positive" {
                continue;
            }
            let normalized_query = normalize(&example.query);
            for (name, pattern) in &patterns {
                if contains_bounded(&normalized_query, pattern) {
                    let message = format!(
                        "{}: query names skill {} verbatim (unblinded)",
                        example.id,
                        repr_str(name)
                    );
                    if blind {
                        report.errors.push(message);
                    } else {
                        report.warnings.push(message);
                    }
                }
            }
            if let Some(expected) = &example.expected
                && names.contains(expected)
            {
                let description = catalog
                    .get(expected)
                    .map_or("", |entry| entry.description.as_str());
                let query_tokens: HashSet<String> = routing_tokens(&example.query)
                    .into_iter()
                    .filter(|token| !stop.contains(token.as_str()))
                    .collect();
                let description_tokens: HashSet<String> = routing_tokens(description)
                    .into_iter()
                    .filter(|token| !stop.contains(token.as_str()))
                    .collect();
                let denominator = query_tokens.len().max(1) as f64;
                let overlap =
                    query_tokens.intersection(&description_tokens).count() as f64 / denominator;
                overlaps.push(overlap);
                if overlap > 0.5 {
                    let message = format!(
                        "{}: {:.0}% of query words copied from expected description",
                        example.id,
                        overlap * 100.0
                    );
                    if blind {
                        report.errors.push(message);
                    } else {
                        report.warnings.push(message);
                    }
                }
            }
        }
        let overlap_sum: f64 = overlaps.iter().sum();
        let overlap_mean = if overlaps.is_empty() {
            0.0
        } else {
            overlap_sum / overlaps.len() as f64
        };
        let rounded = round_f64(overlap_mean, 4);
        report.counts.insert(
            "mean_description_overlap".to_owned(),
            Number::from_f64(rounded).map_or(Value::Null, Value::Number),
        );
    }

    report.counts.insert(
        "examples".to_owned(),
        Value::from(u64::try_from(dataset.examples.len()).unwrap_or(u64::MAX)),
    );
    for (split, rows) in &by_split {
        report.counts.insert(
            format!("split_{split}"),
            Value::from(u64::try_from(rows.len()).unwrap_or(u64::MAX)),
        );
    }
    for kind in KINDS {
        let count = dataset
            .examples
            .iter()
            .filter(|example| example.kind == kind)
            .count();
        report.counts.insert(
            format!("kind_{kind}"),
            Value::from(u64::try_from(count).unwrap_or(u64::MAX)),
        );
    }
    if let Some(_catalog) = catalog {
        let covered: BTreeSet<String> = dataset
            .examples
            .iter()
            .filter(|example| example.split == "test")
            .filter_map(|example| example.expected.clone())
            .filter(|expected| !expected.is_empty())
            .collect();
        let missing: Vec<String> = names
            .iter()
            .filter(|name| !covered.contains(*name))
            .cloned()
            .collect();
        report.counts.insert(
            "test_skill_coverage".to_owned(),
            Value::String(format!("{}/{}", covered.len(), names.len())),
        );
        if !missing.is_empty() {
            let listed = missing
                .iter()
                .take(10)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ");
            report.warnings.push(format!(
                "{} skills have no test positive: {listed}",
                missing.len()
            ));
        }
    }
    report
}

fn contains_bounded(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return haystack.is_empty();
    }
    let mut offset = 0_usize;
    while let Some(relative) = haystack[offset..].find(needle) {
        let start = offset + relative;
        let end = start + needle.len();
        let left_ok = haystack[..start]
            .chars()
            .next_back()
            .is_none_or(|character| !character.is_ascii_alphanumeric());
        let right_ok = haystack[end..]
            .chars()
            .next()
            .is_none_or(|character| !character.is_ascii_alphanumeric());
        if left_ok && right_ok {
            return true;
        }
        offset = end;
        if offset >= haystack.len() {
            break;
        }
    }
    false
}

/// Three-way routing decision: selected skill, explicit abstention, or unknown.
#[derive(Clone, Debug)]
pub struct Decision {
    /// Selected catalog skill.
    pub selected: Option<String>,
    /// Explicit abstention flag.
    pub abstained: bool,
    /// Hallucinated or unparseable raw output.
    pub unknown: Option<String>,
    /// Top three `(name, rounded score)` pairs.
    pub scores: Vec<(String, f64)>,
}

impl PartialEq for Decision {
    fn eq(&self, other: &Self) -> bool {
        self.selected == other.selected
            && self.abstained == other.abstained
            && self.unknown == other.unknown
    }
}

impl Decision {
    /// Construct a selection decision.
    pub fn selected(name: impl Into<String>) -> Self {
        Self {
            selected: Some(name.into()),
            abstained: false,
            unknown: None,
            scores: Vec::new(),
        }
    }

    /// Construct an abstention decision.
    pub fn abstained(scores: Vec<(String, f64)>) -> Self {
        Self {
            selected: None,
            abstained: true,
            unknown: None,
            scores,
        }
    }

    /// Construct an unknown decision.
    pub fn unknown(raw: impl Into<String>, scores: Vec<(String, f64)>) -> Self {
        Self {
            selected: None,
            abstained: false,
            unknown: Some(raw.into()),
            scores,
        }
    }

    /// Outcome label used by confusion accounting.
    pub fn outcome_label(&self) -> String {
        if self.unknown.is_some() {
            "UNKNOWN".to_owned()
        } else {
            self.selected.clone().unwrap_or_else(|| "NONE".to_owned())
        }
    }
}

/// Anything that maps `(query, catalog)` to a [`Decision`].
pub trait Selector {
    /// Produce a decision for one request.
    fn select(&self, query: &str, catalog: &SkillCatalog) -> Decision;
}

/// Adapter turning a closure into a [`Selector`].
pub struct ClosureSelector<F>(pub F);

impl<F> Selector for ClosureSelector<F>
where
    F: Fn(&str, &SkillCatalog) -> Decision,
{
    fn select(&self, query: &str, catalog: &SkillCatalog) -> Decision {
        (self.0)(query, catalog)
    }
}

#[derive(Debug)]
struct IndexData {
    names: Vec<String>,
    lengths: Vec<usize>,
    postings: HashMap<String, Vec<(usize, usize)>>,
    idf: HashMap<String, f64>,
    avg: f64,
    first: Vec<String>,
}

#[derive(Debug)]
struct CachedIndex {
    entries: Vec<SkillEntry>,
    fields: Vec<String>,
    index: Arc<IndexData>,
}

/// Deterministic BM25 router with calibrated abstention.
pub struct LexicalSelector {
    /// Fields visible to the router.
    pub fields: Vec<String>,
    /// Abstention threshold.
    pub threshold: f64,
    /// Relative margin to the runner-up.
    pub margin: f64,
    /// BM25 term-frequency saturation.
    pub k1: f64,
    /// BM25 length normalization.
    pub b: f64,
    cache: Mutex<Vec<CachedIndex>>,
}

// The cache is internal memoization state; keep it out of Debug output.
#[allow(clippy::missing_fields_in_debug)]
impl std::fmt::Debug for LexicalSelector {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LexicalSelector")
            .field("fields", &self.fields)
            .field("threshold", &self.threshold)
            .field("margin", &self.margin)
            .field("k1", &self.k1)
            .field("b", &self.b)
            .finish()
    }
}

impl Clone for LexicalSelector {
    fn clone(&self) -> Self {
        Self {
            fields: self.fields.clone(),
            threshold: self.threshold,
            margin: self.margin,
            k1: self.k1,
            b: self.b,
            cache: Mutex::new(Vec::new()),
        }
    }
}

impl PartialEq for LexicalSelector {
    fn eq(&self, other: &Self) -> bool {
        self.fields == other.fields
            && self.threshold == other.threshold
            && self.margin == other.margin
            && self.k1 == other.k1
            && self.b == other.b
    }
}

impl Default for LexicalSelector {
    fn default() -> Self {
        Self::new(vec!["name".to_owned(), "description".to_owned()], 0.0, 0.0)
    }
}

impl LexicalSelector {
    /// Construct a selector with the reference BM25 parameters.
    pub fn new(fields: Vec<String>, threshold: f64, margin: f64) -> Self {
        Self {
            fields,
            threshold,
            margin,
            k1: 1.2,
            b: 0.75,
            cache: Mutex::new(Vec::new()),
        }
    }

    fn index_for(&self, catalog: &SkillCatalog) -> Arc<IndexData> {
        {
            let cache = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(found) = cache
                .iter()
                .rev()
                .find(|entry| entry.fields == self.fields && entry.entries == catalog.entries)
            {
                return Arc::clone(&found.index);
            }
        }
        let built = Arc::new(self.build_index(catalog));
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cache.len() >= 16 {
            cache.clear();
        }
        cache.push(CachedIndex {
            entries: catalog.entries.clone(),
            fields: self.fields.clone(),
            index: Arc::clone(&built),
        });
        built
    }

    fn build_index(&self, catalog: &SkillCatalog) -> IndexData {
        let names: Vec<String> = catalog
            .entries
            .iter()
            .map(|entry| entry.name.clone())
            .collect();
        let mut lengths = Vec::with_capacity(catalog.entries.len());
        let mut postings: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
        for (index, entry) in catalog.entries.iter().enumerate() {
            let mut parts: Vec<String> = Vec::new();
            if self.fields.iter().any(|field| field.as_str() == "name") {
                parts.push(entry.name.replace('-', " "));
            }
            if self
                .fields
                .iter()
                .any(|field| field.as_str() == "description")
            {
                parts.push(entry.description.clone());
            }
            if self.fields.iter().any(|field| field.as_str() == "category") {
                parts.push(entry.category.replace('-', " "));
            }
            if self.fields.iter().any(|field| field.as_str() == "body") {
                parts.push(entry.body.clone());
            }
            let tokens = tokenize(&parts.join(" "));
            lengths.push(tokens.len());
            let mut counts: Vec<(String, usize)> = Vec::new();
            for token in tokens {
                if let Some(position) = counts
                    .iter()
                    .position(|entry| entry.0.as_str() == token.as_str())
                {
                    counts[position].1 += 1;
                } else {
                    counts.push((token, 1));
                }
            }
            for (term, count) in counts {
                postings.entry(term).or_default().push((index, count));
            }
        }
        let count = names.len();
        let divisor = (if count == 0 { 1 } else { count }) as f64;
        let total_length: u64 = lengths
            .iter()
            .map(|length| u64::try_from(*length).unwrap_or(u64::MAX))
            .sum();
        let avg = total_length as f64 / divisor;
        let mut idf = HashMap::new();
        let n_f = count as f64;
        for (term, rows) in &postings {
            let rows_f = rows.len() as f64;
            idf.insert(
                term.clone(),
                (1.0 + (n_f - rows_f + 0.5) / (rows_f + 0.5)).ln(),
            );
        }
        let mut first = names.clone();
        first.sort();
        first.truncate(3);
        IndexData {
            names,
            lengths,
            postings,
            idf,
            avg,
            first,
        }
    }

    fn rank_full(&self, query: &str, index: &IndexData) -> Vec<(String, f64)> {
        let mut scores = vec![0.0_f64; index.names.len()];
        for term in tokenize(query) {
            let Some(rows) = index.postings.get(&term) else {
                continue;
            };
            let idf = index.idf.get(&term).copied().unwrap_or(0.0);
            for &(document, frequency) in rows {
                let f = frequency as f64;
                let length = index.lengths[document] as f64;
                scores[document] += idf * f * (self.k1 + 1.0)
                    / (f + self.k1 * (1.0 - self.b + self.b * length / index.avg));
            }
        }
        let mut ranked: Vec<(String, f64)> = index.names.iter().cloned().zip(scores).collect();
        sort_rank(&mut ranked);
        ranked
    }

    fn rank_partial(&self, query: &str, index: &IndexData) -> Vec<(String, f64)> {
        let count = index.names.len();
        let mut scores = vec![0.0_f64; count];
        let mut touched = vec![false; count];
        let mut order = Vec::new();
        for term in tokenize(query) {
            let Some(rows) = index.postings.get(&term) else {
                continue;
            };
            let idf = index.idf.get(&term).copied().unwrap_or(0.0);
            for &(document, frequency) in rows {
                if !touched[document] {
                    touched[document] = true;
                    order.push(document);
                }
                let f = frequency as f64;
                let length = index.lengths[document] as f64;
                scores[document] += idf * f * (self.k1 + 1.0)
                    / (f + self.k1 * (1.0 - self.b + self.b * length / index.avg));
            }
        }
        let mut ranked: Vec<(String, f64)> = order
            .into_iter()
            .map(|document| (index.names[document].clone(), scores[document]))
            .collect();
        if ranked.len() < 3 {
            for name in &index.first {
                if !ranked
                    .iter()
                    .any(|(existing, _)| existing.as_str() == name.as_str())
                {
                    ranked.push((name.clone(), 0.0));
                }
            }
        }
        sort_rank(&mut ranked);
        ranked
    }

    /// Full ranked scores for every catalog entry.
    pub fn scores(&self, query: &str, catalog: &SkillCatalog) -> Vec<(String, f64)> {
        let index = self.index_for(catalog);
        self.rank_full(query, &index)
    }

    /// Rank entries using the reference partial optimization when applicable.
    pub fn rank(&self, query: &str, catalog: &SkillCatalog) -> Vec<(String, f64)> {
        let index = self.index_for(catalog);
        if self.k1.to_bits() == 1.2_f64.to_bits() && self.b.to_bits() == 0.75_f64.to_bits() {
            self.rank_partial(query, &index)
        } else {
            self.rank_full(query, &index)
        }
    }

    /// Convert a ranked list into a three-way decision.
    pub fn decide(&self, ranked: &[(String, f64)]) -> Decision {
        let top: Vec<(String, f64)> = ranked
            .iter()
            .take(3)
            .map(|(name, score)| (name.clone(), round_f64(*score, 4)))
            .collect();
        if ranked.is_empty() || ranked[0].1 <= 0.0 {
            return Decision::abstained(top);
        }
        let best = ranked[0].0.clone();
        let first = ranked[0].1;
        let second = ranked.get(1).map_or(0.0, |entry| entry.1);
        if first < self.threshold || (first - second) / first < self.margin {
            return Decision::abstained(top);
        }
        Decision {
            selected: Some(best),
            abstained: false,
            unknown: None,
            scores: top,
        }
    }

    /// Select a skill or abstain for one query.
    pub fn select(&self, query: &str, catalog: &SkillCatalog) -> Decision {
        let ranked = self.rank(query, catalog);
        self.decide(&ranked)
    }
}

impl Selector for LexicalSelector {
    fn select(&self, query: &str, catalog: &SkillCatalog) -> Decision {
        LexicalSelector::select(self, query, catalog)
    }
}

pub(crate) fn sort_rank(ranked: &mut [(String, f64)]) {
    ranked.sort_by(|left, right| match right.1.partial_cmp(&left.1) {
        Some(Ordering::Equal) | None => left.0.cmp(&right.0),
        Some(ordering) => ordering,
    });
}

/// Calibrate abstention threshold and margin on the dev split only.
pub fn calibrate_lexical(dev: &RoutingDataset, catalog: &SkillCatalog) -> Result<LexicalSelector> {
    let fields = vec!["name".to_owned(), "description".to_owned()];
    let margins = [0.0, 0.05, 0.1, 0.2, 0.3];
    calibrate_lexical_with(dev, catalog, &fields, None, &margins)
}

/// Calibration variant accepting explicit fields, thresholds, and margins.
pub fn calibrate_lexical_with(
    dev: &RoutingDataset,
    catalog: &SkillCatalog,
    fields: &[String],
    thresholds: Option<&[f64]>,
    margins: &[f64],
) -> Result<LexicalSelector> {
    if dev.examples.is_empty() || dev.examples.iter().any(|example| example.split != "dev") {
        return Err(FactoryError::Value(
            "calibration requires a nonempty dev split only".to_owned(),
        ));
    }
    let mut base = LexicalSelector::new(fields.to_vec(), 0.0, 0.0);
    let negatives = dev
        .examples
        .iter()
        .filter(|example| example.expected.is_none())
        .count();
    let positives = dev.examples.len() - negatives;
    let mut rows: Vec<(f64, f64, bool, bool)> = Vec::new();
    for example in &dev.examples {
        let ranked = base.scores(&example.query, catalog);
        if ranked.is_empty() || ranked[0].1 <= 0.0 {
            continue;
        }
        let name = &ranked[0].0;
        let top = ranked[0].1;
        let second = ranked.get(1).map_or(0.0, |entry| entry.1);
        rows.push((
            top,
            (top - second) / top,
            example.expected.as_deref() == Some(name.as_str()),
            example.expected.is_none(),
        ));
    }
    rows.sort_by(|left, right| {
        compare_f64_desc(left.0, right.0)
            .then_with(|| compare_f64_desc(left.1, right.1))
            .then_with(|| right.2.cmp(&left.2))
            .then_with(|| right.3.cmp(&left.3))
    });

    let mut grid: Vec<f64> = Vec::new();
    if let Some(thresholds) = thresholds {
        for &threshold in thresholds {
            if !grid.contains(&threshold) {
                grid.push(threshold);
            }
        }
    } else {
        grid.push(0.0);
        for row in &rows {
            if !grid.contains(&row.0) {
                grid.push(row.0);
            }
        }
        if let Some(first) = rows.first() {
            let next = f64::from_bits(first.0.to_bits().wrapping_add(1));
            if !grid.contains(&next) {
                grid.push(next);
            }
        }
    }
    if grid.is_empty()
        || margins.is_empty()
        || grid
            .iter()
            .chain(margins.iter())
            .any(|value| !value.is_finite())
    {
        return Err(FactoryError::Value(
            "calibration grids must be nonempty and finite".to_owned(),
        ));
    }
    grid.sort_by(|left, right| compare_f64_desc(*left, *right));

    let negatives_i = i64::try_from(negatives).unwrap_or(i64::MAX);
    let positives_i = i64::try_from(positives).unwrap_or(i64::MAX);
    let mut best_key: Option<(i64, i64, f64, f64)> = None;
    let mut threshold = 0.0;
    let mut margin = 0.0;
    for &candidate_margin in margins {
        let mut index = 0_usize;
        let mut hits = 0_i64;
        let mut abstained = negatives_i;
        for &candidate_threshold in &grid {
            while index < rows.len() && rows[index].0 >= candidate_threshold {
                let (_, gap, correct, negative) = rows[index];
                index += 1;
                if gap >= candidate_margin {
                    if correct {
                        hits += 1;
                    }
                    if negative {
                        abstained -= 1;
                    }
                }
            }
            let total = hits + abstained;
            let balanced = if positives > 0 && negatives > 0 {
                hits * negatives_i + abstained * positives_i
            } else {
                total
            };
            let key = (balanced, total, -candidate_threshold, -candidate_margin);
            let better = best_key
                .as_ref()
                .is_none_or(|current| key_greater(&key, current));
            if better {
                best_key = Some(key);
                threshold = candidate_threshold;
                margin = candidate_margin;
            }
        }
    }
    base.threshold = threshold;
    base.margin = margin;
    Ok(base)
}

fn compare_f64_desc(left: f64, right: f64) -> Ordering {
    right.partial_cmp(&left).unwrap_or(Ordering::Equal)
}

fn key_greater(left: &(i64, i64, f64, f64), right: &(i64, i64, f64, f64)) -> bool {
    if left.0 != right.0 {
        return left.0 > right.0;
    }
    if left.1 != right.1 {
        return left.1 > right.1;
    }
    match left.2.partial_cmp(&right.2) {
        Some(Ordering::Greater) => true,
        Some(Ordering::Less) | None => false,
        Some(Ordering::Equal) => left.3 > right.3,
    }
}

/// Whether a selector decision matches the example label.
pub fn is_correct(example: &RoutingExample, decision: &Decision) -> bool {
    if decision.unknown.is_some() {
        return false;
    }
    match &example.expected {
        None => decision.abstained && decision.selected.is_none(),
        Some(expected) => decision.selected.as_deref() == Some(expected.as_str()),
    }
}

/// Run a selector over every example in order.
pub fn decide_all(
    dataset: &RoutingDataset,
    catalog: &SkillCatalog,
    selector: &dyn Selector,
) -> Vec<Decision> {
    dataset
        .examples
        .iter()
        .map(|example| selector.select(&example.query, catalog))
        .collect()
}
