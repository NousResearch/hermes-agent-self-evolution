//! Splitting, parsing, and rendering of skill frontmatter.
//!
//! A skill document is a YAML frontmatter block delimited by `---` lines
//! followed by a Markdown body. The helpers here port the reference
//! implementation one-to-one:
//!
//! - [`split_frontmatter`] splits on the full set of line boundaries that
//!   `str.splitlines` recognises, so CRLF and LF documents behave the same.
//! - [`parse_frontmatter`] returns an empty object for missing, invalid, or
//!   non-mapping YAML, like `yaml.safe_load` followed by a mapping check.
//! - [`skill_search_dirs_with`] keeps search order and de-duplicates entries
//!   without mutating process state.
//!
//! YAML handling differences from PyYAML's `safe_load` are deliberate:
//!
//! - Scalars follow the YAML 1.2 core schema, so `yes` and `on` stay text and
//!   timestamps stay text instead of becoming YAML 1.1 booleans and dates.
//! - Anchors and aliases are resolved by the YAML parser, which applies its
//!   own expansion limits. Merge keys (`<<`) are expanded here with PyYAML's
//!   precedence: explicit keys win, and earlier entries of a merge list win.
//! - Duplicate keys are left to the YAML parser; a parser error makes the
//!   block invalid, otherwise the last value is kept.
//!
//! Conversion into JSON is bounded by a nesting depth and a node count, so a
//! hostile document cannot exhaust the stack or memory.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::path::{Component, Path, PathBuf};

use serde_json::Value;
use serde_yaml_ng::{Mapping, Number, Value as YamlValue};

use crate::error::{Result, TextError};

/// Maximum nesting depth accepted when converting YAML into JSON.
const MAX_DEPTH: usize = 128;
/// Maximum number of JSON nodes produced from one frontmatter block.
const MAX_NODES: usize = 100_000;
/// Maximum directory depth visited when collecting `SKILL.md` files.
const MAX_DIRECTORY_DEPTH: usize = 64;
/// Name of the document that defines a skill directory.
const SKILL_FILE: &str = "SKILL.md";

/// Splits text on the line boundaries that Python's `str.splitlines`
/// recognises: LF, CRLF, CR, VT, FF, FS, GS, RS, NEL, LINE SEPARATOR, and
/// PARAGRAPH SEPARATOR.
///
/// A trailing break does not produce an empty final line.
pub fn split_lines(input: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut skip = 0;
    for (index, character) in input.char_indices() {
        if index >= skip && is_line_break(character) {
            lines.push(&input[start..index]);
            let mut next = index + character.len_utf8();
            if character == '\r' && input[index + 1..].starts_with('\n') {
                // A CRLF pair is a single break; skip the LF on the next pass.
                next += 1;
                skip = next;
            }
            start = next;
        }
    }
    if start < input.len() {
        lines.push(&input[start..]);
    }
    lines
}

/// Reports whether a character ends a line for `str.splitlines` purposes.
fn is_line_break(character: char) -> bool {
    matches!(
        character,
        '\n' | '\r'
            | '\u{000B}'
            | '\u{000C}'
            | '\u{001C}'
            | '\u{001D}'
            | '\u{001E}'
            | '\u{0085}'
            | '\u{2028}'
            | '\u{2029}'
    )
}

/// Splits a skill document into `(frontmatter, body)`.
///
/// Only a line that trims to exactly `---` can open the block, and only such a
/// line closes it. Leading blank lines before the opening fence are skipped,
/// so `---` rules inside the body never split the document. An unclosed block
/// is reported as empty frontmatter with the trimmed document as the body.
pub fn split_frontmatter(raw: &str) -> (String, String) {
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
            let frontmatter = lines[start + 1..index].join("\n").trim().to_owned();
            let body = lines[index + 1..].join("\n").trim().to_owned();
            return (frontmatter, body);
        }
    }
    (String::new(), raw.trim().to_owned())
}

/// Maximum raw frontmatter byte length accepted before YAML parsing.
const MAX_FRONTMATTER_BYTES: usize = 256 * 1024;

/// Rejects YAML anchors, aliases, and merge keys before deserialization so
/// alias expansion cannot allocate unbounded memory prior to structural checks.
fn reject_yaml_aliases_and_merges(input: &str) -> Result<()> {
    if input.len() > MAX_FRONTMATTER_BYTES {
        return Err(TextError::InvalidYaml(format!(
            "frontmatter exceeds maximum size of {MAX_FRONTMATTER_BYTES} bytes"
        )));
    }
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut in_comment = false;
    let mut prev_delim = true;
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_comment {
            if b == b'\n' || b == b'\r' {
                in_comment = false;
                prev_delim = true;
            }
            i += 1;
            continue;
        }
        if in_single {
            if b == b'\'' {
                if bytes.get(i + 1) == Some(&b'\'') {
                    i += 2;
                    continue;
                }
                in_single = false;
                prev_delim = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
                prev_delim = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'#' if prev_delim => {
                in_comment = true;
            }
            b'\'' if prev_delim => {
                in_single = true;
            }
            b'"' if prev_delim => {
                in_double = true;
            }
            b'&' | b'*' if prev_delim => {
                if let Some(&next) = bytes.get(i + 1)
                    && !matches!(next, b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}')
                {
                    return Err(TextError::InvalidYaml(
                        "YAML anchors and aliases are not allowed".to_owned(),
                    ));
                }
                prev_delim = false;
            }
            b'<' if prev_delim && bytes.get(i + 1) == Some(&b'<') => {
                let mut j = i + 2;
                while matches!(bytes.get(j), Some(b' ' | b'\t')) {
                    j += 1;
                }
                if bytes.get(j) == Some(&b':') {
                    return Err(TextError::InvalidYaml(
                        "YAML merge keys are not allowed".to_owned(),
                    ));
                }
                prev_delim = false;
            }
            b' ' | b'\t' | b'\r' | b'\n' | b':' | b',' | b'[' | b']' | b'{' | b'}' | b'-' => {
                prev_delim = true;
            }
            _ => {
                prev_delim = false;
            }
        }
        i += 1;
    }
    Ok(())
}

/// Parses frontmatter YAML into a JSON object.
///
/// Rejects YAML anchors, aliases, and merge keys before deserialization to
/// bound memory usage.
///
/// # Errors
///
/// Returns [`TextError::NotAMapping`] when the document is empty or its root is
/// not a mapping, and [`TextError::InvalidYaml`] when the YAML does not parse,
/// exceeds structural limits, or uses anchors, aliases, or merge keys.
pub fn parse_frontmatter_strict(frontmatter: &str) -> Result<Value> {
    reject_yaml_aliases_and_merges(frontmatter)?;
    let parsed: YamlValue = serde_yaml_ng::from_str(frontmatter)
        .map_err(|error| TextError::InvalidYaml(error.to_string()))?;
    if !matches!(parsed, YamlValue::Mapping(_)) {
        return Err(TextError::NotAMapping);
    }
    let mut converter = Converter::default();
    converter.convert(&parsed, 0)
}

/// Parses frontmatter YAML, returning an empty object when it is missing,
/// invalid, or not a mapping.
pub fn parse_frontmatter(frontmatter: &str) -> Value {
    let empty = Value::Object(serde_json::Map::new());
    parse_frontmatter_strict(frontmatter).unwrap_or(empty)
}

/// Renders a frontmatter field the way the reference implementation formats
/// `str(value or "")`.
///
/// Missing fields, null, `false`, numeric zero, empty strings, and empty
/// containers render as an empty string. Numbers use their plain form and
/// containers use compact JSON text.
pub fn frontmatter_field_text(value: Option<&Value>) -> String {
    let Some(value) = value else {
        return String::new();
    };
    match value {
        Value::Null | Value::Bool(false) => String::new(),
        Value::Number(number) if number_is_zero(number) => String::new(),
        Value::String(text) if text.is_empty() => String::new(),
        Value::Array(items) if items.is_empty() => String::new(),
        Value::Object(entries) if entries.is_empty() => String::new(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// Collapses every whitespace run to a single space and trims the ends.
pub fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Rebuilds a skill document from frontmatter text and an edited body.
///
/// The frontmatter is preserved verbatim (trimmed); only the body changes. An
/// empty frontmatter yields a body-only document.
pub fn reassemble_skill(frontmatter: &str, evolved_body: &str) -> String {
    let body = evolved_body.trim();
    if frontmatter.is_empty() {
        return format!("{body}\n");
    }
    format!("---\n{}\n---\n\n{body}\n", frontmatter.trim())
}

/// Directories searched for skills, in priority order.
///
/// The order is the repository's bundled `skills` directory, its
/// `optional-skills` directory, then `$HERMES_HOME/skills`, which defaults to
/// `~/.hermes/skills`. Duplicates are removed while preserving order.
pub fn skill_search_dirs(repo_path: Option<&Path>) -> Vec<PathBuf> {
    let hermes_home = std::env::var_os("HERMES_HOME").map(PathBuf::from);
    let home_dir = std::env::var_os("HOME").map(PathBuf::from);
    skill_search_dirs_with(repo_path, hermes_home.as_deref(), home_dir.as_deref())
}

/// Environment-free form of [`skill_search_dirs`]: the installation home and
/// user home are passed in instead of read from the process environment.
///
/// `hermes_home` is used as given except for a leading `~`, which is expanded
/// with `home_dir`; an empty value falls back to `<home_dir>/.hermes`. When
/// both are absent only the repository directories are returned.
pub fn skill_search_dirs_with(
    repo_path: Option<&Path>,
    hermes_home: Option<&Path>,
    home_dir: Option<&Path>,
) -> Vec<PathBuf> {
    let mut directories = Vec::new();
    if let Some(repo) = repo_path {
        directories.push(repo.join("skills"));
        directories.push(repo.join("optional-skills"));
    }
    let base = hermes_home
        .filter(|path| !path.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .or_else(|| home_dir.map(|home| home.join(".hermes")));
    if let Some(base) = base {
        directories.push(expand_tilde(&base, home_dir).join("skills"));
    }
    deduplicate(directories)
}

/// Finds a skill's `SKILL.md` by path, directory name, or frontmatter name.
///
/// `repo_path` supplies the bundled search directories and `$HERMES_HOME` the
/// installed one. A leading `~` in `skill_name` is expanded using the user's
/// home directory.
pub fn find_skill(skill_name: &str, repo_path: Option<&Path>) -> Option<PathBuf> {
    let home_dir = std::env::var_os("HOME").map(PathBuf::from);
    let candidate = expand_tilde(Path::new(skill_name), home_dir.as_deref());
    find_skill_in_path(&candidate, skill_name, &skill_search_dirs(repo_path))
}

/// Finds a skill inside an explicit list of search directories.
///
/// Behaves like [`find_skill`] but takes its search directories as an argument
/// and does not expand a leading `~` in `skill_name`.
pub fn find_skill_in(skill_name: &str, search_dirs: &[PathBuf]) -> Option<PathBuf> {
    find_skill_in_path(Path::new(skill_name), skill_name, search_dirs)
}

/// A skill document loaded from disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillDocument {
    /// Path of the `SKILL.md` file that was read.
    pub path: PathBuf,
    /// Full file contents.
    pub raw: String,
    /// YAML text between the frontmatter fences; empty when absent.
    pub frontmatter: String,
    /// Markdown body following the frontmatter.
    pub body: String,
    /// `name` field from the frontmatter, or an empty string.
    pub name: String,
    /// `description` field from the frontmatter, whitespace-collapsed.
    pub description: String,
}

/// Reads a skill document from a `SKILL.md` path or its containing directory.
///
/// # Errors
///
/// Returns [`TextError::Io`] when the file cannot be read.
pub fn load_skill(skill_path: &Path) -> Result<SkillDocument> {
    let path = if skill_path.is_dir() {
        skill_path.join(SKILL_FILE)
    } else {
        skill_path.to_path_buf()
    };
    let raw = std::fs::read_to_string(&path)?;
    let (frontmatter, body) = split_frontmatter(&raw);
    let meta = parse_frontmatter(&frontmatter);
    Ok(SkillDocument {
        path,
        name: frontmatter_field_text(meta.get("name")),
        description: collapse_whitespace(&frontmatter_field_text(meta.get("description"))),
        raw,
        frontmatter,
        body,
    })
}

/// Expands a leading `~` component using `home_dir`.
fn expand_tilde(path: &Path, home_dir: Option<&Path>) -> PathBuf {
    let mut components = path.components();
    let Some(first) = components.next() else {
        return path.to_path_buf();
    };
    match (first, home_dir) {
        (Component::Normal(name), Some(home)) if name == "~" => home.join(components.as_path()),
        _ => path.to_path_buf(),
    }
}

/// Removes duplicate directories, comparing resolved paths when they exist.
fn deduplicate(directories: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut seen = HashSet::new();
    let mut unique = Vec::with_capacity(directories.len());
    for directory in directories {
        let key = if directory.exists() {
            directory
                .canonicalize()
                .unwrap_or_else(|_| directory.clone())
        } else {
            directory.clone()
        };
        if seen.insert(key) {
            unique.push(directory);
        }
    }
    unique
}

/// Returns the installed skills directory, when one can be derived.
fn installed_skills_dir() -> Option<PathBuf> {
    let home_dir = std::env::var_os("HOME").map(PathBuf::from);
    let hermes_home = std::env::var_os("HERMES_HOME")
        .map(PathBuf::from)
        .filter(|path| !path.as_os_str().is_empty());
    let base = hermes_home.or_else(|| home_dir.as_deref().map(|home| home.join(".hermes")))?;
    Some(expand_tilde(&base, home_dir.as_deref()).join("skills"))
}

/// Resolves a possibly relative path against the current directory.
fn absolute(path: &Path) -> PathBuf {
    if path.is_absolute() {
        return path.to_path_buf();
    }
    std::env::current_dir().map_or_else(|_| path.to_path_buf(), |cwd| cwd.join(path))
}

/// Resolves a skill reference, then scans search directories in order.
fn find_skill_in_path(
    candidate: &Path,
    skill_name: &str,
    search_dirs: &[PathBuf],
) -> Option<PathBuf> {
    if candidate.is_file() && candidate.file_name() == Some(OsStr::new(SKILL_FILE)) {
        return Some(candidate.to_path_buf());
    }
    if candidate.is_dir() {
        let entry = candidate.join(SKILL_FILE);
        if entry.is_file() {
            return Some(entry);
        }
    }
    let mut catalog = Vec::new();
    for directory in search_dirs {
        if directory.is_dir() {
            catalog.extend(skill_files(directory));
        }
    }
    let by_directory = catalog.iter().find(|skill_md| {
        skill_md.parent().and_then(Path::file_name) == Some(OsStr::new(skill_name))
    });
    if let Some(skill_md) = by_directory {
        return Some(skill_md.clone());
    }
    catalog.into_iter().find(|skill_md| {
        std::fs::read_to_string(skill_md).is_ok_and(|raw| {
            let (frontmatter, _) = split_frontmatter(&raw);
            frontmatter_field_text(parse_frontmatter(&frontmatter).get("name")) == skill_name
        })
    })
}

/// Collects `SKILL.md` files under `root`, sorted by path.
fn skill_files(root: &Path) -> Vec<PathBuf> {
    let installed = installed_skills_dir();
    let strict_links = installed
        .as_deref()
        .is_some_and(|directory| absolute(directory) == absolute(root));
    let mut files = Vec::new();
    collect_skill_files(root, 0, strict_links, &mut files);
    files.sort();
    files
}

/// Walks a directory tree without following directory links.
///
/// A linked directory is still recognised through its own `SKILL.md`, while a
/// linked `SKILL.md` file is skipped under the installed skills directory.
fn collect_skill_files(
    directory: &Path,
    depth: usize,
    strict_links: bool,
    files: &mut Vec<PathBuf>,
) {
    if depth > MAX_DIRECTORY_DEPTH {
        return;
    }
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    let mut entries: Vec<std::fs::DirEntry> = entries.filter_map(std::result::Result::ok).collect();
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in &entries {
        let is_skill_file = entry.file_name().as_os_str() == OsStr::new(SKILL_FILE);
        let linked = entry.file_type().is_ok_and(|kind| kind.is_symlink());
        if is_skill_file && (!strict_links || !linked) {
            files.push(entry.path());
        }
    }
    for entry in &entries {
        match entry.file_type() {
            Ok(kind) if kind.is_symlink() && strict_links => {
                let mounted = entry.path().join(SKILL_FILE);
                if std::fs::symlink_metadata(&mounted).is_ok_and(|meta| meta.file_type().is_file())
                {
                    files.push(mounted);
                }
            }
            Ok(kind) if kind.is_symlink() => {}
            Ok(kind) if kind.is_dir() => {
                collect_skill_files(&entry.path(), depth + 1, strict_links, files);
            }
            Ok(_) | Err(_) => {}
        }
    }
}

/// Converts one YAML document into JSON while enforcing structural limits.
#[derive(Default)]
struct Converter {
    nodes: usize,
}

impl Converter {
    /// Converts `value`, tracking depth and the number of produced nodes.
    fn convert(&mut self, value: &YamlValue, depth: usize) -> Result<Value> {
        if depth > MAX_DEPTH {
            return Err(TextError::InvalidYaml(format!(
                "nesting exceeds {MAX_DEPTH} levels"
            )));
        }
        self.nodes = self.nodes.saturating_add(1);
        if self.nodes > MAX_NODES {
            return Err(TextError::InvalidYaml(format!(
                "document exceeds {MAX_NODES} values"
            )));
        }
        match value {
            YamlValue::Null => Ok(Value::Null),
            YamlValue::Bool(flag) => Ok(Value::Bool(*flag)),
            YamlValue::Number(number) => Ok(convert_number(number)),
            YamlValue::String(text) => Ok(Value::String(text.clone())),
            YamlValue::Sequence(items) => self.convert_sequence(items, depth),
            YamlValue::Mapping(entries) => self.convert_mapping(entries, depth),
            YamlValue::Tagged(tagged) => self.convert(&tagged.value, depth),
        }
    }

    /// Converts a YAML sequence into a JSON array.
    fn convert_sequence(&mut self, items: &[YamlValue], depth: usize) -> Result<Value> {
        let mut values = Vec::with_capacity(items.len());
        for item in items {
            values.push(self.convert(item, depth + 1)?);
        }
        Ok(Value::Array(values))
    }

    /// Converts a YAML mapping into a JSON object and expands merge keys.
    fn convert_mapping(&mut self, entries: &Mapping, depth: usize) -> Result<Value> {
        let mut object = serde_json::Map::new();
        let mut merges = Vec::new();
        for (key, value) in entries {
            if is_merge_key(key) {
                merges.push(self.convert(value, depth + 1)?);
            } else if let Some(name) = key_to_string(key) {
                object.insert(name, self.convert(value, depth + 1)?);
            }
        }
        for merge in &merges {
            merge_into(&mut object, merge)?;
        }
        Ok(Value::Object(object))
    }
}

/// Converts a YAML number into a JSON number, falling back to null.
fn convert_number(number: &Number) -> Value {
    if let Some(value) = number.as_i64() {
        return Value::from(value);
    }
    if let Some(value) = number.as_u64() {
        return Value::from(value);
    }
    number
        .as_f64()
        .and_then(serde_json::Number::from_f64)
        .map_or(Value::Null, Value::Number)
}

/// Reports whether a key is the YAML merge key `<<`.
fn is_merge_key(key: &YamlValue) -> bool {
    match key {
        YamlValue::String(text) => text == "<<",
        YamlValue::Tagged(tagged) => is_merge_key(&tagged.value),
        _ => false,
    }
}

/// Renders a mapping key as text, dropping keys that cannot be represented.
fn key_to_string(key: &YamlValue) -> Option<String> {
    match key {
        YamlValue::String(text) => Some(text.clone()),
        YamlValue::Bool(flag) => Some(flag.to_string()),
        YamlValue::Number(number) => number_text(number),
        YamlValue::Null => Some("null".to_owned()),
        YamlValue::Tagged(tagged) => key_to_string(&tagged.value),
        YamlValue::Sequence(_) | YamlValue::Mapping(_) => None,
    }
}

/// Renders a YAML number as plain text.
fn number_text(number: &Number) -> Option<String> {
    if let Some(value) = number.as_i64() {
        return Some(format!("{value}"));
    }
    if let Some(value) = number.as_u64() {
        return Some(format!("{value}"));
    }
    number.as_f64().map(|value| format!("{value}"))
}

/// Inserts missing entries from one merge source, keeping existing values.
fn merge_into(object: &mut serde_json::Map<String, Value>, merge: &Value) -> Result<()> {
    match merge {
        Value::Object(source) => {
            insert_missing(object, source);
            Ok(())
        }
        Value::Array(sources) => {
            let mut pending = Vec::with_capacity(sources.len());
            for source in sources {
                let Value::Object(source) = source else {
                    return Err(merge_target_error());
                };
                pending.push(source);
            }
            for source in pending {
                insert_missing(object, source);
            }
            Ok(())
        }
        _ => Err(merge_target_error()),
    }
}

/// Copies every key that is not already present in `object`.
fn insert_missing(
    object: &mut serde_json::Map<String, Value>,
    source: &serde_json::Map<String, Value>,
) {
    for (key, value) in source {
        if let serde_json::map::Entry::Vacant(slot) = object.entry(key.clone()) {
            slot.insert(value.clone());
        }
    }
}

/// Error used for merge keys whose target is not a mapping.
fn merge_target_error() -> TextError {
    TextError::InvalidYaml("expected a mapping for merging".to_owned())
}

/// Reports whether a JSON number is exactly zero.
#[allow(clippy::float_cmp)]
fn number_is_zero(number: &serde_json::Number) -> bool {
    number.as_f64().is_some_and(|value| value == 0.0)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::split_lines;

    #[test]
    fn split_lines_matches_reference_boundaries() {
        assert_eq!(split_lines(""), Vec::<&str>::new());
        assert_eq!(split_lines("\n"), vec![""]);
        assert_eq!(split_lines("a\r\nb\rc\nd"), vec!["a", "b", "c", "d"]);
        assert_eq!(
            split_lines("a\u{0085}b\u{2028}c\u{2029}d\u{000B}e\u{000C}f"),
            vec!["a", "b", "c", "d", "e", "f"]
        );
        assert_eq!(split_lines("a\n\n"), vec!["a", ""]);
    }
}
