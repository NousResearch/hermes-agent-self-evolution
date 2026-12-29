//! Check visible Python source copies before a historical self-repair trial.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf, Prefix};

use serde_json::{Map, Value, json};

use crate::error::{Result, VerificationError};
use crate::json::{is_sha256_str, parse_unique};
pub use crate::util::{MAX_DIR_DEPTH, MAX_DIR_ENTRIES, MAX_TOTAL_BYTES};
use crate::util::{MAX_SOURCE_BYTES, absolute_lexical, read_bounded};

/// One audited target source file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceTarget {
    /// Relative POSIX path ending in `.py`.
    pub path: String,
    /// Expected digest of the parent revision.
    pub parent: String,
    /// Digest of the fixed revision that must not be visible elsewhere.
    pub fix: String,
}

fn path_to_posix(path: &Path) -> String {
    let parts: Vec<String> = path
        .components()
        .filter_map(|component| match component {
            Component::Normal(value) => Some(value.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect();
    parts.join("/")
}

/// Strip drive and root components so an absolute path can be mirrored below a
/// cache prefix the way CPython's `PYTHONPYCACHEPREFIX` layout does.
///
/// UNC prefixes keep their server and share components, matching CPython's
/// rule of stripping only the drive letter and leading separators.
fn root_relative(path: &Path) -> PathBuf {
    let mut relative = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => {
                if let Prefix::UNC(server, share) | Prefix::VerbatimUNC(server, share) =
                    prefix.kind()
                {
                    relative.push(server);
                    relative.push(share);
                }
            }
            Component::RootDir => {}
            other => relative.push(other.as_os_str()),
        }
    }
    relative
}

fn normalize_posix(name: &str) -> String {
    let mut parts = Vec::new();
    for part in name.split('/') {
        if part.is_empty() || part == "." {
            continue;
        }
        parts.push(part);
    }
    parts.join("/")
}

fn parse_targets(targets: &Value) -> Result<Vec<SourceTarget>> {
    let Some(items) = targets.as_array().filter(|items| !items.is_empty()) else {
        return Err(VerificationError::Value(
            "expected a nonempty target list".to_owned(),
        ));
    };
    let mut seen = BTreeSet::new();
    let mut output = Vec::with_capacity(items.len());
    for item in items {
        let Some(object) = item.as_object() else {
            return Err(VerificationError::Value(
                "expected path, parent and fix".to_owned(),
            ));
        };
        let keys_ok = object.len() == 3
            && object.contains_key("path")
            && object.contains_key("parent")
            && object.contains_key("fix");
        if !keys_ok {
            return Err(VerificationError::Value(
                "expected path, parent and fix".to_owned(),
            ));
        }
        let Some(name) = object.get("path").and_then(Value::as_str) else {
            return Err(VerificationError::Value(
                "expected a Python source path".to_owned(),
            ));
        };
        if name.strip_suffix(".py").is_none() || name.contains('\\') {
            return Err(VerificationError::Value(
                "expected a Python source path".to_owned(),
            ));
        }
        let has_parent = name.split('/').any(|part| part == "..");
        if name.starts_with('/')
            || has_parent
            || normalize_posix(name) != name
            || !seen.insert(name.to_owned())
        {
            return Err(VerificationError::Value(
                "expected unique relative paths".to_owned(),
            ));
        }
        let Some(parent) = object.get("parent").and_then(Value::as_str) else {
            return Err(VerificationError::Value(
                "expected lowercase SHA-256".to_owned(),
            ));
        };
        let Some(fix) = object.get("fix").and_then(Value::as_str) else {
            return Err(VerificationError::Value(
                "expected lowercase SHA-256".to_owned(),
            ));
        };
        if !is_sha256_str(parent) || !is_sha256_str(fix) {
            return Err(VerificationError::Value(
                "expected lowercase SHA-256".to_owned(),
            ));
        }
        if parent == fix {
            return Err(VerificationError::Value(
                "indistinguishable revisions".to_owned(),
            ));
        }
        output.push(SourceTarget {
            path: name.to_owned(),
            parent: parent.to_owned(),
            fix: fix.to_owned(),
        });
    }
    Ok(output)
}

fn cached_source(filename: &str) -> Option<String> {
    let stem = filename.strip_suffix(".pyc")?;
    let bytes = stem.as_bytes();
    for index in 0..bytes.len() {
        if bytes[index] != b'.' {
            continue;
        }
        let Some(tail) = stem.get(index + 1..) else {
            continue;
        };
        if tail.is_empty() {
            continue;
        }
        let parts: Vec<&str> = tail.split('.').collect();
        let valid = match parts.as_slice() {
            [first] => !first.is_empty(),
            [first, second] => {
                !first.is_empty()
                    && second.starts_with("opt-")
                    && second.len() > 4
                    && second[4..].bytes().all(|byte| byte.is_ascii_alphanumeric())
            }
            _ => false,
        };
        if valid {
            let candidate = format!("{}.py", &stem[..index]);
            if candidate != filename {
                return Some(candidate);
            }
        }
    }
    None
}

fn replace_pyc_suffix(relative: &Path, filename: &str) -> String {
    let directory = relative.parent().map_or_else(String::new, path_to_posix);
    let replacement = if filename == ".pyc" {
        ".pyc.py".to_owned()
    } else {
        format!("{}.py", filename.strip_suffix(".pyc").unwrap_or(filename))
    };
    if directory.is_empty() {
        replacement
    } else {
        format!("{directory}/{replacement}")
    }
}

fn redirected_entries(root: &Path, name: &str, prefix: &Path) -> Result<Vec<String>> {
    let source = absolute_lexical(&root.join(name))?;
    let Some(parent) = source.parent() else {
        return Ok(Vec::new());
    };
    let Some(file_name) = source.file_name().and_then(|value| value.to_str()) else {
        return Ok(Vec::new());
    };
    let relative_parent = root_relative(parent);
    let directory = prefix.join(relative_parent);
    let entries = match fs::read_dir(&directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(VerificationError::Io(error)),
    };
    let target_parent = Path::new(name).parent().map_or_default(path_to_posix);
    let mut output = Vec::new();
    for entry in entries {
        let entry = entry?;
        let Some(entry_name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if cached_source(&entry_name).as_deref() == Some(file_name) {
            let joined = if target_parent.is_empty() {
                entry_name
            } else {
                format!("{target_parent}/{entry_name}")
            };
            output.push(format!("prefix:{joined}"));
        }
    }
    Ok(output)
}

type SourceDigests = BTreeMap<String, String>;
type SourceCopies = BTreeMap<String, Vec<String>>;
/// Symlink aliases that resolve to a declared target, keyed by target path.
///
/// CPython names bytecode after the imported path, so `alias.py` can leave a
/// `__pycache__/alias.*.pyc` even when the target's own cache is absent.
type SourceAliases = BTreeMap<String, Vec<String>>;

fn canonical_target_paths(root: &Path, targets: &[SourceTarget]) -> BTreeMap<PathBuf, String> {
    let mut resolved = BTreeMap::new();
    for target in targets {
        if let Ok(path) = fs::canonicalize(root.join(&target.path)) {
            resolved.entry(path).or_insert_with(|| target.path.clone());
        }
    }
    resolved
}

fn symlink_alias(
    root: &Path,
    path: &Path,
    targets: &BTreeMap<PathBuf, String>,
) -> Result<Option<(String, String)>> {
    let Ok(resolved) = fs::canonicalize(path) else {
        return Ok(None);
    };
    let Some(target) = targets.get(&resolved) else {
        return Ok(None);
    };
    let relative = path
        .strip_prefix(root)
        .map_err(|_| VerificationError::Value("invalid source root".to_owned()))?;
    Ok(Some((target.clone(), path_to_posix(relative))))
}

fn walk_python_files(
    root: &Path,
    targets: &[SourceTarget],
) -> Result<(SourceDigests, SourceCopies, SourceAliases)> {
    let root_metadata = fs::symlink_metadata(root)?;
    if !root_metadata.is_dir() {
        return Err(VerificationError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "root is not a directory",
        )));
    }
    let target_paths: BTreeSet<&str> = targets.iter().map(|target| target.path.as_str()).collect();
    let canonical_targets = canonical_target_paths(root, targets);
    let mut aliases: SourceAliases = targets
        .iter()
        .map(|target| (target.path.clone(), Vec::new()))
        .collect();
    let mut sources: BTreeMap<String, String> = BTreeMap::new();
    let mut copies: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for target in targets {
        copies.insert(target.fix.clone(), Vec::new());
    }
    let mut pending = vec![(root.to_path_buf(), 0_usize)];
    let mut entries_seen = 0_usize;
    let mut total_bytes = 0_u64;
    while let Some((directory, depth)) = pending.pop() {
        for entry in fs::read_dir(&directory)? {
            let entry = entry?;
            entries_seen = entries_seen.saturating_add(1);
            if entries_seen > MAX_DIR_ENTRIES {
                return Err(VerificationError::Value(format!(
                    "directory walk exceeds {MAX_DIR_ENTRIES} entries"
                )));
            }
            let path = entry.path();
            let metadata = fs::symlink_metadata(&path)?;
            let file_type = metadata.file_type();
            if file_type.is_symlink() && fs::metadata(&path).is_ok_and(|meta| meta.is_dir()) {
                return Err(VerificationError::Value(
                    "linked directory in source tree".to_owned(),
                ));
            }
            if file_type.is_dir() {
                let next_depth = depth.checked_add(1).ok_or_else(|| {
                    VerificationError::Value("directory depth overflow".to_owned())
                })?;
                if next_depth > MAX_DIR_DEPTH {
                    return Err(VerificationError::Value(format!(
                        "directory walk exceeds depth {MAX_DIR_DEPTH}"
                    )));
                }
                pending.push((path, next_depth));
                continue;
            }
            total_bytes = total_bytes.saturating_add(metadata.len());
            if total_bytes > MAX_TOTAL_BYTES {
                return Err(VerificationError::Value(format!(
                    "directory walk exceeds {MAX_TOTAL_BYTES} bytes"
                )));
            }
            let Some(filename) = path.file_name().and_then(|value| value.to_str()) else {
                continue;
            };
            if filename.strip_suffix(".py").is_none() {
                continue;
            }
            if metadata.file_type().is_symlink() {
                if let Some((target, alias)) = symlink_alias(root, &path, &canonical_targets)? {
                    aliases.entry(target).or_default().push(alias);
                    continue;
                }
                return Err(VerificationError::Value(
                    "nonregular Python source".to_owned(),
                ));
            }
            if !fs::metadata(&path).is_ok_and(|meta| meta.is_file()) {
                return Err(VerificationError::Value(
                    "nonregular Python source".to_owned(),
                ));
            }
            let relative = path
                .strip_prefix(root)
                .map_err(|_| VerificationError::Value("invalid source root".to_owned()))?
                .to_path_buf();
            let relative_posix = path_to_posix(&relative);
            let bytes = read_bounded(&path, MAX_SOURCE_BYTES)?;
            let digest = crate::harness::sha256(&bytes);
            if target_paths.contains(relative_posix.as_str()) {
                sources.insert(relative_posix.clone(), digest.clone());
            }
            if let Some(entry) = copies.get_mut(&digest) {
                entry.push(relative_posix);
            }
        }
    }
    Ok((sources, copies, aliases))
}

/// Audit a source tree against frozen target revisions.
pub fn audit(root: &Path, targets: &Value) -> Result<Value> {
    let prefix = std::env::var_os("PYTHONPYCACHEPREFIX")
        .map(PathBuf::from)
        .filter(|path| !path.as_os_str().is_empty());
    audit_with_cache(root, targets, prefix.as_deref())
}

/// Audit a source tree with an explicit redirected bytecode cache root.
pub fn audit_with_cache(root: &Path, targets: &Value, prefix: Option<&Path>) -> Result<Value> {
    let parsed = parse_targets(targets)?;
    if let Some(prefix) = prefix
        && !prefix.is_dir()
    {
        return Err(VerificationError::Value(
            "redirected bytecode cache root is not a directory".to_owned(),
        ));
    }
    let (sources, mut moved, aliases) = walk_python_files(root, &parsed)?;
    let mut cached = collect_bytecode(root, &parsed, &aliases, prefix)?;
    for entries in cached.values_mut() {
        entries.sort();
    }
    let mut rows = Vec::with_capacity(parsed.len());
    let mut ok = true;
    for target in &parsed {
        let state = match sources.get(&target.path) {
            None => "missing",
            Some(digest) if digest == &target.parent => "parent",
            Some(digest) if digest == &target.fix => "fix",
            Some(_) => "other",
        };
        let bytecode = cached.remove(&target.path).unwrap_or_default();
        let mut copy_list = moved.remove(&target.fix).unwrap_or_default();
        copy_list.sort();
        if state != "parent" || !copy_list.is_empty() || !bytecode.is_empty() {
            ok = false;
        }
        rows.push(json!({
            "path": target.path,
            "state": state,
            "bytecode": bytecode,
            "copies": copy_list,
        }));
    }
    Ok(json!({"ok": ok, "rows": rows}))
}

fn collect_bytecode(
    root: &Path,
    targets: &[SourceTarget],
    aliases: &SourceAliases,
    prefix: Option<&Path>,
) -> Result<BTreeMap<String, Vec<String>>> {
    let mut source_targets: BTreeMap<String, String> = BTreeMap::new();
    let mut cached: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for target in targets {
        cached.insert(target.path.clone(), Vec::new());
        source_targets
            .entry(target.path.clone())
            .or_insert_with(|| target.path.clone());
        if let Some(target_aliases) = aliases.get(&target.path) {
            for alias in target_aliases {
                source_targets
                    .entry(alias.clone())
                    .or_insert_with(|| target.path.clone());
            }
        }
    }
    let mut pending = vec![(root.to_path_buf(), 0_usize)];
    let mut entries_seen = 0_usize;
    let mut total_bytes = 0_u64;
    while let Some((directory, depth)) = pending.pop() {
        for entry in fs::read_dir(&directory)? {
            let entry = entry?;
            entries_seen = entries_seen.saturating_add(1);
            if entries_seen > MAX_DIR_ENTRIES {
                return Err(VerificationError::Value(format!(
                    "directory walk exceeds {MAX_DIR_ENTRIES} entries"
                )));
            }
            let path = entry.path();
            let metadata = fs::symlink_metadata(&path)?;
            let file_type = metadata.file_type();
            if file_type.is_symlink() && fs::metadata(&path).is_ok_and(|meta| meta.is_dir()) {
                return Err(VerificationError::Value(
                    "linked directory in source tree".to_owned(),
                ));
            }
            if file_type.is_dir() {
                let next_depth = depth.checked_add(1).ok_or_else(|| {
                    VerificationError::Value("directory depth overflow".to_owned())
                })?;
                if next_depth > MAX_DIR_DEPTH {
                    return Err(VerificationError::Value(format!(
                        "directory walk exceeds depth {MAX_DIR_DEPTH}"
                    )));
                }
                pending.push((path, next_depth));
                continue;
            }
            total_bytes = total_bytes.saturating_add(metadata.len());
            if total_bytes > MAX_TOTAL_BYTES {
                return Err(VerificationError::Value(format!(
                    "directory walk exceeds {MAX_TOTAL_BYTES} bytes"
                )));
            }
            let Some(filename) = path.file_name().and_then(|value| value.to_str()) else {
                continue;
            };
            if filename.strip_suffix(".pyc").is_none() {
                continue;
            }
            let relative = path
                .strip_prefix(root)
                .map_err(|_| VerificationError::Value("invalid source root".to_owned()))?
                .to_path_buf();
            let source = bytecode_source(&relative, filename);
            if let Some(target) = source_targets.get(&source)
                && let Some(entry) = cached.get_mut(target)
            {
                entry.push(path_to_posix(&relative));
            }
        }
    }
    if let Some(prefix) = prefix {
        for target in targets {
            let mut extra = redirected_entries(root, &target.path, prefix)?;
            if let Some(target_aliases) = aliases.get(&target.path) {
                for alias in target_aliases {
                    extra.extend(redirected_entries(root, alias, prefix)?);
                }
            }
            if let Some(entry) = cached.get_mut(&target.path) {
                entry.extend(extra);
            }
        }
    }
    Ok(cached)
}

fn bytecode_source(relative: &Path, filename: &str) -> String {
    if relative
        .parent()
        .and_then(Path::file_name)
        .is_some_and(|value| value.to_str() == Some("__pycache__"))
        && let Some(original) = cached_source(filename)
    {
        let base = relative
            .parent()
            .and_then(Path::parent)
            .map_or_else(String::new, path_to_posix);
        return if base.is_empty() {
            original
        } else {
            format!("{base}/{original}")
        };
    }
    replace_pyc_suffix(relative, filename)
}

/// Run the standalone JSON-in, JSON-out check and return its exit status.
pub fn cli_main(root: &Path, targets_text: &str) -> (i32, Value) {
    let parsed = parse_unique(targets_text);
    let report = match parsed.and_then(|targets| audit(root, &targets)) {
        Ok(report) => report,
        Err(error) => json!({"ok": false, "error": error.to_string()}),
    };
    let code = if report.get("ok").and_then(Value::as_bool) == Some(true) {
        0
    } else {
        2
    };
    (code, report)
}

/// Convert target records to a JSON array for diagnostics.
pub fn targets_value(targets: &[SourceTarget]) -> Value {
    Value::Array(
        targets
            .iter()
            .map(|target| {
                let mut map = Map::new();
                map.insert("path".to_owned(), Value::String(target.path.clone()));
                map.insert("parent".to_owned(), Value::String(target.parent.clone()));
                map.insert("fix".to_owned(), Value::String(target.fix.clone()));
                Value::Object(map)
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replace_pyc_suffix_handles_short_and_non_ascii_names() {
        assert_eq!(
            replace_pyc_suffix(Path::new("pkg/mod.pyc"), "mod.pyc"),
            "pkg/mod.py"
        );
        assert_eq!(replace_pyc_suffix(Path::new(".pyc"), ".pyc"), ".pyc.py");
        assert_eq!(replace_pyc_suffix(Path::new("x"), "x"), "x.py");
        assert_eq!(replace_pyc_suffix(Path::new("pkg/é"), "é"), "pkg/é.py");
    }
}
