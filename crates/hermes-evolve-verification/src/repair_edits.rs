//! Collect edited Python files from a stopped, isolated trial workspace.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::error::{Result, VerificationError};
pub use crate::util::{MAX_DIR_DEPTH, MAX_DIR_ENTRIES, MAX_TOTAL_BYTES};
use crate::util::{permission_bits, read_bounded};

/// Maximum size in bytes of one exported edited file.
pub const MAX_PATCH_BYTES: u64 = 1_000_000;
/// First path component permitted for exported edited files.
pub const ALLOWED_PREFIX: &str = "agent";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FileKind {
    Regular,
    Symlink,
    Special,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct FileInfo {
    pub(crate) mode: u32,
    pub(crate) kind: FileKind,
    pub(crate) size: u64,
}

pub(crate) fn files(root: &Path) -> Result<BTreeMap<PathBuf, FileInfo>> {
    let root_meta = fs::symlink_metadata(root)?;
    if !root_meta.is_dir() {
        return Err(VerificationError::Value("expected a directory".to_owned()));
    }
    let mut result = BTreeMap::new();
    let mut pending = vec![(root.to_path_buf(), 0_usize)];
    let ignored = root.join(".git");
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
            if path == ignored {
                continue;
            }
            let metadata = fs::symlink_metadata(&path)?;
            let file_type = metadata.file_type();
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
            let kind = if file_type.is_symlink() {
                FileKind::Symlink
            } else if file_type.is_file() {
                FileKind::Regular
            } else {
                FileKind::Special
            };
            let relative = path
                .strip_prefix(root)
                .map_err(|_| VerificationError::Value("invalid workspace path".to_owned()))?
                .to_path_buf();
            result.insert(
                relative,
                FileInfo {
                    mode: permission_bits(&metadata),
                    kind,
                    size: metadata.len(),
                },
            );
        }
    }
    Ok(result)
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

fn is_allowed(path: &Path) -> bool {
    let first = path
        .components()
        .next()
        .and_then(|component| match component {
            Component::Normal(name) => Some(name),
            _ => None,
        });
    let prefix_ok = first == Some(OsStr::new(ALLOWED_PREFIX));
    let suffix_ok = path.extension() == Some(OsStr::new("py"));
    prefix_ok && suffix_ok
}

fn rejected_object(rejected: &BTreeMap<&'static str, u64>) -> Value {
    let map: Map<String, Value> = rejected
        .iter()
        .map(|(kind, count)| ((*kind).to_owned(), json!(count)))
        .collect();
    Value::Object(map)
}

fn inventory_rejection() -> Value {
    json!({
        "eligible": false,
        "count": Value::Null,
        "rejected": {"inventory": 1},
    })
}

fn scope(
    names: &BTreeSet<String>,
    before: &BTreeMap<PathBuf, FileInfo>,
) -> Result<BTreeSet<String>> {
    if names.is_empty() {
        return Err(VerificationError::Value(
            "allowed_files must be a nonempty set of source names".to_owned(),
        ));
    }
    let python: BTreeSet<String> = before
        .keys()
        .filter(|path| path.extension() == Some(OsStr::new("py")))
        .map(|path| path_to_posix(path.as_path()))
        .collect();
    if !names.is_subset(&python) {
        return Err(VerificationError::Value(
            "allowed_files must name existing Python files in the snapshot".to_owned(),
        ));
    }
    Ok(names.clone())
}

/// Compare final files against a trusted snapshot and return exportable edits.
pub fn collect(work: &Path, snapshot: &Path) -> Value {
    match collect_scoped(work, snapshot, None) {
        Ok(value) => value,
        Err(_) => inventory_rejection(),
    }
}

/// Compare files against a trusted snapshot under an explicit source scope.
///
/// When `allowed_files` is present, it replaces the default `agent/` Python
/// scope and must name a nonempty set of existing Python files in the
/// snapshot. A scope violation is returned as an error, not as an inventory
/// rejection, because it is a host contract failure rather than an unreadable
/// workspace.
#[allow(clippy::manual_map, clippy::option_if_let_else)]
pub fn collect_scoped(
    work: &Path,
    snapshot: &Path,
    allowed_files: Option<&BTreeSet<String>>,
) -> Result<Value> {
    let Ok(before) = files(snapshot) else {
        return Ok(inventory_rejection());
    };
    let Ok(after) = files(work) else {
        return Ok(inventory_rejection());
    };
    if before.is_empty() || before.values().any(|info| info.kind != FileKind::Regular) {
        return Ok(inventory_rejection());
    }
    let allowed_scope = match allowed_files {
        Some(names) => Some(scope(names, &before)?),
        None => None,
    };
    match compare(work, snapshot, &before, &after, allowed_scope.as_ref()) {
        Ok(value) => Ok(value),
        Err(VerificationError::Io(_)) => Ok(inventory_rejection()),
        Err(error) => Err(error),
    }
}

#[allow(clippy::cognitive_complexity)]
fn compare(
    work: &Path,
    snapshot: &Path,
    before: &BTreeMap<PathBuf, FileInfo>,
    after: &BTreeMap<PathBuf, FileInfo>,
    allowed_scope: Option<&BTreeSet<String>>,
) -> Result<Value> {
    let paths: BTreeSet<PathBuf> = before.keys().chain(after.keys()).cloned().collect();
    let mut rejected: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut patches: BTreeMap<String, String> = BTreeMap::new();
    for path in &paths {
        let allowed = match allowed_scope {
            Some(scope) => scope.contains(&path_to_posix(path)),
            None => is_allowed(path),
        };
        let after_info = after.get(path);
        let before_info = before.get(path);
        if after_info.is_some_and(|info| info.kind == FileKind::Symlink) {
            *rejected.entry("link").or_insert(0) += 1;
        } else if after_info.is_some_and(|info| info.kind != FileKind::Regular) {
            *rejected.entry("special").or_insert(0) += 1;
        } else if after_info.is_none() {
            *rejected.entry("deleted").or_insert(0) += 1;
        } else if before_info.is_none()
            && path.parent().and_then(Path::file_name) == Some(OsStr::new("__pycache__"))
            && path.extension() == Some(OsStr::new("pyc"))
        {
            *rejected.entry("cache_path").or_insert(0) += 1;
        } else if before_info.is_none() {
            *rejected
                .entry(if allowed { "new" } else { "outside" })
                .or_insert(0) += 1;
        } else if let (Some(new_info), Some(old_info)) = (after_info, before_info) {
            if (new_info.mode ^ old_info.mode) & 0o111 != 0 {
                *rejected.entry("mode").or_insert(0) += 1;
            } else if new_info.size > MAX_PATCH_BYTES {
                *rejected.entry("oversize").or_insert(0) += 1;
            } else {
                let work_bytes = read_bounded(&work.join(path), MAX_PATCH_BYTES)?;
                let snapshot_bytes = read_bounded(&snapshot.join(path), MAX_PATCH_BYTES)?;
                if work_bytes == snapshot_bytes {
                    continue;
                }
                if allowed {
                    match String::from_utf8(work_bytes) {
                        Ok(text) => {
                            patches.insert(path_to_posix(path), text);
                        }
                        Err(_) => {
                            *rejected.entry("encoding").or_insert(0) += 1;
                        }
                    }
                } else {
                    *rejected.entry("outside").or_insert(0) += 1;
                }
            }
        }
    }
    if !rejected.is_empty() {
        let rejected_count: u64 = rejected.values().copied().sum();
        let count = u64::try_from(patches.len())
            .unwrap_or(u64::MAX)
            .saturating_add(rejected_count);
        return Ok(json!({
            "eligible": false,
            "count": count,
            "rejected": rejected_object(&rejected),
        }));
    }
    if patches.is_empty() {
        return Ok(json!({
            "eligible": false,
            "count": 0,
            "rejected": {"unchanged": 1},
        }));
    }
    let patches_object: Map<String, Value> = patches
        .iter()
        .map(|(path, text)| (path.clone(), Value::String(text.clone())))
        .collect();
    let count = u64::try_from(patches.len()).unwrap_or(u64::MAX);
    Ok(json!({
        "eligible": true,
        "count": count,
        "patches": patches_object,
    }))
}
