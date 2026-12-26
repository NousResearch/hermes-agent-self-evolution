//! Library snapshots, diffs, and guarded snapshot writes.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::error::{ReportError, Result};
use crate::fsutil::{
    atomic_write, expand_tilde, is_symlink, normalize_lexical, path_text, read_capped, resolve_path,
};
use crate::library::types::{Inventory, MovedEntry, SkillEntry, Snapshot, SnapshotDiff};
use crate::limits::{MAX_SNAPSHOT_BYTES, SNAPSHOT_SCHEMA};
use crate::pyjson;

/// Build the serializable snapshot view of an inventory result.
///
/// Decoded skill bodies are excluded from the snapshot view.
pub fn snapshot_view(inventory: &Inventory) -> Snapshot {
    let mut entries = inventory.skills.clone();
    for skill in &mut entries {
        skill.body.clear();
    }
    Snapshot {
        schema: SNAPSHOT_SCHEMA.to_owned(),
        roots: inventory.roots.clone(),
        skills: entries,
    }
}

/// Compare two snapshots keyed by `(root, rel_path)`.
///
/// Duplicate names never collapse because each entry is keyed by both the root
/// and the relative path inside that root.
pub fn compare_snapshot(current: &Snapshot, previous: &Snapshot) -> Result<SnapshotDiff> {
    if previous.schema != SNAPSHOT_SCHEMA {
        return Err(ReportError::value(format!(
            "unsupported snapshot schema: {}",
            python_repr(&previous.schema)
        )));
    }
    let current_keyed = key_skills(current);
    let previous_keyed = key_skills(previous);
    let mut added: Vec<(String, String)> = Vec::new();
    for key in current_keyed.keys() {
        if !previous_keyed.contains_key(key) {
            added.push(key.clone());
        }
    }
    let mut removed: Vec<(String, String)> = Vec::new();
    for key in previous_keyed.keys() {
        if !current_keyed.contains_key(key) {
            removed.push(key.clone());
        }
    }
    let mut changed: Vec<String> = Vec::new();
    let mut readiness_lost: Vec<String> = Vec::new();
    for (key, current_skill) in &current_keyed {
        let Some(previous_skill) = previous_keyed.get(key) else {
            continue;
        };
        if current_skill.sha256 != previous_skill.sha256 {
            changed.push(join_key(key));
        }
        let was_ready = previous_skill.dataset.ready == Some(true);
        let still_ready = current_skill.dataset.ready == Some(true);
        if was_ready && !still_ready {
            readiness_lost.push(join_key(key));
        }
    }
    let mut removed_hashes: BTreeMap<String, (String, String)> = BTreeMap::new();
    for key in &removed {
        if let Some(skill) = previous_keyed.get(key) {
            removed_hashes.insert(skill.body_sha256.clone(), key.clone());
        }
    }
    let mut moved_entries: Vec<MovedEntry> = Vec::new();
    for key in &added {
        let Some(skill) = current_keyed.get(key) else {
            continue;
        };
        if let Some(from_key) = removed_hashes.get(&skill.body_sha256) {
            moved_entries.push(MovedEntry {
                from: join_key(from_key),
                to: join_key(key),
            });
        }
    }
    readiness_lost.sort();
    Ok(SnapshotDiff {
        added: added.iter().map(join_key).collect(),
        removed: removed.iter().map(join_key).collect(),
        changed,
        moved: moved_entries,
        dataset_readiness_lost: readiness_lost,
    })
}

/// Atomically write a snapshot, refusing any path inside a skill root.
///
/// Both the target and every configured root are resolved and normalized
/// lexically (`..` components included), and roots are checked even when the
/// root directory does not exist yet. A symlinked target path is also refused.
pub fn write_snapshot(path: &Path, snapshot: &Snapshot, roots: &[PathBuf]) -> Result<()> {
    let expanded = expand_tilde(path);
    let target = normalize_lexical(&resolve_path(&expanded)?);
    for root_path in roots {
        let expanded_root = expand_tilde(root_path);
        let resolved_root = normalize_lexical(&resolve_path(&expanded_root)?);
        if target.starts_with(&resolved_root) {
            return Err(ReportError::value(format!(
                "refusing to write a snapshot inside skill root {}",
                root_path.display()
            )));
        }
    }
    if is_symlink(path) || is_symlink(&expanded) {
        return Err(ReportError::value(
            "refusing to write through a symlinked snapshot path",
        ));
    }
    let value = serde_json::to_value(snapshot)?;
    let contents = pyjson::to_pretty_line(&value)?;
    atomic_write(&expanded, contents.as_bytes())
}

/// Read and deserialize a snapshot file with a byte limit.
pub fn read_snapshot(path: &Path) -> Result<Snapshot> {
    let expanded = expand_tilde(path);
    let text = read_capped(&expanded, MAX_SNAPSHOT_BYTES)?;
    let snapshot: Snapshot = serde_json::from_str(&text)?;
    if snapshot.schema != SNAPSHOT_SCHEMA {
        return Err(ReportError::value(format!(
            "unsupported snapshot schema: {}",
            python_repr(&snapshot.schema)
        )));
    }
    Ok(snapshot)
}

/// Key snapshot skills by root and relative path, with later entries winning.
fn key_skills(snapshot: &Snapshot) -> BTreeMap<(String, String), &SkillEntry> {
    let mut keyed = BTreeMap::new();
    for skill in &snapshot.skills {
        keyed.insert((skill.root.clone(), skill.rel_path.clone()), skill);
    }
    keyed
}

/// Rebuild a `(root, rel_path)` key as a native path string.
fn join_key(key: &(String, String)) -> String {
    path_text(&Path::new(&key.0).join(&key.1))
}

/// Format a string with the reference single-quote representation.
fn python_repr(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut output = String::new();
    output.push(quote);
    for character in value.chars() {
        match character {
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            other if other == quote => {
                output.push('\\');
                output.push(other);
            }
            other => output.push(other),
        }
    }
    output.push(quote);
    output
}
