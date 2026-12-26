//! Skill discovery, inventory records, and lookup shadowing.
//!
//! # Trusted-tree assumption (TOCTOU boundary)
//!
//! Inventory walks and dataset readiness checks treat the skill tree as trusted
//! and not mutated concurrently. Entry types and symlink containment are
//! checked from metadata immediately before a path is handed to a reader
//! (`WalkContext::process_candidate` uses `canonicalize` for symlinks), while
//! `load_skill_entry` later opens the path by name. This crate does not pin
//! directory handles or open with `O_NOFOLLOW`, so a local actor able to
//! replace a file between the check and the open is outside the threat model.
//! Callers that do not control the tree must re-check `symlink_metadata`
//! immediately before opening (or use `O_NOFOLLOW` on Unix).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use hermes_evolve_core::digest::{sha256_str, slugify};
use hermes_evolve_text::frontmatter::{
    collapse_whitespace, frontmatter_field_text, is_excluded_skill_dir, parse_frontmatter,
    split_frontmatter,
};

use crate::fsutil::{path_text, read_capped};
use crate::library::types::{
    DatasetStatus, Inventory, ResolutionEntry, SkillEntry, SkillFile, SkippedEntry,
};
use crate::limits::{InventoryOptions, SNAPSHOT_SCHEMA};

/// Filename that identifies a skill directory.
const SKILL_FILE: &str = "SKILL.md";

/// Return the directory slug used for run and dataset directory names.
pub fn slug(text: &str) -> String {
    slugify(text)
}

/// Return the SHA-256 digest of the stripped body of a skill document.
pub fn body_sha256(raw: &str) -> String {
    let (_, body) = split_frontmatter(raw);
    sha256_str(body.trim())
}

/// State shared while walking one skill root.
struct WalkContext<'a> {
    real_root: &'a Path,
    options: &'a InventoryOptions,
    found: &'a mut Vec<SkillFile>,
    skipped: &'a mut Vec<SkippedEntry>,
    entries: usize,
    aborted: bool,
}

impl WalkContext<'_> {
    /// Push one skipped path record.
    fn record_skip(&mut self, path: &Path, reason: impl Into<String>) {
        self.skipped.push(SkippedEntry {
            path: path_text(path),
            reason: reason.into(),
        });
    }

    /// Visit one directory and its descendants within configured bounds.
    fn visit(&mut self, directory: &Path, depth: usize) {
        if self.aborted {
            return;
        }
        let Ok(read_dir) = std::fs::read_dir(directory) else {
            return;
        };
        let mut sorted_entries: Vec<std::fs::DirEntry> = Vec::new();
        for item in read_dir {
            match item {
                Ok(entry) => {
                    let Some(next_entries) = self.entries.checked_add(1) else {
                        self.record_skip(directory, "max_entries_exceeded");
                        self.aborted = true;
                        return;
                    };
                    if next_entries > self.options.limits.max_entries {
                        self.record_skip(directory, "max_entries_exceeded");
                        self.aborted = true;
                        return;
                    }
                    self.entries = next_entries;
                    sorted_entries.push(entry);
                }
                Err(error) => self.record_skip(directory, format!("unreadable: {error}")),
            }
        }
        sorted_entries.sort_by_key(std::fs::DirEntry::file_name);
        let mut child_directories: Vec<PathBuf> = Vec::new();
        for entry in sorted_entries {
            if self.aborted {
                return;
            }
            let path = entry.path();
            let name = entry.file_name();
            let dot_hidden = name.as_encoded_bytes().first() == Some(&b'.');
            let file_type = match entry.file_type() {
                Ok(kind) => kind,
                Err(error) => {
                    self.record_skip(&path, format!("unreadable: {error}"));
                    continue;
                }
            };
            let is_link = file_type.is_symlink();
            let target_is_dir = if is_link {
                std::fs::metadata(&path).is_ok_and(|metadata| metadata.is_dir())
            } else {
                file_type.is_dir()
            };
            if target_is_dir {
                if self.options.visible_only
                    && (dot_hidden || is_excluded_skill_dir(name.as_os_str()))
                {
                    continue;
                }
                if is_link {
                    self.record_skip(&path, "symlinked_directory_not_followed");
                    continue;
                }
                child_directories.push(path);
                continue;
            }
            if name.as_os_str() == std::ffi::OsStr::new(SKILL_FILE) {
                self.process_candidate(&path, is_link);
            }
        }
        for child in child_directories {
            if self.aborted {
                return;
            }
            let next_depth = depth.checked_add(1);
            if next_depth.is_none_or(|value| value > self.options.limits.max_depth) {
                self.record_skip(&child, "max_depth_exceeded");
                continue;
            }
            if let Some(value) = next_depth {
                self.visit(&child, value);
            }
        }
    }

    /// Classify one `SKILL.md` entry.
    ///
    /// Symlink containment is verified here immediately before the path is
    /// recorded; reading happens later under the module-level
    /// trusted-non-mutating-tree assumption.
    fn process_candidate(&mut self, path: &Path, is_link: bool) {
        if is_link {
            let Ok(target) = std::fs::canonicalize(path) else {
                self.record_skip(path, "broken_symlink");
                return;
            };
            if !target.starts_with(self.real_root) {
                self.record_skip(path, "symlink_escapes_root");
                return;
            }
            if !target.is_file() {
                self.record_skip(path, "not_a_regular_file");
                return;
            }
            self.push_found(path, true);
        } else {
            match std::fs::symlink_metadata(path) {
                Ok(metadata) if metadata.file_type().is_file() => self.push_found(path, false),
                Ok(_) => self.record_skip(path, "not_a_regular_file"),
                Err(error) => self.record_skip(path, format!("unreadable: {error}")),
            }
        }
    }

    /// Record one found skill file, enforcing the file count bound.
    fn push_found(&mut self, path: &Path, symlink: bool) {
        if self.found.len() >= self.options.limits.max_files {
            self.record_skip(path, "max_files_exceeded");
            self.aborted = true;
            return;
        }
        self.found.push(SkillFile {
            path: path.to_path_buf(),
            symlink,
        });
    }
}

/// List `SKILL.md` files under `root` without leaving the resolved root.
///
/// Returns found files sorted by path together with skipped entries. When
/// `visible_only` is set, subdirectories whose names start with a dot or are
/// excluded skill directories are skipped, so archived and dependency copies
/// stay out of the results.
pub fn iter_skill_files(root: &Path, visible_only: bool) -> (Vec<SkillFile>, Vec<SkippedEntry>) {
    let options = InventoryOptions {
        visible_only,
        ..InventoryOptions::default()
    };
    iter_skill_files_with(root, &options)
}

/// Bounded form of [`iter_skill_files`] using explicit walk limits.
pub fn iter_skill_files_with(
    root: &Path,
    options: &InventoryOptions,
) -> (Vec<SkillFile>, Vec<SkippedEntry>) {
    let real_root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let mut found: Vec<SkillFile> = Vec::new();
    let mut skipped: Vec<SkippedEntry> = Vec::new();
    {
        let mut context = WalkContext {
            real_root: &real_root,
            options,
            found: &mut found,
            skipped: &mut skipped,
            entries: 0,
            aborted: false,
        };
        context.visit(root, 0);
    }
    found.sort_by_cached_key(|item| item.path.clone());
    (found, skipped)
}

/// Inventory every skill under `roots`, searched in the supplied order.
pub fn inventory(roots: &[PathBuf], datasets_root: Option<&Path>) -> Inventory {
    inventory_with(roots, datasets_root, &InventoryOptions::default())
}

/// Inventory every skill with explicit options and walk limits.
pub fn inventory_with(
    roots: &[PathBuf],
    datasets_root: Option<&Path>,
    options: &InventoryOptions,
) -> Inventory {
    let mut skills: Vec<SkillEntry> = Vec::new();
    let mut skipped: Vec<SkippedEntry> = Vec::new();
    for (order, root_path) in roots.iter().enumerate() {
        if !root_path.is_dir() {
            continue;
        }
        let (files, mut walk_skipped) = iter_skill_files_with(root_path, options);
        skipped.append(&mut walk_skipped);
        for skill_file in files {
            match load_skill_entry(
                root_path,
                order,
                &skill_file,
                datasets_root,
                options.limits.max_skill_bytes,
            ) {
                Ok(entry) => skills.push(entry),
                Err(reason) => skipped.push(SkippedEntry {
                    path: path_text(&skill_file.path),
                    reason,
                }),
            }
        }
    }
    Inventory {
        schema: SNAPSHOT_SCHEMA.to_owned(),
        roots: roots.iter().map(PathBuf::as_path).map(path_text).collect(),
        skills,
        skipped,
    }
}

/// Read and describe one discovered skill file.
///
/// The path was classified by the walker before this call. A validated
/// symlink is resolved to its canonical target before opening, and every read
/// compares pre-open and post-open file identity inside `read_capped`.
fn load_skill_entry(
    root: &Path,
    order: usize,
    file: &SkillFile,
    datasets_root: Option<&Path>,
    max_bytes: usize,
) -> std::result::Result<SkillEntry, String> {
    let resolved = if file.symlink {
        Some(std::fs::canonicalize(&file.path).map_err(|error| format!("unreadable: {error}"))?)
    } else {
        None
    };
    let read_path = resolved.as_deref().unwrap_or(file.path.as_path());
    let raw = read_capped(read_path, max_bytes).map_err(|error| format!("unreadable: {error}"))?;
    let (frontmatter, body) = split_frontmatter(&raw);
    let meta = parse_frontmatter(&frontmatter);
    let meta_present = meta.as_object().is_some_and(|object| !object.is_empty());
    let mut issues: Vec<String> = Vec::new();
    if frontmatter.is_empty() {
        issues.push("missing_frontmatter".to_owned());
    } else if !meta_present {
        issues.push("invalid_frontmatter_yaml".to_owned());
    }
    let name = frontmatter_field_text(meta.get("name"));
    if !frontmatter.is_empty() && meta_present && name.is_empty() {
        issues.push("missing_name".to_owned());
    }
    if body.trim().is_empty() {
        issues.push("empty_body".to_owned());
    }
    let description = collapse_whitespace(&frontmatter_field_text(meta.get("description")));
    let dir_name = file
        .path
        .parent()
        .and_then(Path::file_name)
        .map_or_else(String::new, |value| value.to_string_lossy().into_owned());
    let rel_path = file
        .path
        .strip_prefix(root)
        .map_or_else(|_| path_text(&file.path), path_text);
    let dataset_key = if name.is_empty() {
        dir_name.as_str()
    } else {
        name.as_str()
    };
    let dataset = datasets_root.map_or_else(DatasetStatus::unchecked, |base_dir| {
        crate::dataset::dataset_status(base_dir, dataset_key)
    });
    Ok(SkillEntry {
        root: path_text(root),
        root_order: order,
        rel_path,
        path: path_text(&file.path),
        dir_name,
        symlink: file.symlink,
        issues,
        name,
        description,
        size: raw.chars().count(),
        sha256: sha256_str(&raw),
        body_sha256: sha256_str(body.trim()),
        dataset,
        body,
    })
}

/// Reports whether a skill's relative path enters an excluded directory.
///
/// Components are compared against the excluded skill directory names, so a
/// file below an archive or dependency copy is ignored by lookups while a
/// file with no excluded component stays eligible.
fn rel_path_in_excluded_dir(rel_path: &str) -> bool {
    Path::new(rel_path)
        .components()
        .any(|component| is_excluded_skill_dir(component.as_os_str()))
}

/// Report which file wins each lookup key and which files it shadows.
///
/// Directory-name matches in any root win before frontmatter-name matches,
/// and roots are searched in supplied order with paths inside each root
/// compared component by component, matching discovery traversal order.
/// Skills inside an excluded directory stay in the inventory but never
/// answer a lookup and never shadow an active skill.
pub fn resolution_report(skills: &[SkillEntry]) -> Vec<ResolutionEntry> {
    let mut order: Vec<usize> = (0..skills.len()).collect();
    order.sort_by_key(|index| {
        let skill = &skills[*index];
        (skill.root_order, Path::new(&skill.path))
    });
    let mut by_dir: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut by_name: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for index in order {
        let entry = &skills[index];
        if rel_path_in_excluded_dir(&entry.rel_path) {
            continue;
        }
        by_dir
            .entry(entry.dir_name.clone())
            .or_default()
            .push(index);
        if !entry.name.is_empty() {
            by_name.entry(entry.name.clone()).or_default().push(index);
        }
    }
    let mut lookup_keys: BTreeSet<String> = by_dir.keys().cloned().collect();
    lookup_keys.extend(by_name.keys().cloned());
    let mut report: Vec<ResolutionEntry> = Vec::new();
    for key in lookup_keys {
        let winner_index = by_dir
            .get(&key)
            .and_then(|items| items.first())
            .or_else(|| by_name.get(&key).and_then(|items| items.first()));
        let Some(&winner_index) = winner_index else {
            continue;
        };
        let winner = &skills[winner_index];
        let mut claimants: BTreeSet<String> = BTreeSet::new();
        if let Some(items) = by_dir.get(&key) {
            for index in items {
                claimants.insert(skills[*index].path.clone());
            }
        }
        if let Some(items) = by_name.get(&key) {
            for index in items {
                claimants.insert(skills[*index].path.clone());
            }
        }
        if claimants.len() > 1 {
            let mut shadowed: Vec<String> = Vec::new();
            for path in claimants {
                if path != winner.path {
                    shadowed.push(path);
                }
            }
            let via = if by_dir.contains_key(&key) {
                "directory"
            } else {
                "frontmatter_name"
            };
            report.push(ResolutionEntry {
                key: key.clone(),
                resolves_to: winner.path.clone(),
                shadowed,
                via: via.to_owned(),
            });
        }
    }
    report
}
