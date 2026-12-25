//! Skill document loading, discovery, reassembly, and module wrapping.
//!
//! A skill's Markdown body is the optimizable instruction text. Loading is
//! byte-bounded, discovery refuses symbolic links, and frontmatter helpers are
//! reused from the text crate so anchor, alias, and merge rejects match across
//! the workspace.

use std::ffi::OsStr;
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use hermes_evolve_lm::LmError;
use hermes_evolve_lm::client::{ChatMessage, LlmClient, LlmRequest};

pub use hermes_evolve_text::frontmatter::{
    EXCLUDED_SKILL_DIRS, SkillDocument, collapse_whitespace, frontmatter_field_text,
    is_excluded_skill_dir, parse_frontmatter, parse_frontmatter_strict, reassemble_skill,
    skill_search_dirs, skill_search_dirs_with, split_frontmatter,
};

use crate::error::{OptimizeError, Result};

/// Name of the document that defines a skill directory.
pub const SKILL_FILE: &str = "SKILL.md";
/// Maximum size in bytes of a skill document accepted by [`load_skill`].
pub const MAX_SKILL_FILE_BYTES: usize = 1_048_576;
/// Maximum directory depth visited during skill discovery.
pub const MAX_DIRECTORY_DEPTH: usize = 64;
/// Maximum directory entries scanned during recursive skill discovery.
pub const MAX_SKILL_SCAN_ENTRIES: usize = 10_000;
/// Maximum `SKILL.md` candidates collected during recursive skill discovery.
pub const MAX_SKILL_CANDIDATES: usize = 500;

/// Loads a skill from a `SKILL.md` path or its containing directory.
///
/// Reads are bounded by [`MAX_SKILL_FILE_BYTES`], symbolic links are refused
/// for the path and every ancestor component, and YAML anchors, aliases, and
/// merge keys are rejected through the text frontmatter parser. Invalid or
/// non-mapping frontmatter yields empty `name` and `description` fields,
/// matching the reference loader.
///
/// Symlink and regular-file guards are re-checked against the opened handle on
/// Unix via device and inode identity before reading; a mismatch fails closed.
pub fn load_skill(skill_path: &Path) -> Result<SkillDocument> {
    if has_symlink_component(skill_path) {
        return Err(refuse_symlink(skill_path));
    }
    let metadata = std::fs::symlink_metadata(skill_path)?;
    let path = if metadata.is_dir() {
        let entry = skill_path.join(SKILL_FILE);
        if has_symlink_component(&entry) {
            return Err(refuse_symlink(&entry));
        }
        entry
    } else {
        skill_path.to_path_buf()
    };
    let file_metadata = std::fs::symlink_metadata(&path)?;
    if !file_metadata.file_type().is_file() {
        return Err(not_regular_file(&path));
    }
    let raw = read_bounded_utf8(&path, MAX_SKILL_FILE_BYTES)?;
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

/// Finds a skill's `SKILL.md` by path, directory name, or frontmatter name.
///
/// An explicit file or directory path is returned when it is a regular path
/// made only of real files. Otherwise each search directory is scanned in
/// order for a matching directory name, then the collected catalog is scanned
/// for a matching frontmatter `name`. Symbolic links encountered during
/// discovery are skipped, reads are bounded, and exceeding the depth, scan
/// entry, or candidate caps fails closed by returning `None`. Discovery never
/// enters the directories listed in [`EXCLUDED_SKILL_DIRS`], so archived and
/// dependency copies stay out of the catalog while an explicit path is
/// honored as given.
pub fn find_skill(
    skill_name: &str,
    hermes_agent_path: Option<&Path>,
    search_dirs: Option<&[PathBuf]>,
) -> Option<PathBuf> {
    let candidate = expand_tilde(Path::new(skill_name));
    if candidate.file_name() == Some(OsStr::new(SKILL_FILE)) && is_regular_file(&candidate) {
        return Some(candidate);
    }
    if is_directory(&candidate) {
        let entry = candidate.join(SKILL_FILE);
        if is_regular_file(&entry) {
            return Some(entry);
        }
    }
    let dirs: Vec<PathBuf> = match search_dirs {
        Some(explicit) => explicit.to_vec(),
        None => skill_search_dirs(hermes_agent_path),
    };
    let mut catalog = Vec::new();
    for directory in dirs
        .iter()
        .filter(|directory| is_directory(directory.as_path()))
    {
        let Ok(files) = skill_files(directory) else {
            return None;
        };
        for skill_md in files {
            if skill_md.parent().and_then(Path::file_name) == Some(OsStr::new(skill_name)) {
                return Some(skill_md);
            }
            catalog.push(skill_md);
        }
    }
    catalog
        .into_iter()
        .find(|skill_md| frontmatter_name_matches(skill_md, skill_name))
}

/// Trusted macOS operating-system symlinks: the literal prefix and the exact
/// Apple destinations accepted for it.
///
/// macOS exposes `/var`, `/tmp`, and `/etc` as root-owned symlinks into
/// `/private`, so every system temporary directory under `/var/folders` and
/// every `/tmp` path traverses one of them. This is a local mirror of the
/// canonical helper in `hermes-evolve-core`, kept because this crate does not
/// depend on it; both tables must stay identical.
#[cfg(any(target_os = "macos", test))]
const TRUSTED_MACOS_OS_SYMLINKS: [(&str, [&str; 2]); 3] = [
    ("/var", ["private/var", "/private/var"]),
    ("/tmp", ["private/tmp", "/private/tmp"]),
    ("/etc", ["private/etc", "/private/etc"]),
];

/// Reports whether `(path, target)` names a trusted macOS OS ancestor symlink.
///
/// Pure predicate over [`TRUSTED_MACOS_OS_SYMLINKS`]: it accepts only a
/// non-leaf `path` that is literally `/var`, `/tmp`, or `/etc` whose `target`
/// is the exact Apple destination recorded for that prefix. Leaf paths,
/// longer or shorter prefixes, and every other destination are rejected, so
/// the table is testable on any platform and fails closed everywhere.
#[cfg(any(target_os = "macos", test))]
fn is_trusted_macos_os_ancestor_target(path: &Path, target: &Path, is_leaf: bool) -> bool {
    if is_leaf {
        return false;
    }
    let (Some(path_text), Some(target_text)) =
        (path.as_os_str().to_str(), target.as_os_str().to_str())
    else {
        return false;
    };
    TRUSTED_MACOS_OS_SYMLINKS
        .iter()
        .any(|(prefix, destinations)| *prefix == path_text && destinations.contains(&target_text))
}

/// Reports whether `path` is a macOS operating-system symlink trusted as a
/// strict ancestor of a longer path.
///
/// The trust contract holds only when every condition is verified on disk:
/// `is_leaf` is false (the leaf target itself is never trusted), `path` is
/// literally `/var`, `/tmp`, or `/etc`, the link is owned by root (`uid` 0),
/// and `read_link` returns the exact Apple destination for that prefix.
/// Every other platform, owner, prefix, or destination fails closed, so
/// user-planted symlinks keep being refused.
#[cfg(target_os = "macos")]
fn is_trusted_os_symlink(path: &Path, is_leaf: bool) -> bool {
    if is_leaf {
        return false;
    }
    let Ok(metadata) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if !metadata.file_type().is_symlink() {
        return false;
    }
    {
        use std::os::unix::fs::MetadataExt;
        if metadata.uid() != 0 {
            return false;
        }
    }
    let Ok(target) = std::fs::read_link(path) else {
        return false;
    };
    is_trusted_macos_os_ancestor_target(path, &target, is_leaf)
}

/// Non-macOS targets have no trusted operating-system symlinks.
#[cfg(not(target_os = "macos"))]
fn is_trusted_os_symlink(_path: &Path, _is_leaf: bool) -> bool {
    false
}

/// Report whether `path` is a symbolic link, including dangling links.
fn is_symlink(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_symlink())
}

/// Report whether `path` is a symbolic link that is not a trusted macOS
/// operating-system ancestor.
fn is_untrusted_symlink(path: &Path, is_leaf: bool) -> bool {
    is_symlink(path) && !is_trusted_os_symlink(path, is_leaf)
}

/// Reports whether `path` or any existing ancestor is a symbolic link.
///
/// Relative paths are anchored against the process working directory, and
/// components are walked one at a time over clean lexical prefixes, so `.` and
/// a trailing separator never reach the filesystem. A `..` component pops the
/// walked prefix and re-probes the physical prefix it resolves through, and a
/// trailing `..` re-checks the popped prefix as the effective leaf, so
/// `/var/`, `/var/.`, and `/var/folders/..` refuse the root-owned link as a
/// leaf. Missing components are ignored so callers can distinguish an absent
/// path from a linked one. The root-owned macOS operating-system links
/// `/var`, `/tmp`, and `/etc` are the sole exception, and only while checked
/// as a strict ancestor of a longer path; the path itself is never trusted
/// when it is the checked leaf. This is a check-then-open boundary that holds
/// on non-mutating trees.
pub(crate) fn has_symlink_component(path: &Path) -> bool {
    let anchored = if path.is_absolute() {
        path.to_path_buf()
    } else {
        let Ok(current) = std::env::current_dir() else {
            return true;
        };
        current.join(path)
    };
    let mut current = PathBuf::new();
    let mut components = anchored.components().peekable();
    while let Some(component) = components.next() {
        let is_leaf = components.peek().is_none();
        match component {
            Component::ParentDir => {
                if is_untrusted_symlink(&current, false) {
                    return true;
                }
                if !current.pop() && !current.has_root() {
                    return true;
                }
                if is_untrusted_symlink(&current, false) {
                    return true;
                }
            }
            Component::CurDir => {}
            component => current.push(component.as_os_str()),
        }
        if is_untrusted_symlink(&current, is_leaf) {
            return true;
        }
    }
    false
}

/// Reports whether `path` is a regular file reached without symbolic links.
fn is_regular_file(path: &Path) -> bool {
    !has_symlink_component(path)
        && std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_file())
}

/// Return whether two metadata records describe the same Unix file.
///
/// Other platforms use a total fallback after the surrounding type checks.
pub(crate) fn same_file_identity(left: &std::fs::Metadata, right: &std::fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        left.dev() == right.dev() && left.ino() == right.ino()
    }
    #[cfg(not(unix))]
    {
        let _ = (left, right);
        true
    }
}

/// Reports whether `path` is a directory reached without symbolic links.
fn is_directory(path: &Path) -> bool {
    !has_symlink_component(path)
        && std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_dir())
}

/// Expands a leading `~` component using `HOME`.
fn expand_tilde(path: &Path) -> PathBuf {
    let mut components = path.components();
    let Some(Component::Normal(first)) = components.next() else {
        return path.to_path_buf();
    };
    if first != OsStr::new("~") {
        return path.to_path_buf();
    }
    let Some(home) = std::env::var_os("HOME") else {
        return path.to_path_buf();
    };
    PathBuf::from(home).join(components.as_path())
}

/// Collects regular `SKILL.md` files below `root`, sorted by path.
///
/// Symbolic links are never followed and symbolic `SKILL.md` entries are never
/// collected. Discovery fails closed with an error when the directory depth,
/// scanned entry, or candidate caps are exceeded. Directories listed in
/// [`EXCLUDED_SKILL_DIRS`] are never entered, so archived and dependency
/// copies stay out of the catalog.
fn skill_files(root: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    let mut scanned_entries = 0usize;
    collect_skill_files(root, 0, &mut scanned_entries, &mut files)?;
    files.sort();
    Ok(files)
}

/// Recursively collects `SKILL.md` files without following links.
fn collect_skill_files(
    directory: &Path,
    depth: usize,
    scanned_entries: &mut usize,
    files: &mut Vec<PathBuf>,
) -> Result<()> {
    if depth > MAX_DIRECTORY_DEPTH {
        return Err(OptimizeError::value(format!(
            "skill discovery exceeds maximum directory depth {MAX_DIRECTORY_DEPTH}: {}",
            directory.display()
        )));
    }
    let Ok(read_entries) = std::fs::read_dir(directory) else {
        return Ok(());
    };
    let mut entries: Vec<std::fs::DirEntry> = Vec::new();
    for entry in read_entries.filter_map(std::result::Result::ok) {
        let next_scanned = (*scanned_entries)
            .checked_add(1)
            .filter(|next| *next <= MAX_SKILL_SCAN_ENTRIES)
            .ok_or_else(|| {
                OptimizeError::value(format!(
                    "skill discovery exceeds {MAX_SKILL_SCAN_ENTRIES} scanned entries"
                ))
            })?;
        *scanned_entries = next_scanned;
        entries.push(entry);
    }
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in entries {
        let path = entry.path();
        let Ok(metadata) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        let file_type = metadata.file_type();
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_file() && entry.file_name().as_os_str() == OsStr::new(SKILL_FILE) {
            if files.len() >= MAX_SKILL_CANDIDATES {
                return Err(OptimizeError::value(format!(
                    "skill discovery exceeds {MAX_SKILL_CANDIDATES} candidates"
                )));
            }
            files.push(path);
        } else if file_type.is_dir() {
            if is_excluded_skill_dir(&entry.file_name()) {
                continue;
            }
            let Some(next_depth) = depth.checked_add(1) else {
                return Err(OptimizeError::value(format!(
                    "skill discovery exceeds maximum directory depth {MAX_DIRECTORY_DEPTH}: {}",
                    path.display()
                )));
            };
            collect_skill_files(&path, next_depth, scanned_entries, files)?;
        }
    }
    Ok(())
}

/// Checks whether a skill document's frontmatter name equals `skill_name`.
fn frontmatter_name_matches(skill_md: &Path, skill_name: &str) -> bool {
    let Ok(raw) = read_bounded_utf8(skill_md, MAX_SKILL_FILE_BYTES) else {
        return false;
    };
    let (frontmatter, _) = split_frontmatter(&raw);
    frontmatter_field_text(parse_frontmatter(&frontmatter).get("name")) == skill_name
}

/// Reads a UTF-8 file with a hard byte cap enforced before and after reading.
///
/// The path is refused when any component is a symbolic link, and both the
/// pre-open metadata and the opened handle must report a regular file. On Unix
/// their device and inode identities must also match before any bytes are
/// read; a mismatch fails closed.
fn read_bounded_utf8(path: &Path, max_bytes: usize) -> Result<String> {
    if has_symlink_component(path) {
        return Err(refuse_symlink(path));
    }
    let metadata = std::fs::symlink_metadata(path)?;
    if !metadata.file_type().is_file() {
        return Err(not_regular_file(path));
    }
    let file = File::open(path)?;
    let opened = file.metadata()?;
    if !opened.is_file() {
        return Err(not_regular_file(path));
    }
    if !same_file_identity(&metadata, &opened) {
        return Err(OptimizeError::value(format!(
            "{}: file identity changed or symlink followed during open",
            path.display()
        )));
    }
    let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    if opened.len() > limit {
        return Err(too_large(path, max_bytes));
    }
    let mut reader = file.take(limit.saturating_add(1));
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    if bytes.len() > max_bytes {
        return Err(too_large(path, max_bytes));
    }
    String::from_utf8(bytes).map_err(|error| {
        OptimizeError::value(format!("{}: invalid UTF-8: {error}", path.display()))
    })
}

/// Builds the error reported when a skill path is not a regular file.
fn not_regular_file(path: &Path) -> OptimizeError {
    OptimizeError::value(format!("{}: not a regular file", path.display()))
}

/// Builds the error reported when a skill file exceeds its byte cap.
fn too_large(path: &Path, max_bytes: usize) -> OptimizeError {
    OptimizeError::value(format!(
        "{} exceeds maximum size of {max_bytes} bytes",
        path.display()
    ))
}

/// Builds the error reported when a symbolic link is refused.
fn refuse_symlink(path: &Path) -> OptimizeError {
    OptimizeError::value(format!("refusing symlink: {}", path.display()))
}

/// Boundary for the task model that executes a skill body.
pub trait SkillPredictor {
    /// Run `task_input` with `skill_text` installed as the instructions.
    fn predict(&self, skill_text: &str, task_input: &str) -> std::result::Result<String, LmError>;
}

/// Task predictor backed by an [`LlmClient`].
pub struct ClientPredictor<'a> {
    client: &'a dyn LlmClient,
    model: String,
}

impl<'a> ClientPredictor<'a> {
    /// Bind a client and model identifier.
    pub fn new(client: &'a dyn LlmClient, model: impl Into<String>) -> Self {
        Self {
            client,
            model: model.into(),
        }
    }

    /// Return the configured model identifier.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Build the native request for one task input.
    ///
    /// The skill body is sent as the system message and the task input as the
    /// user message; an empty skill body omits the system message.
    pub fn request(&self, skill_text: &str, task_input: &str) -> LlmRequest {
        let mut messages = Vec::with_capacity(2);
        if !skill_text.is_empty() {
            messages.push(ChatMessage::system(skill_text));
        }
        messages.push(ChatMessage::user(task_input));
        LlmRequest::new(self.model.clone(), messages)
    }
}

impl SkillPredictor for ClientPredictor<'_> {
    fn predict(&self, skill_text: &str, task_input: &str) -> std::result::Result<String, LmError> {
        let response = self
            .client
            .complete(&self.request(skill_text, task_input))?;
        response.check_complete()?;
        Ok(response.text)
    }
}

/// A skill body installed as the optimizable instructions of a task predictor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillModule {
    skill_text: String,
}

impl SkillModule {
    /// Create a module whose instructions are `skill_text`.
    pub fn new(skill_text: impl Into<String>) -> Self {
        Self {
            skill_text: skill_text.into(),
        }
    }

    /// Return the current (possibly evolved) skill body.
    pub fn skill_text(&self) -> &str {
        &self.skill_text
    }

    /// Replace the instructions, mirroring optimizer write-back.
    pub fn set_skill_text(&mut self, skill_text: impl Into<String>) {
        self.skill_text = skill_text.into();
    }

    /// Return a module with replaced instructions.
    pub fn with_instructions(mut self, skill_text: impl Into<String>) -> Self {
        self.set_skill_text(skill_text);
        self
    }

    /// Execute the module through `predictor` for one task input.
    pub fn forward(
        &self,
        predictor: &dyn SkillPredictor,
        task_input: &str,
    ) -> std::result::Result<String, LmError> {
        predictor.predict(&self.skill_text, task_input)
    }
}

/// A skill module that shares and claims one GEPA search's task-start cap.
#[derive(Debug, Clone)]
pub struct CountedSkillModule {
    module: SkillModule,
    task_starts: crate::gepa_budget::TaskStarts,
}

impl CountedSkillModule {
    /// Bind a skill body to the task starts of one search.
    pub fn new(skill_text: impl Into<String>, task_starts: crate::gepa_budget::TaskStarts) -> Self {
        Self {
            module: SkillModule::new(skill_text),
            task_starts,
        }
    }

    /// Return the current skill body.
    pub fn skill_text(&self) -> &str {
        self.module.skill_text()
    }

    /// Return the shared task-start identity used by this module and its clones.
    pub const fn task_starts(&self) -> &crate::gepa_budget::TaskStarts {
        &self.task_starts
    }

    /// Arm this evaluator and claim a task start before executing the skill.
    pub fn forward(&self, predictor: &dyn SkillPredictor, task_input: &str) -> Result<String> {
        self.task_starts.arm();
        self.task_starts.claim()?;
        self.module
            .forward(predictor, task_input)
            .map_err(OptimizeError::from)
    }
}

#[cfg(test)]
mod symlink_trust_tests {
    use std::path::Path;

    #[test]
    fn trusted_macos_table_matches_the_shared_contract() {
        for (prefix, target) in [
            ("/var", "private/var"),
            ("/var", "/private/var"),
            ("/tmp", "private/tmp"),
            ("/tmp", "/private/tmp"),
            ("/etc", "private/etc"),
            ("/etc", "/private/etc"),
        ] {
            assert!(super::is_trusted_macos_os_ancestor_target(
                Path::new(prefix),
                Path::new(target),
                false
            ));
        }
        for (prefix, target) in [
            ("/var", "private/var"),
            ("/tmp", "private/tmp"),
            ("/etc", "private/etc"),
        ] {
            assert!(!super::is_trusted_macos_os_ancestor_target(
                Path::new(prefix),
                Path::new(target),
                true
            ));
        }
        for (prefix, target) in [
            ("/var", "/evil"),
            ("/var/foo", "private/var"),
            ("/tmp/evil", "private/tmp"),
            ("/var", "private/tmp"),
            ("/home", "private/var"),
            ("/var/", "private/var"),
        ] {
            assert!(!super::is_trusted_macos_os_ancestor_target(
                Path::new(prefix),
                Path::new(target),
                false
            ));
        }
        for prefix in ["/var", "/tmp", "/etc"] {
            assert!(!super::is_trusted_os_symlink(Path::new(prefix), true));
        }
    }
}

#[cfg(all(test, unix))]
mod symlink_walk_tests {
    use std::fs;
    use std::io;

    #[test]
    fn walk_refuses_linked_leaf_with_trailing_separator_or_dot() -> io::Result<()> {
        let temp = tempfile::tempdir()?;
        fs::create_dir(temp.path().join("actual"))?;
        std::os::unix::fs::symlink("actual", temp.path().join("linked"))?;

        assert!(!super::has_symlink_component(
            &temp.path().join("actual").join("file.md")
        ));
        for leaf in ["linked/", "linked/."] {
            assert!(
                super::has_symlink_component(&temp.path().join(leaf)),
                "trailing {leaf} must refuse the linked leaf"
            );
        }
        Ok(())
    }

    #[test]
    fn walk_refuses_linked_effective_leaf_through_terminal_dotdot() -> io::Result<()> {
        let temp = tempfile::tempdir()?;
        fs::create_dir(temp.path().join("actual"))?;
        fs::create_dir(temp.path().join("actual").join("child"))?;
        std::os::unix::fs::symlink("actual", temp.path().join("linked"))?;

        for tail in ["linked/child/..", "linked/missing/.."] {
            assert!(
                super::has_symlink_component(&temp.path().join(tail)),
                "{tail} must refuse the linked effective leaf"
            );
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn walk_refuses_trusted_os_prefixes_as_effective_leaves() {
        for leaf in [
            "/var/",
            "/var/.",
            "/var/folders/..",
            "/tmp/foo/..",
            "/etc/foo/..",
        ] {
            assert!(
                super::has_symlink_component(&std::path::PathBuf::from(leaf)),
                "{leaf} must refuse the root-owned link as its effective leaf"
            );
        }
    }
}
