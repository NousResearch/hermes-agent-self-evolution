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
    SkillDocument, collapse_whitespace, frontmatter_field_text, parse_frontmatter,
    parse_frontmatter_strict, reassemble_skill, skill_search_dirs, skill_search_dirs_with,
    split_frontmatter,
};

use crate::error::{OptimizeError, Result};

/// Name of the document that defines a skill directory.
pub const SKILL_FILE: &str = "SKILL.md";
/// Maximum size in bytes of a skill document accepted by [`load_skill`].
pub const MAX_SKILL_FILE_BYTES: usize = 1_048_576;
/// Maximum directory depth visited during skill discovery.
pub const MAX_DIRECTORY_DEPTH: usize = 64;

/// Loads a skill from a `SKILL.md` path or its containing directory.
///
/// Reads are bounded by [`MAX_SKILL_FILE_BYTES`], symbolic links are refused
/// for the path and every ancestor component, and YAML anchors, aliases, and
/// merge keys are rejected through the text frontmatter parser. Invalid or
/// non-mapping frontmatter yields empty `name` and `description` fields,
/// matching the reference loader.
///
/// Symlink and regular-file guards are a check-then-open boundary: they are
/// enforced on non-mutating trees, while a path component replaced between
/// the check and the open is outside their guarantee.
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
/// discovery are skipped and reads are bounded.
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
        for skill_md in skill_files(directory) {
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

/// Reports whether `path` or any ancestor component is a symbolic link.
///
/// Every component up to the filesystem root is inspected with
/// `symlink_metadata`, which does not follow links, so symlinked parent
/// directories are refused alongside a linked leaf. Missing components are
/// ignored so callers can distinguish an absent path from a linked one. This
/// is a check-then-open boundary that holds on non-mutating trees.
pub(crate) fn has_symlink_component(path: &Path) -> bool {
    path.ancestors()
        .filter(|ancestor| !ancestor.as_os_str().is_empty())
        .any(|ancestor| {
            std::fs::symlink_metadata(ancestor)
                .is_ok_and(|metadata| metadata.file_type().is_symlink())
        })
}

/// Reports whether `path` is a regular file reached without symbolic links.
fn is_regular_file(path: &Path) -> bool {
    !has_symlink_component(path)
        && std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_file())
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
/// collected.
fn skill_files(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    collect_skill_files(root, 0, &mut files);
    files.sort();
    files
}

/// Recursively collects `SKILL.md` files without following links.
fn collect_skill_files(directory: &Path, depth: usize, files: &mut Vec<PathBuf>) {
    if depth > MAX_DIRECTORY_DEPTH {
        return;
    }
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    let mut entries: Vec<std::fs::DirEntry> = entries.filter_map(std::result::Result::ok).collect();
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
            files.push(path);
        } else if file_type.is_dir() {
            let Some(next_depth) = depth.checked_add(1) else {
                return;
            };
            collect_skill_files(&path, next_depth, files);
        }
    }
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
/// pre-open metadata and the opened handle must report a regular file. These
/// checks form a check-then-open boundary that is sound on non-mutating trees;
/// a concurrent path swap between check and open is not covered.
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
