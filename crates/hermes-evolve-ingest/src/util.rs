//! Internal helpers shared by the ingestion modules.

use std::collections::BinaryHeap;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};

use num_traits::ToPrimitive;
use serde_json::Value;

use crate::error::{IngestError, Result};
use crate::pyjson;

/// Number of code points kept when a prompt is saved.
pub(crate) const SAVED_TASK_LIMIT: usize = 2000;

/// Maximum bytes accepted when reading a whole ingested file (64 MiB).
pub(crate) const MAX_FILE_BYTES: usize = 64 * 1024 * 1024;

/// Maximum bytes accepted when reading a skill file (16 MiB).
pub(crate) const MAX_SKILL_BYTES: usize = 16 * 1024 * 1024;

/// Maximum directory entries examined in one bounded directory scan.
pub(crate) const MAX_DIR_FILES: usize = 10_000;

/// Maximum directory nesting depth examined during bounded discovery.
pub(crate) const MAX_DIR_DEPTH: usize = 32;

fn too_large_error(path: &Path, max_bytes: usize) -> IngestError {
    IngestError::Io(io::Error::new(
        io::ErrorKind::InvalidData,
        format!("{} exceeds the {max_bytes}-byte limit", path.display()),
    ))
}

/// Opens `path` after rejecting files whose metadata length exceeds `max_bytes`.
///
/// Opens go through the shared no-follow helper, so leaf or ancestor symbolic
/// links, FIFOs, and other non-regular files fail closed without blocking.
pub(crate) fn open_bounded_file(path: &Path, max_bytes: usize) -> Result<File> {
    let file = hermes_evolve_core::fs::open_regular_readonly_no_follow(path)?;
    let metadata = file.metadata()?;
    if metadata.len() > u64_like(max_bytes) {
        return Err(too_large_error(path, max_bytes));
    }
    Ok(file)
}

/// Reads a whole file into memory, failing once it grows past `max_bytes`.
pub(crate) fn read_bounded_bytes(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    match hermes_evolve_core::fs::read_regular_file_bounded(path, max_bytes) {
        Ok(bytes) => Ok(bytes),
        Err(error) if error.kind() == io::ErrorKind::InvalidData => {
            Err(too_large_error(path, max_bytes))
        }
        Err(error) => Err(IngestError::Io(error)),
    }
}

/// Reads a whole UTF-8 file into memory, failing when it exceeds `max_bytes`.
pub(crate) fn read_bounded_string(path: &Path, max_bytes: usize) -> Result<String> {
    let bytes = read_bounded_bytes(path, max_bytes)?;
    String::from_utf8(bytes)
        .map_err(|error| IngestError::Io(io::Error::new(io::ErrorKind::InvalidData, error)))
}

/// Rejects any symbolic link among the existing prefixes of `path`.
///
/// Missing prefixes fail with [`io::ErrorKind::NotFound`] so callers can decide
/// whether absence is acceptable. Symbolic links fail closed with
/// [`io::ErrorKind::InvalidInput`]. Relative paths are anchored against the
/// process working directory, and components are walked one at a time over
/// clean lexical prefixes, so `.` and a trailing separator never reach the
/// filesystem; a `..` component pops the walked prefix and re-probes the
/// physical prefix it resolves through, and a trailing `..` re-checks the
/// popped prefix as the effective leaf, so `/var/`, `/var/.`, and
/// `/var/folders/..` refuse the root-owned link as a leaf. A missing prefix is
/// deferred until the walk finishes so a later `..` can still re-probe the
/// effective leaf: `/tmp/foo/..` refuses the trusted `/tmp` link as a leaf on
/// macOS even though `/tmp/foo` does not exist. The root-owned macOS
/// operating-system links `/var`, `/tmp`, and `/etc` are the sole exception,
/// and only while checked as a strict prefix of a longer path; the final
/// component itself is always refused, matching the shared trust contract in
/// [`hermes_evolve_core::fs::is_trusted_os_symlink`].
pub(crate) fn reject_symlink_components(path: &Path) -> io::Result<()> {
    reject_symlink_components_with(path, hermes_evolve_core::fs::is_trusted_os_symlink)
}

/// Walk `path` using an explicit trust predicate for operating-system links.
fn reject_symlink_components_with(
    path: &Path,
    is_trusted: impl Fn(&Path, bool) -> bool,
) -> io::Result<()> {
    let anchored = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut accumulated = PathBuf::new();
    let mut components = anchored.components().peekable();
    let mut missing: Option<io::Error> = None;
    while let Some(component) = components.next() {
        let is_leaf = components.peek().is_none();
        match component {
            Component::ParentDir => {
                defer_missing_prefix(&accumulated, false, &is_trusted, &mut missing)?;
                if !accumulated.pop() && !accumulated.has_root() {
                    return Err(refusing_symlink(path));
                }
                defer_missing_prefix(&accumulated, false, &is_trusted, &mut missing)?;
            }
            Component::CurDir => {}
            component => accumulated.push(component.as_os_str()),
        }
        if matches!(component, Component::Prefix(_) | Component::RootDir) {
            continue;
        }
        defer_missing_prefix(&accumulated, is_leaf, &is_trusted, &mut missing)?;
    }
    match missing {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

/// Fail with [`io::ErrorKind::InvalidInput`] for an untrusted symbolic link,
/// deferring a missing prefix until the complete walk is known.
///
/// A prefix can be missing yet later popped by `..` onto an existing ancestor;
/// refusing the effective symlink leaf must take precedence over the absent
/// intermediate component, while a genuinely absent path still reports
/// [`io::ErrorKind::NotFound`] at the end of the walk.
fn defer_missing_prefix(
    path: &Path,
    is_leaf: bool,
    is_trusted: &impl Fn(&Path, bool) -> bool,
    missing: &mut Option<io::Error>,
) -> io::Result<()> {
    match refuse_untrusted_symlink_with(path, is_leaf, is_trusted) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            if missing.is_none() {
                *missing = Some(error);
            }
            Ok(())
        }
        Err(error) => Err(error),
    }
}

/// Fail with [`io::ErrorKind::InvalidInput`] when `path` is an untrusted
/// symbolic link, propagating lookup failures for missing prefixes.
fn refuse_untrusted_symlink_with(
    path: &Path,
    is_leaf: bool,
    is_trusted: &impl Fn(&Path, bool) -> bool,
) -> io::Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() && !is_trusted(path, is_leaf) {
        return Err(refusing_symlink(path));
    }
    Ok(())
}

/// Build the error reported when a path traverses an untrusted symlink.
fn refusing_symlink(path: &Path) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("refusing symlink: {}", path.display()),
    )
}

/// Reads a regular UTF-8 file without following symbolic links.
///
/// Returns `Ok(None)` when the file, or one of its parent directories, does not
/// exist. Ancestor or leaf symbolic links, non-regular files such as FIFOs,
/// oversized files, and invalid UTF-8 all fail closed.
pub(crate) fn read_regular_string_no_follow(
    path: &Path,
    max_bytes: usize,
) -> Result<Option<String>> {
    match reject_symlink_components(path) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(IngestError::Io(error)),
    }
    let file = match hermes_evolve_core::fs::open_regular_readonly_no_follow(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(IngestError::Io(error)),
    };
    let metadata = file.metadata()?;
    if metadata.len() > u64_like(max_bytes) {
        return Err(too_large_error(path, max_bytes));
    }
    let mut bytes = Vec::new();
    let mut reader = file.take(u64_like(max_bytes).saturating_add(1));
    reader.read_to_end(&mut bytes)?;
    if bytes.len() > max_bytes {
        return Err(too_large_error(path, max_bytes));
    }
    String::from_utf8(bytes)
        .map(Some)
        .map_err(|error| IngestError::Io(io::Error::new(io::ErrorKind::InvalidData, error)))
}

/// Reports whether `path` is a directory without following symlinks.
pub(crate) fn is_directory_no_symlink(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|metadata| {
        let file_type = metadata.file_type();
        file_type.is_dir() && !file_type.is_symlink()
    })
}

/// Reports whether `path` is a regular file without following symlinks.
pub(crate) fn is_regular_file_no_symlink(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|metadata| {
        let file_type = metadata.file_type();
        file_type.is_file() && !file_type.is_symlink()
    })
}

/// Reports whether `path` is a regular file whose existing ancestors contain
/// no untrusted symbolic link.
///
/// The leaf is checked without following a link, and every existing ancestor
/// is walked through [`reject_symlink_components`], so the root-owned macOS
/// operating-system links `/var`, `/tmp`, and `/etc` are accepted as strict
/// ancestors while a leaf link or a user-planted ancestor link is refused.
pub(crate) fn is_regular_file_no_untrusted_symlink(path: &Path) -> bool {
    is_regular_file_no_untrusted_symlink_with(path, hermes_evolve_core::fs::is_trusted_os_symlink)
}

/// Reports whether `path` is a regular file whose existing ancestors contain
/// no symbolic link rejected by the supplied trust predicate.
///
/// This is the explicit-trust form used when a caller must model the macOS
/// operating-system ancestor links, including unit tests; production callers
/// use [`is_regular_file_no_untrusted_symlink`].
pub(crate) fn is_regular_file_no_untrusted_symlink_with(
    path: &Path,
    is_trusted: impl Fn(&Path, bool) -> bool,
) -> bool {
    is_regular_file_no_symlink(path) && reject_symlink_components_with(path, is_trusted).is_ok()
}

/// Directory entry ordered by file name for deterministic bounded discovery.
struct RetainedDirEntry {
    key: std::ffi::OsString,
    entry: fs::DirEntry,
}

impl PartialEq for RetainedDirEntry {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
}

impl Eq for RetainedDirEntry {}

impl Ord for RetainedDirEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.key.cmp(&other.key)
    }
}

impl PartialOrd for RetainedDirEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Lists directory entries without following symlinks, capped by [`MAX_DIR_FILES`].
///
/// Entries are ordered by file name. The cap keeps the lexicographically first
/// entries even when the underlying directory iterator itself is unsorted, so
/// discovery is deterministic and memory stays bounded.
pub(crate) fn read_dir_entries_bounded(directory: &Path) -> Vec<fs::DirEntry> {
    let Ok(entries) = fs::read_dir(directory) else {
        return Vec::new();
    };
    let mut retained: BinaryHeap<RetainedDirEntry> = BinaryHeap::new();
    for entry in entries.flatten() {
        let candidate = RetainedDirEntry {
            key: entry.file_name(),
            entry,
        };
        if retained.len() < MAX_DIR_FILES {
            retained.push(candidate);
            continue;
        }
        let replace = retained
            .peek()
            .is_some_and(|largest| candidate.key < largest.key);
        if replace {
            let _ = retained.pop();
            retained.push(candidate);
        }
    }
    let mut selected = retained.into_vec();
    selected.sort_by(|left, right| left.key.cmp(&right.key));
    selected
        .into_iter()
        .map(|retained| retained.entry)
        .collect()
}

/// Remove C0/C1 control characters that have no place in persisted text.
///
/// Tab, newline, and carriage return are retained so multi-line rubrics keep
/// their shape; every other control code is dropped.
pub(crate) fn strip_control_characters(text: &str) -> String {
    text.chars()
        .filter(|character| !is_disallowed_control(*character))
        .collect()
}

/// Report whether a character is a control code removed from persisted text.
fn is_disallowed_control(character: char) -> bool {
    matches!(
        character,
        '\u{0000}'..='\u{0008}'
            | '\u{000b}'
            | '\u{000c}'
            | '\u{000e}'..='\u{001f}'
            | '\u{007f}'..='\u{009f}'
    )
}

/// Clamp split ratios into `[0, 1]` with train plus val at most one.
pub(crate) fn clamp_split_ratios(train_ratio: f64, val_ratio: f64) -> (f64, f64) {
    let train = if train_ratio.is_finite() {
        train_ratio.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let val = if val_ratio.is_finite() {
        val_ratio.clamp(0.0, 1.0 - train)
    } else {
        0.0
    };
    (train, val)
}

/// Reports whether `path` is inside `root` and no deeper than `max_depth`.
pub(crate) fn within_depth(root: &Path, path: &Path, max_depth: usize) -> bool {
    let Ok(relative) = path.strip_prefix(root) else {
        return false;
    };
    let mut depth = 0usize;
    for component in relative.components() {
        match component {
            Component::Normal(_) => {
                depth += 1;
                if depth > max_depth {
                    return false;
                }
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    true
}

/// Counts Unicode scalar values, matching Python `len(str)`.
pub(crate) fn char_count(text: &str) -> usize {
    text.chars().count()
}

/// Returns the first `max_chars` code points of `text`, matching `text[:max_chars]`.
pub(crate) fn char_prefix(text: &str, max_chars: usize) -> &str {
    text.char_indices()
        .nth(max_chars)
        .map_or(text, |(index, _)| &text[..index])
}

/// Returns a new string containing the first `max_chars` code points.
pub(crate) fn prefix_string(text: &str, max_chars: usize) -> String {
    char_prefix(text, max_chars).to_owned()
}

/// Returns the longest UTF-8 prefix of `text` containing at most `max_bytes` bytes.
pub(crate) fn byte_prefix(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// Converts a count into a float without a lossy cast.
pub(crate) fn count_to_f64(value: usize) -> f64 {
    value.to_f64().unwrap_or(f64::MAX)
}

/// Converts an integral non-negative float into a count.
pub(crate) fn f64_to_count(value: f64) -> usize {
    if !value.is_finite() || value <= 0.0 {
        return 0;
    }
    value.to_usize().unwrap_or(usize::MAX)
}

/// Converts a signed integer score into a float without a lossy cast.
pub(crate) fn i64_to_f64(value: i64) -> f64 {
    value.to_f64().unwrap_or(0.0)
}

/// Converts a count into an unsigned 64-bit integer.
pub(crate) fn u64_like(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// Encodes a count as a JSON integer.
pub(crate) fn json_usize(value: usize) -> Value {
    Value::from(u64_like(value))
}

/// Encodes a finite float as a JSON number, or null when non-finite.
pub(crate) fn json_f64(value: f64) -> Value {
    serde_json::Number::from_f64(value).map_or(Value::Null, Value::Number)
}

/// Rounds a float to `decimals` decimal places using ties-to-even on the exact
/// binary value, matching Python `round(float, decimals)`.
pub(crate) fn round_decimals(value: f64, decimals: i32) -> f64 {
    if !value.is_finite() {
        return value;
    }
    if decimals < 0 {
        let shift = decimals.unsigned_abs();
        let Ok(shift) = i32::try_from(shift) else {
            return 0.0;
        };
        if shift > 308 {
            return 0.0;
        }
        let factor = 10_f64.powi(shift);
        let scaled = round_decimals(value / factor, 0);
        return scaled * factor;
    }
    let Ok(precision) = usize::try_from(decimals) else {
        return value;
    };
    if precision > 100 {
        return value;
    }
    let formatted = format!("{value:.precision$}");
    formatted.parse::<f64>().unwrap_or(value)
}

/// Returns the next representable float toward zero, like `math.nextafter(x, 0.0)`.
pub(crate) fn next_after_toward_zero(value: f64) -> f64 {
    if value == 0.0 || !value.is_finite() {
        return value;
    }
    f64::from_bits(value.to_bits() - 1)
}

/// Applies Python truthiness rules to a JSON value.
pub(crate) fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|number| number != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Renders a JSON value the way Python `str(value)` does for the common cases.
pub(crate) fn python_str_value(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => text.clone(),
        other => pyjson::dumps(other, true, false),
    }
}

/// Reports whether a character counts as a word character for ID boundaries.
pub(crate) fn is_word_or_hyphen(character: char) -> bool {
    character == '-' || character == '_' || character.is_alphanumeric()
}

#[cfg(all(test, unix))]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::fs;
    use std::io::ErrorKind;

    #[test]
    fn reject_symlink_components_refuses_trailing_separator_and_dot_leaves() {
        let temp = tempfile::tempdir().unwrap();
        fs::create_dir(temp.path().join("actual")).unwrap();
        fs::write(temp.path().join("actual").join("file.txt"), "ok").unwrap();
        std::os::unix::fs::symlink("actual", temp.path().join("linked")).unwrap();

        let clean = super::reject_symlink_components(&temp.path().join("actual").join("file.txt"));
        assert!(clean.is_ok());
        for leaf in ["linked/", "linked/."] {
            let error = super::reject_symlink_components(&temp.path().join(leaf)).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidInput, "{leaf}");
        }
    }

    #[test]
    fn reject_symlink_components_refuses_terminal_dotdot_effective_leaf() {
        let temp = tempfile::tempdir().unwrap();
        fs::create_dir(temp.path().join("actual")).unwrap();
        fs::create_dir(temp.path().join("actual").join("child")).unwrap();
        std::os::unix::fs::symlink("actual", temp.path().join("linked")).unwrap();

        for tail in ["linked/child/..", "linked/missing/.."] {
            let error = super::reject_symlink_components(&temp.path().join(tail)).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidInput, "{tail}");
        }
    }

    #[test]
    fn reject_symlink_components_reports_missing_prefixes_as_not_found() {
        let temp = tempfile::tempdir().unwrap();
        let error = super::reject_symlink_components(&temp.path().join("missing").join("file.txt"))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::NotFound);
    }

    #[test]
    fn reject_symlink_components_defers_a_missing_child_before_dotdot_leaf() {
        // Simulate the trusted operating-system link shape on any platform:
        // `linked` stands in for `/tmp` and is accepted only as an ancestor,
        // while the absent child is popped by `..` onto the link itself.
        let temp = tempfile::tempdir().unwrap();
        let temp_root = fs::canonicalize(temp.path()).unwrap();
        fs::create_dir(temp_root.join("actual")).unwrap();
        let linked = temp_root.join("linked");
        std::os::unix::fs::symlink("actual", &linked).unwrap();
        let pending = linked.join("missing");
        let trailing = pending.join("..");
        let trusted = |path: &std::path::Path, is_leaf: bool| path == linked.as_path() && !is_leaf;

        let error = super::reject_symlink_components_with(&trailing, trusted).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        let error = super::reject_symlink_components_with(&pending, trusted).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::NotFound);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn reject_symlink_components_refuses_trusted_os_prefixes_as_effective_leaves() {
        for leaf in [
            "/var/",
            "/var/.",
            "/var/folders/..",
            "/tmp/foo/..",
            "/etc/foo/..",
        ] {
            let error = super::reject_symlink_components(std::path::Path::new(leaf)).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidInput, "{leaf}");
        }
    }
}
