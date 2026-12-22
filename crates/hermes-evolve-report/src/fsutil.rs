//! Bounded file reads, path resolution, and atomic writes.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{Read as _, Write as _};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{ReportError, Result};

/// Counter used to build unique temporary names for atomic writes.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Report whether `path` is a symbolic link, including dangling links.
pub(crate) fn is_symlink(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_symlink())
}

/// Render a path with the platform representation used in report documents.
pub(crate) fn path_text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// Read at most `cap` bytes from a regular non-symlink file.
///
/// The pre-open metadata identity is compared against the opened file handle
/// on Unix after verifying `is_file()`, and mismatches fail closed before any
/// read. The size is checked both from the opened file metadata and from a
/// bounded read of `cap + 1` bytes, so a growing file cannot exceed the limit.
pub(crate) fn read_capped_bytes(path: &Path, cap: usize) -> Result<Vec<u8>> {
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
        return Err(ReportError::Value(format!(
            "{}: file identity changed or symlink followed during open",
            path.display()
        )));
    }
    let cap_u64 =
        u64::try_from(cap).map_err(|_| ReportError::Value("size limit out of range".to_owned()))?;
    if opened.len() > cap_u64 {
        return Err(ReportError::Value(format!("larger than {cap} bytes")));
    }
    let read_limit = cap_u64.saturating_add(1);
    let mut buffer = Vec::new();
    let mut reader = file.take(read_limit);
    reader.read_to_end(&mut buffer)?;
    if buffer.len() > cap {
        return Err(ReportError::Value(format!("larger than {cap} bytes")));
    }
    Ok(buffer)
}

/// Return whether two metadata records describe the same Unix file.
fn same_file_identity(left: &std::fs::Metadata, right: &std::fs::Metadata) -> bool {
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

/// Build the error reported when a path is not a regular file.
fn not_regular_file(path: &Path) -> ReportError {
    ReportError::Value(format!("{}: not a regular file", path.display()))
}

/// Read a UTF-8 file with a hard byte limit.
pub(crate) fn read_capped(path: &Path, cap: usize) -> Result<String> {
    let buffer = read_capped_bytes(path, cap)?;
    String::from_utf8(buffer).map_err(|error| ReportError::Value(format!("invalid utf-8: {error}")))
}

/// Expand a leading `~` component using the supplied home directory.
pub(crate) fn expand_tilde_with(path: &Path, home: Option<&Path>) -> PathBuf {
    let mut components = path.components();
    let Some(Component::Normal(name)) = components.next() else {
        return path.to_path_buf();
    };
    if name != "~" {
        return path.to_path_buf();
    }
    let Some(home) = home else {
        return path.to_path_buf();
    };
    home.join(components.as_path())
}

/// Expand a leading `~` component using the process home directory.
pub(crate) fn expand_tilde(path: &Path) -> PathBuf {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    expand_tilde_with(path, home.as_deref())
}

/// Maximum symlink expansions performed while resolving a single path.
///
/// Exceeding this budget fails closed so symlink loops terminate with an
/// error instead of leaving an unexpanded link in the result.
const MAX_SYMLINK_HOPS: usize = 40;

/// One owned path component queued for resolution.
enum PathStep {
    Prefix(OsString),
    RootDir(OsString),
    ParentDir,
    Normal(OsString),
}

impl PathStep {
    /// Convert a borrowed standard-library component into an owned step.
    fn from_component(component: Component<'_>) -> Option<Self> {
        match component {
            Component::Prefix(prefix) => Some(Self::Prefix(prefix.as_os_str().to_os_string())),
            Component::RootDir => Some(Self::RootDir(component.as_os_str().to_os_string())),
            Component::ParentDir => Some(Self::ParentDir),
            Component::Normal(part) => Some(Self::Normal(part.to_os_string())),
            Component::CurDir => None,
        }
    }
}

/// Queue every non-current-directory component of `path` as a typed step.
fn path_steps(path: &Path) -> impl DoubleEndedIterator<Item = PathStep> + '_ {
    path.components().filter_map(PathStep::from_component)
}

/// Resolve a path to an absolute path, following symlinks component by
/// component.
///
/// Components are walked left to right through a bounded queue: every
/// appended normal component is checked with `symlink_metadata` and expanded
/// as soon as it is appended, even when the link target does not exist, so a
/// later `..` pops the expanded target's parent instead of the link's own
/// location. Prefix and root components are appended without filesystem
/// probes: Windows rejects metadata calls on bare drive, UNC, and verbatim
/// prefixes, and a filesystem root is never a symlink.
/// A relative target replaces just the link component, an absolute target
/// also resets the resolved prefix. A component that is still a symlink once
/// `MAX_SYMLINK_HOPS` link reads have been performed fails closed instead of
/// being left unexpanded, so no unexpanded link survives for a later `..` to
/// pop, and symlink loops terminate with an error rather than a silently
/// truncated path. Every `..` therefore pops an already expanded prefix,
/// leaving no `..` components in the finished path: the longest existing
/// ancestor is canonicalized and the missing suffix is re-appended, matching
/// non-strict path resolution.
/// Canonicalizing that shared ancestor also keeps the suffix comparable to
/// roots resolved through the same ancestor, including Windows paths whose
/// canonical form expands short names or adds a verbatim prefix.
pub(crate) fn resolve_path(path: &Path) -> Result<PathBuf> {
    resolve_path_with(path, |path| std::fs::symlink_metadata(path))
}

/// Resolve `path`, using `probe_metadata` for each normal component.
fn resolve_path_with<F>(path: &Path, mut probe_metadata: F) -> Result<PathBuf>
where
    F: FnMut(&Path) -> std::io::Result<std::fs::Metadata>,
{
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut queue: VecDeque<PathStep> = path_steps(&absolute).collect();
    let mut resolved = PathBuf::new();
    let mut hops = 0usize;
    while let Some(step) = queue.pop_front() {
        match step {
            PathStep::Prefix(prefix) => {
                resolved.push(prefix);
                continue;
            }
            PathStep::RootDir(root) => {
                resolved.push(root);
                continue;
            }
            PathStep::ParentDir => {
                resolved.pop();
                continue;
            }
            PathStep::Normal(part) => {
                resolved.push(part);
            }
        }
        let metadata = match probe_metadata(&resolved) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        if !metadata.file_type().is_symlink() {
            continue;
        }
        if hops >= MAX_SYMLINK_HOPS {
            return Err(ReportError::value(format!(
                "too many symlink hops resolving {} at {}",
                path.display(),
                resolved.display()
            )));
        }
        let target = std::fs::read_link(&resolved)?;
        hops += 1;
        if target.is_absolute() {
            resolved.clear();
        } else {
            resolved.pop();
        }
        for step in path_steps(&target).rev() {
            queue.push_front(step);
        }
    }
    if let Ok(canonical) = resolved.canonicalize() {
        return Ok(canonical);
    }
    let mut existing = resolved.as_path();
    let mut suffix: Vec<OsString> = Vec::new();
    while let Some(name) = existing.file_name() {
        suffix.push(name.to_os_string());
        let Some(parent) = existing.parent() else {
            break;
        };
        existing = parent;
        if let Ok(canonical) = existing.canonicalize() {
            let mut output = canonical;
            for segment in suffix.iter().rev() {
                output.push(segment);
            }
            return Ok(normalize_lexical(&output));
        }
    }
    Ok(normalize_lexical(&resolved))
}

/// Normalize `.` and `..` components without touching the filesystem.
pub(crate) fn normalize_lexical(path: &Path) -> PathBuf {
    let mut resolved = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                resolved.pop();
            }
            other => resolved.push(other.as_os_str()),
        }
    }
    resolved
}

/// Write `bytes` atomically by creating a sibling temporary file and renaming.
pub(crate) fn atomic_write(target: &Path, bytes: &[u8]) -> Result<()> {
    let parent = target
        .parent()
        .ok_or_else(|| ReportError::Value("target path has no parent directory".to_owned()))?;
    std::fs::create_dir_all(parent)?;
    let base_name = target.file_name().map_or_else(
        || "output".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    );
    let process = std::process::id();
    let mut last_error: Option<std::io::Error> = None;
    for _ in 0..100 {
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temporary = parent.join(format!(".{base_name}.{process}.{counter}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
        {
            Ok(mut file) => {
                if let Err(error) = file.write_all(bytes).and_then(|()| file.flush()) {
                    let _ = std::fs::remove_file(&temporary);
                    return Err(ReportError::Io(error));
                }
                drop(file);
                if let Err(error) = std::fs::rename(&temporary, target) {
                    let _ = std::fs::remove_file(&temporary);
                    return Err(ReportError::Io(error));
                }
                return Ok(());
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                last_error = Some(error);
            }
            Err(error) => return Err(ReportError::Io(error)),
        }
    }
    let error = last_error.unwrap_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "temporary file collision",
        )
    });
    Err(ReportError::Io(error))
}

#[cfg(test)]
mod path_tests {
    use std::path::Path;

    use super::resolve_path_with;

    #[cfg(windows)]
    const ROOTS: &[&str] = &[r"C:\", r"\\?\C:\"];
    #[cfg(not(windows))]
    const ROOTS: &[&str] = &["/"];

    #[test]
    fn root_and_prefix_steps_skip_metadata() {
        for root in ROOTS {
            let resolved = resolve_path_with(Path::new(root), |_| {
                panic!("symlink_metadata must not be called for prefix or root components")
            });
            assert!(resolved.is_ok());
        }
    }
}
