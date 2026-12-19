//! Bounded file reads, path resolution, and atomic writes.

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

/// Resolve a path to an absolute path, following existing symlinks.
///
/// Missing trailing components are appended after resolving the longest
/// existing ancestor, matching non-strict path resolution.
pub(crate) fn resolve_path(path: &Path) -> Result<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    if let Ok(canonical) = absolute.canonicalize() {
        return Ok(canonical);
    }
    let mut existing = absolute.as_path();
    let mut suffix: Vec<OsString> = Vec::new();
    while let Some(name) = existing.file_name() {
        suffix.push(name.to_os_string());
        let Some(parent) = existing.parent() else {
            break;
        };
        existing = parent;
        if let Ok(canonical) = existing.canonicalize() {
            let mut resolved = canonical;
            for segment in suffix.iter().rev() {
                resolved.push(segment);
            }
            return Ok(normalize_lexical(&resolved));
        }
    }
    Ok(normalize_lexical(&absolute))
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
