//! Internal bounded file reading helpers.

use std::fs::{File, OpenOptions};
use std::io::{BufReader, Read, Take};
use std::path::Path;

use crate::error::{ContinuationError, Result};

/// Maximum size in bytes of a manifest or plan document.
pub(crate) const MAX_MANIFEST_BYTES: usize = 1024 * 1024;
/// Maximum size in bytes of a JSONL results or receipts document.
pub(crate) const MAX_RECORD_BYTES: usize = 64 * 1024 * 1024;

/// Reports whether `path` or any existing ancestor is a symbolic link.
///
/// Every component up to the filesystem root is inspected with
/// `symlink_metadata`, which does not follow links. Missing components are
/// ignored, so the check also covers output paths that do not exist yet.
pub(crate) fn has_symlink_component(path: &Path) -> bool {
    path.ancestors()
        .filter(|ancestor| !ancestor.as_os_str().is_empty())
        .any(|ancestor| {
            std::fs::symlink_metadata(ancestor)
                .is_ok_and(|metadata| metadata.file_type().is_symlink())
        })
}

/// Refuse `path` when any existing component is a symbolic link.
pub(crate) fn ensure_no_symlink_components(path: &Path) -> Result<()> {
    if has_symlink_component(path) {
        return Err(ContinuationError::value(format!(
            "refusing symlink: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Opens a regular, non-symlink file and wraps it in a reader capped at
/// `max_bytes + 1`.
fn open_bounded(path: &Path, max_bytes: usize) -> Result<BufReader<Take<File>>> {
    ensure_no_symlink_components(path)?;
    let path_metadata = std::fs::symlink_metadata(path)?;
    let file_type = path_metadata.file_type();
    if file_type.is_symlink() {
        return Err(ContinuationError::value(format!(
            "{}: refusing symlink file",
            path.display()
        )));
    }
    if !file_type.is_file() {
        return Err(ContinuationError::value(format!(
            "{}: refusing non-regular file",
            path.display()
        )));
    }
    let file = OpenOptions::new().read(true).open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(ContinuationError::value(format!(
            "{}: refusing non-regular file",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if path_metadata.dev() != metadata.dev() || path_metadata.ino() != metadata.ino() {
            return Err(ContinuationError::value(format!(
                "{}: refusing file replaced while opening",
                path.display()
            )));
        }
    }
    let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    if metadata.len() > limit {
        return Err(ContinuationError::FileTooLarge(format!(
            "{}: file exceeds {max_bytes} bytes",
            path.display()
        )));
    }
    Ok(BufReader::new(file.take(limit.saturating_add(1))))
}

/// Reads a UTF-8 text file with a hard byte cap applied before decoding.
pub(crate) fn read_text_bounded(path: &Path, max_bytes: usize) -> Result<String> {
    let mut reader = open_bounded(path, max_bytes)?;
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    if bytes.len() > max_bytes {
        return Err(ContinuationError::FileTooLarge(format!(
            "{}: file exceeds {max_bytes} bytes",
            path.display()
        )));
    }
    String::from_utf8(bytes).map_err(|error| {
        ContinuationError::value(format!("{}: invalid UTF-8: {error}", path.display()))
    })
}
