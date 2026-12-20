//! Symbolic-link refusal and regular-file opening for target inputs and outputs.

use std::fs::File;
use std::path::Path;

use crate::error::{Result, TargetsError};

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
        return Err(TargetsError::Contract(format!(
            "refusing symlink: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Open an existing regular file without following symbolic links.
///
/// The component check runs before the open, and the opened file identity is
/// compared with the pre-open metadata on Unix so a path swapped for a link
/// between the two calls is refused.
pub(crate) fn open_regular_file(path: &Path) -> Result<File> {
    ensure_no_symlink_components(path)?;
    let metadata = std::fs::symlink_metadata(path)?;
    if !metadata.file_type().is_file() {
        return Err(not_regular_file(path));
    }
    let file = File::open(path)?;
    let opened = file.metadata()?;
    if !opened.is_file() {
        return Err(not_regular_file(path));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if metadata.dev() != opened.dev() || metadata.ino() != opened.ino() {
            return Err(TargetsError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "{}: file identity changed or symlink followed during open",
                    path.display()
                ),
            )));
        }
    }
    Ok(file)
}

/// Build the error reported for a path that is not a regular file.
fn not_regular_file(path: &Path) -> TargetsError {
    TargetsError::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        format!("{}: refusing non-regular file", path.display()),
    ))
}
