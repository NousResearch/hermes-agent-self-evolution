//! Internal bounded file reading helpers.

use std::fs::{File, OpenOptions};
use std::io::{BufReader, Read, Take, Write as _};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{ContinuationError, Result};

/// Maximum size in bytes of a manifest or plan document.
pub(crate) const MAX_MANIFEST_BYTES: usize = 1024 * 1024;
/// Maximum size in bytes of a JSONL results or receipts document.
pub(crate) const MAX_RECORD_BYTES: usize = 64 * 1024 * 1024;

/// Counter used to build unique sibling temporary names for atomic writes.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Report whether `path` is a symbolic link, including dangling links.
fn is_symlink(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_symlink())
}

/// Report whether `path` is a symbolic link that is not a trusted macOS
/// operating-system ancestor.
fn is_untrusted_symlink(path: &Path, is_leaf: bool) -> bool {
    is_symlink(path) && !hermes_evolve_core::fs::is_trusted_os_symlink(path, is_leaf)
}

/// Reports whether `path` or any existing ancestor is a symbolic link.
///
/// Relative paths are anchored against the process working directory, and
/// components are walked incrementally so `..` components re-check the
/// physical prefix they resolve through. Symbolic links in the working
/// directory's own ancestors, or introduced by a `..`-traversing symlink, are
/// therefore refused too. Missing components are ignored, so the check also
/// covers output paths that do not exist yet. An unreadable working directory
/// and a `..` walk that loses its anchor both report a symbolic link, so every
/// caller fails closed instead of walking an unanchored path. The root-owned
/// macOS operating-system links `/var`, `/tmp`, and `/etc` are the sole
/// exception, and only while checked as a strict ancestor; the shared
/// trust contract lives in [`hermes_evolve_core::fs::is_trusted_os_symlink`].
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

#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "m68k"
    )
))]
const O_NOFOLLOW: Option<i32> = Some(0x8000);
#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_arch = "loongarch64",
        target_arch = "mips",
        target_arch = "mips64",
        target_arch = "sparc",
        target_arch = "sparc64"
    )
))]
const O_NOFOLLOW: Option<i32> = Some(0x2_0000);
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
))]
const O_NOFOLLOW: Option<i32> = Some(0x0100);
#[cfg(all(
    unix,
    not(any(
        all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k",
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "riscv64",
                target_arch = "s390x",
                target_arch = "loongarch64",
                target_arch = "mips",
                target_arch = "mips64",
                target_arch = "sparc",
                target_arch = "sparc64"
            )
        ),
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))
))]
const O_NOFOLLOW: Option<i32> = None;

/// Return the exact no-follow open flag, or `None` on unsupported Unix targets.
#[cfg(unix)]
const fn o_nofollow_flag() -> Option<i32> {
    O_NOFOLLOW
}

/// Apply `O_NOFOLLOW`, failing closed when its platform value is unknown.
#[cfg(unix)]
fn apply_no_follow(options: &mut OpenOptions) -> std::io::Result<()> {
    use std::os::unix::fs::OpenOptionsExt;

    let flag = o_nofollow_flag().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "O_NOFOLLOW is unsupported on this Unix target",
        )
    })?;
    options.custom_flags(flag);
    Ok(())
}

/// Open `path` for appending, creating it when absent.
///
/// On supported Unix targets the open uses `O_NOFOLLOW`, so a final component
/// swapped for a symbolic link between the component check and the open is
/// refused, and the opened handle must refer to a regular file.
pub(crate) fn open_append(path: &Path) -> Result<File> {
    ensure_no_symlink_components(path)?;
    let mut options = OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    apply_no_follow(&mut options)?;
    let file = options.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(ContinuationError::value(format!(
            "{}: refusing non-regular file",
            path.display()
        )));
    }
    Ok(file)
}

/// Write `bytes` atomically through an exclusive temporary file and rename.
///
/// The parent directory identity is verified before creation and again before
/// the rename, the temporary file is created exclusively with `O_NOFOLLOW` on
/// Unix, and the opened handle must refer to a regular file. A target path
/// swapped for a symbolic link between the component check and the rename is
/// refused rather than followed.
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    hermes_evolve_core::fs::write_atomic_detailed(path, bytes).map_err(core_write_error)
}

/// Convert a shared atomic-write error into the continuation error type.
fn core_write_error(error: hermes_evolve_core::fs::WriteAtomicError) -> ContinuationError {
    use hermes_evolve_core::fs::WriteAtomicError;

    let invalid_input = |message| {
        ContinuationError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            message,
        ))
    };
    match error {
        WriteAtomicError::MissingFileName(path) => {
            invalid_input(format!("{}: target path has no file name", path.display()))
        }
        WriteAtomicError::Symlink(path) => {
            ContinuationError::value(format!("refusing symlink: {}", path.display()))
        }
        WriteAtomicError::NotRegularFile(path) => {
            invalid_input(format!("{}: refusing non-regular file", path.display()))
        }
        WriteAtomicError::NonDirectoryParent(path) => {
            invalid_input(format!("{}: refusing non-directory parent", path.display()))
        }
        WriteAtomicError::ParentChanged(path) => invalid_input(format!(
            "{}: directory changed during atomic write",
            path.display()
        )),
        WriteAtomicError::TempChanged(path) => invalid_input(format!(
            "{}: temporary file changed during atomic write",
            path.display()
        )),
        WriteAtomicError::TempCollision(_) => ContinuationError::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "temporary file collision",
        )),
        WriteAtomicError::Io(error) => ContinuationError::Io(error),
    }
}

/// Write fresh bytes atomically without replacing an existing target.
///
/// The parent directory identity is verified before creating an exclusive
/// `O_NOFOLLOW` temporary file and again before the temporary file is linked
/// into place. The link operation is atomic and fails with `AlreadyExists`
/// instead of overwriting a target created by another writer.
pub fn write_fresh_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    ensure_no_symlink_components(path).map_err(continuation_error_to_io)?;
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let parent_metadata = std::fs::symlink_metadata(parent)?;
    if !parent_metadata.file_type().is_dir()
        && !hermes_evolve_core::fs::is_trusted_os_symlink(parent, false)
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{}: refusing non-directory parent", parent.display()),
        ));
    }
    verify_parent_io(parent, &parent_metadata)?;
    let Some(file_name) = path.file_name() else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{}: target path has no file name", path.display()),
        ));
    };
    match std::fs::symlink_metadata(path) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() {
                return Err(symlink_error(path));
            }
            return Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!("{}: target already exists", path.display()),
            ));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    let base_name = file_name.to_string_lossy().into_owned();
    let process = std::process::id();
    let mut last_error: Option<std::io::Error> = None;
    for _ in 0..100 {
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temporary = parent.join(format!(".{base_name}.{process}.{counter}.tmp"));
        verify_parent_io(parent, &parent_metadata)?;
        match open_exclusive_regular(&temporary, parent, &parent_metadata) {
            Ok(mut file) => {
                let result = write_fresh_and_link(
                    &mut file,
                    &temporary,
                    path,
                    parent,
                    &parent_metadata,
                    bytes,
                );
                if result.is_err() {
                    remove_temporary(&temporary, parent, &parent_metadata);
                }
                return result;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                last_error = Some(error);
            }
            Err(error) => return Err(error),
        }
    }
    Err(last_error.unwrap_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "temporary file collision",
        )
    }))
}

/// Open a new exclusive regular file without following an existing symlink.
fn open_exclusive_regular(
    path: &Path,
    parent: &Path,
    parent_metadata: &std::fs::Metadata,
) -> std::result::Result<File, std::io::Error> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    apply_no_follow(&mut options)?;
    let file = options.open(path)?;
    let metadata = match file.metadata() {
        Ok(metadata) => metadata,
        Err(error) => {
            drop(file);
            remove_temporary(path, parent, parent_metadata);
            return Err(error);
        }
    };
    if !metadata.is_file() {
        drop(file);
        remove_temporary(path, parent, parent_metadata);
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{}: refusing non-regular file", path.display()),
        ));
    }
    Ok(file)
}

/// Write, sync, verify, and hard-link a fresh temporary file into place.
fn write_fresh_and_link(
    file: &mut File,
    temporary: &Path,
    path: &Path,
    parent: &Path,
    parent_metadata: &std::fs::Metadata,
    bytes: &[u8],
) -> std::io::Result<()> {
    file.write_all(bytes)?;
    file.flush()?;
    file.sync_all()?;
    verify_parent_io(parent, parent_metadata)?;
    verify_temporary_is_opened_file_io(temporary, file)?;
    std::fs::hard_link(temporary, path)?;
    std::fs::remove_file(temporary)?;
    Ok(())
}

/// Verify the parent directory still resolves to the same real directory.
///
/// The parent is a strict ancestor of the target, so the trusted macOS
/// operating-system links are accepted here; their lstat identity is as
/// stable as a real directory's, so the identity check is unaffected.
fn verify_parent(parent: &Path, expected: &std::fs::Metadata) -> Result<()> {
    ensure_no_symlink_components(parent)?;
    let current = std::fs::symlink_metadata(parent)?;
    let file_type = current.file_type();
    if !(file_type.is_dir()
        || (file_type.is_symlink() && hermes_evolve_core::fs::is_trusted_os_symlink(parent, false)))
    {
        return Err(ContinuationError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "{}: directory changed during atomic write",
                parent.display()
            ),
        )));
    }
    if !same_metadata(expected, &current) {
        return Err(ContinuationError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "{}: directory changed during atomic write",
                parent.display()
            ),
        )));
    }
    Ok(())
}

/// Verify the parent directory identity for the fresh-write path.
fn verify_parent_io(parent: &Path, expected: &std::fs::Metadata) -> std::io::Result<()> {
    verify_parent(parent, expected).map_err(continuation_error_to_io)
}

/// Remove a temporary file only while the parent directory is unchanged.
fn remove_temporary(temporary: &Path, parent: &Path, parent_metadata: &std::fs::Metadata) {
    if verify_parent(parent, parent_metadata).is_ok() {
        let _ = std::fs::remove_file(temporary);
    }
}

/// Verify the temporary path still refers to the regular file we opened.
fn verify_temporary_is_opened_file(temporary: &Path, file: &File) -> Result<()> {
    let current = std::fs::symlink_metadata(temporary)?;
    if !current.file_type().is_file() {
        return Err(not_regular_file(temporary));
    }
    let opened = file.metadata()?;
    if !opened.is_file() || !same_metadata(&current, &opened) {
        return Err(ContinuationError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "{}: temporary file changed during atomic write",
                temporary.display()
            ),
        )));
    }
    Ok(())
}

/// Verify the temporary-file identity for the fresh-write path.
fn verify_temporary_is_opened_file_io(temporary: &Path, file: &File) -> std::io::Result<()> {
    verify_temporary_is_opened_file(temporary, file).map_err(continuation_error_to_io)
}

/// Preserve I/O error kinds while converting validation errors for callers.
fn continuation_error_to_io(error: ContinuationError) -> std::io::Error {
    match error {
        ContinuationError::Io(error) => error,
        other => std::io::Error::new(std::io::ErrorKind::InvalidInput, other.to_string()),
    }
}

/// Build the I/O error reported for a symlink target.
fn symlink_error(path: &Path) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        format!("refusing symlink: {}", path.display()),
    )
}

/// Report whether two metadata snapshots describe the same file on Unix.
fn same_metadata(left: &std::fs::Metadata, right: &std::fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        left.dev() == right.dev() && left.ino() == right.ino()
    }
    #[cfg(not(unix))]
    {
        let _ = (left, right);
        true
    }
}

/// Build the error reported for a path that is not a regular file.
fn not_regular_file(path: &Path) -> ContinuationError {
    ContinuationError::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        format!("{}: refusing non-regular file", path.display()),
    ))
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
    let file = hermes_evolve_core::fs::open_regular_readonly_no_follow(path)?;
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

#[cfg(all(test, unix))]
mod tests {
    use std::io;
    use std::path::PathBuf;

    use hermes_evolve_core::fs::WriteAtomicError;

    use crate::error::ContinuationError;

    fn assert_invalid_input(error: ContinuationError, expected: &str) {
        match error {
            ContinuationError::Io(error) => {
                assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
                assert_eq!(error.to_string(), expected);
            }
            other => panic!("unexpected error variant: {other:?}"),
        }
    }

    #[test]
    fn atomic_write_errors_preserve_continuation_contract() {
        let path = PathBuf::from("artifact.txt");
        assert_invalid_input(
            super::core_write_error(WriteAtomicError::NotRegularFile(path.clone())),
            &format!("{}: refusing non-regular file", path.display()),
        );
        assert_invalid_input(
            super::core_write_error(WriteAtomicError::MissingFileName(path.clone())),
            &format!("{}: target path has no file name", path.display()),
        );
    }

    #[test]
    fn symlink_components_refuse_user_links_as_ancestor_and_leaf() -> io::Result<()> {
        let temp = tempfile::tempdir()?;
        std::fs::create_dir(temp.path().join("actual"))?;
        std::os::unix::fs::symlink("actual", temp.path().join("linked"))?;

        // On macOS the temporary directory itself lives under the trusted
        // root-owned /var link, so the clean case also regression-tests that
        // system temporary paths stay walkable.
        match super::ensure_no_symlink_components(&temp.path().join("actual").join("file.txt")) {
            Ok(()) => {}
            Err(error) => panic!("clean path must be walkable: {error}"),
        }
        for refused in [
            temp.path().join("linked").join("file.txt"),
            temp.path().join("linked"),
        ] {
            match super::ensure_no_symlink_components(&refused) {
                Ok(()) => panic!("user symlink must be refused: {}", refused.display()),
                Err(error) => {
                    assert!(error.to_string().contains("refusing symlink"));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn o_nofollow_flag_matches_target_architecture() {
        #[cfg(all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "riscv64",
                target_arch = "s390x",
                target_arch = "loongarch64",
                target_arch = "mips",
                target_arch = "mips64",
                target_arch = "sparc",
                target_arch = "sparc64"
            )
        ))]
        {
            assert_eq!(super::o_nofollow_flag(), Some(0x2_0000));
        }

        #[cfg(all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k"
            )
        ))]
        {
            assert_eq!(super::o_nofollow_flag(), Some(0x8000));
        }

        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "dragonfly"
        ))]
        {
            assert_eq!(super::o_nofollow_flag(), Some(0x0100));
        }
    }
}
