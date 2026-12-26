//! Symbolic-link refusal and regular-file opening for target inputs and outputs.

use std::fs::{File, OpenOptions};
use std::path::{Component, Path, PathBuf};

use crate::error::{Result, TargetsError};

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
/// exception, and only while checked as a strict ancestor; the shared trust
/// contract lives in [`hermes_evolve_core::fs::is_trusted_os_symlink`].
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
        return Err(not_regular_file(path));
    }
    Ok(file)
}

/// Write `bytes` atomically through an exclusive temporary file and rename.
///
/// The parent directory is verified immediately before the temporary file is
/// created and again before the rename, the temporary file is created
/// exclusively with `O_NOFOLLOW` on Unix, and the opened handle must refer to
/// a regular file. A target path swapped for a symbolic link between the
/// component check and the rename is refused rather than followed.
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    hermes_evolve_core::fs::write_atomic_detailed(path, bytes).map_err(core_write_error)
}

/// Convert a shared atomic-write error into the targets error type.
fn core_write_error(error: hermes_evolve_core::fs::WriteAtomicError) -> TargetsError {
    use hermes_evolve_core::fs::WriteAtomicError;

    let invalid_input = |message| {
        TargetsError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            message,
        ))
    };
    match error {
        WriteAtomicError::MissingFileName(path) => {
            invalid_input(format!("{}: target path has no file name", path.display()))
        }
        WriteAtomicError::Symlink(path) => {
            TargetsError::Contract(format!("refusing symlink: {}", path.display()))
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
        WriteAtomicError::TempCollision(_) => TargetsError::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "temporary file collision",
        )),
        WriteAtomicError::Io(error) => TargetsError::Io(error),
    }
}

/// Build the error reported for a path that is not a regular file.
fn not_regular_file(path: &Path) -> TargetsError {
    TargetsError::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        format!("{}: refusing non-regular file", path.display()),
    ))
}

#[cfg(all(test, unix))]
mod tests {
    use std::io;
    use std::path::PathBuf;

    use hermes_evolve_core::fs::WriteAtomicError;

    use crate::error::TargetsError;

    fn assert_invalid_input(error: TargetsError, expected: &str) {
        assert_eq!(error.kind_name(), "OSError");
        match error {
            TargetsError::Io(error) => {
                assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
                assert_eq!(error.to_string(), expected);
            }
            other => panic!("unexpected error variant: {other:?}"),
        }
    }

    #[test]
    fn atomic_write_errors_preserve_targets_contract() {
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
