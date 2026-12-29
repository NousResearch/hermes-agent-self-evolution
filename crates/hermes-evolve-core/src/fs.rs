//! Atomic file writes through exclusive sibling temporary files.
//!
//! The canonical `write_atomic` helper merges the security contracts of the
//! former per-crate copies: full symbolic-link refusal for the target and its
//! ancestors, `O_NOFOLLOW` on the temporary-file open where supported, an
//! owner-only default mode with existing-mode preservation on Unix, identity
//! re-verification around the temporary file and parent directory, an atomic
//! rename, best-effort parent-directory sync after rename, and temporary-file
//! cleanup on failure. The only links ever traversed are the root-owned macOS
//! operating-system symlinks `/var`, `/tmp`, and `/etc`, and only as strict
//! ancestors of a longer path, never as the leaf target itself.

use std::fs::{File, Metadata, OpenOptions};
use std::io::{self, Read as _, Write as _};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest as _, Sha256};
use zeroize::Zeroizing;

use crate::EvolutionError;

/// A structured failure from an atomic file write.
#[derive(Debug)]
pub enum WriteAtomicError {
    /// The target path has no final file name.
    MissingFileName(PathBuf),
    /// The target, a temporary path, or an ancestor is a symbolic link.
    Symlink(PathBuf),
    /// A target or temporary path does not name a regular file.
    NotRegularFile(PathBuf),
    /// The target's parent is not a directory.
    NonDirectoryParent(PathBuf),
    /// The parent directory changed during the write.
    ParentChanged(PathBuf),
    /// The temporary file changed during the write.
    TempChanged(PathBuf),
    /// Temporary-file creation exhausted its retries without an I/O error.
    TempCollision(PathBuf),
    /// An underlying filesystem operation failed.
    Io(io::Error),
}

impl From<io::Error> for WriteAtomicError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

type Result<T> = std::result::Result<T, WriteAtomicError>;

/// Counter used to build unique sibling temporary names for atomic writes.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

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

#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    any(target_arch = "mips", target_arch = "mips64")
))]
const O_NONBLOCK: Option<i32> = Some(0x0080);
#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    any(target_arch = "sparc", target_arch = "sparc64")
))]
const O_NONBLOCK: Option<i32> = Some(0x4000);
#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    not(any(
        target_arch = "mips",
        target_arch = "mips64",
        target_arch = "sparc",
        target_arch = "sparc64"
    ))
))]
const O_NONBLOCK: Option<i32> = Some(0x0800);
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
))]
const O_NONBLOCK: Option<i32> = Some(0x0004);
#[cfg(all(
    unix,
    not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))
))]
const O_NONBLOCK: Option<i32> = None;

/// Maximum accepted size of an API key file.
pub const MAX_API_KEY_FILE_BYTES: u64 = 4096;

/// Apply `O_NOFOLLOW | O_NONBLOCK` in a single `custom_flags` call.
///
/// `OpenOptionsExt::custom_flags` replaces prior custom flags instead of
/// OR-ing them, so both flags must be combined here.
#[cfg(unix)]
fn apply_no_follow_and_nonblocking(options: &mut OpenOptions) -> std::io::Result<()> {
    use std::os::unix::fs::OpenOptionsExt;

    let no_follow = O_NOFOLLOW.ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "O_NOFOLLOW is unsupported on this Unix target",
        )
    })?;
    let nonblock = O_NONBLOCK.ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "O_NONBLOCK is unsupported on this Unix target",
        )
    })?;
    options.custom_flags(no_follow | nonblock);
    Ok(())
}

/// Open a regular file for reading without following a leaf symbolic link.
///
/// Every existing ancestor is checked for symbolic links before opening. Unix
/// opens use `O_NOFOLLOW | O_NONBLOCK` so leaf links are refused and FIFOs
/// cannot block the open; Windows opens the reparse point itself and refuses
/// it when the opened handle reports the reparse-point attribute, whatever
/// the reparse tag. Metadata from the opened handle must still describe a
/// regular file.
pub fn open_regular_readonly_no_follow(path: &Path) -> io::Result<File> {
    ensure_no_symlink_components(path).map_err(|error| match error {
        WriteAtomicError::Io(error) => error,
        _ => io::Error::new(
            io::ErrorKind::InvalidInput,
            "path must not traverse a symbolic link",
        ),
    })?;
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    apply_no_follow_and_nonblocking(&mut options)?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = options.open(path)?;
    let metadata = file.metadata()?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
        if (metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "path is a reparse point",
            ));
        }
    }
    if !metadata.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "path is not a regular file",
        ));
    }
    Ok(file)
}

/// Read at most `max_bytes` from a regular file without following links.
pub fn read_regular_file_bounded(path: &Path, max_bytes: usize) -> io::Result<Vec<u8>> {
    let file = open_regular_readonly_no_follow(path)?;
    let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    if file.metadata()?.len() > limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "regular file exceeds the read limit",
        ));
    }
    let mut bytes = Vec::new();
    file.take(limit.saturating_add(1)).read_to_end(&mut bytes)?;
    if bytes.len() > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "regular file exceeds the read limit",
        ));
    }
    Ok(bytes)
}

/// Read a bounded UTF-8 regular file without following links.
pub fn read_regular_string_bounded(path: &Path, max_bytes: usize) -> io::Result<String> {
    String::from_utf8(read_regular_file_bounded(path, max_bytes)?)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

/// Fill `dest` from the operating system cryptographic random source.
///
/// Any operating-system failure is returned; no predictable fallback is used.
pub fn fill_random_bytes(dest: &mut [u8]) -> io::Result<()> {
    getrandom::fill(dest).map_err(io::Error::other)
}

/// Return `num_bytes` operating-system random bytes as lowercase hexadecimal.
pub fn random_hex(num_bytes: usize) -> io::Result<String> {
    let mut bytes = vec![0_u8; num_bytes];
    fill_random_bytes(&mut bytes)?;
    Ok(hex::encode(bytes))
}

/// Read a bounded UTF-8 API key from an owner-only regular file.
///
/// Trailing CR/LF characters are removed. Every other whitespace or control
/// character is rejected, and errors never include the file contents.
pub fn read_api_key_file(path: &Path) -> crate::Result<String> {
    let file = open_regular_readonly_no_follow(path)?;
    let metadata = file.metadata()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o077 != 0 {
            return Err(invalid_api_key_file(
                path,
                "permissions must be owner-only (0600 or 0400)",
            ));
        }
    }
    if metadata.len() > MAX_API_KEY_FILE_BYTES {
        return Err(invalid_api_key_file(path, "file exceeds 4096 bytes"));
    }

    // Preallocate the whole bounded read so `read_to_end` never grows the
    // buffer and frees an un-zeroized copy of the contents: one byte over the
    // limit proves an over-limit file is over it, and one spare byte keeps
    // the buffer from ever being full, the only state in which it grows.
    let capacity = usize::try_from(MAX_API_KEY_FILE_BYTES + 2).unwrap_or_default();
    let mut bytes = Zeroizing::new(Vec::with_capacity(capacity));
    file.take(MAX_API_KEY_FILE_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_API_KEY_FILE_BYTES {
        return Err(invalid_api_key_file(path, "file exceeds 4096 bytes"));
    }
    let key = std::str::from_utf8(bytes.as_slice())
        .map_err(|_| invalid_api_key_file(path, "contents must be valid UTF-8"))?
        .trim_end_matches(&['\r', '\n'][..]);
    if key.is_empty()
        || key
            .chars()
            .any(|character| character.is_whitespace() || character.is_control())
    {
        return Err(invalid_api_key_file(
            path,
            "key must be non-empty and contain no whitespace or control characters",
        ));
    }
    Ok(key.to_owned())
}

/// Build an API key validation error without exposing file contents.
fn invalid_api_key_file(path: &Path, reason: &str) -> EvolutionError {
    EvolutionError::Value(format!("invalid API key file {}: {reason}", path.display()))
}

/// Report whether `path` is a symbolic link, including dangling links.
fn is_symlink(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_symlink())
}

/// Trusted macOS operating-system symlinks: the literal prefix and the exact
/// Apple destinations accepted for it.
///
/// macOS exposes `/var`, `/tmp`, and `/etc` as root-owned symlinks into
/// `/private`, so every system temporary directory under `/var/folders` and
/// every `/tmp` path traverses one of them.
const TRUSTED_MACOS_OS_SYMLINKS: [(&str, [&str; 2]); 3] = [
    ("/var", ["private/var", "/private/var"]),
    ("/tmp", ["private/tmp", "/private/tmp"]),
    ("/etc", ["private/etc", "/private/etc"]),
];

/// Report whether `(path, target)` names a trusted macOS OS ancestor symlink.
///
/// This pure predicate over `TRUSTED_MACOS_OS_SYMLINKS` accepts only a
/// non-leaf `path` that is literally `/var`, `/tmp`, or `/etc` whose `target`
/// is the exact Apple destination recorded for that prefix. Leaf paths, other
/// or longer prefixes, and every other destination are rejected, so the table is
/// testable on any platform and fails closed everywhere.
pub fn is_trusted_macos_os_ancestor_target(path: &Path, target: &Path, is_leaf: bool) -> bool {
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

/// Report whether `path` is a macOS operating-system symlink trusted as a
/// strict ancestor of a longer path.
///
/// The trust contract holds only when every condition is verified on disk:
/// `is_leaf` is false (the leaf target itself is never trusted), `path` is
/// literally `/var`, `/tmp`, or `/etc`, the link is owned by root (`uid` 0),
/// and [`std::fs::read_link`] returns the exact Apple destination for that
/// prefix. Every other platform, owner, prefix, or destination fails closed,
/// so user-planted symlinks keep being refused. `O_NOFOLLOW` and `(dev, ino)`
/// identity checks only ever examine the final component, so trusting these
/// root-owned ancestors composes with them without weakening either.
#[cfg(target_os = "macos")]
pub fn is_trusted_os_symlink(path: &Path, is_leaf: bool) -> bool {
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
pub fn is_trusted_os_symlink(_path: &Path, _is_leaf: bool) -> bool {
    false
}

/// Report whether `path` is a symbolic link no caller may traverse.
///
/// The only links accepted are the trusted macOS operating-system ancestors
/// reported by [`is_trusted_os_symlink`]; every other link, including every
/// link checked as the leaf of a path, is untrusted.
fn is_untrusted_symlink(path: &Path, is_leaf: bool) -> bool {
    is_symlink(path) && !is_trusted_os_symlink(path, is_leaf)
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
/// exception, and only while checked as a strict ancestor: a path that ends
/// at one of them, or that traverses any other link, still reports a symbolic
/// link.
fn has_symlink_component(path: &Path) -> bool {
    walk_symlink_components(path, false)
}

/// Reports whether `path` or any existing ancestor is an untrusted symbolic
/// link while `path` names the parent directory of a longer target.
///
/// This is the parent-directory form of [`has_symlink_component`]: the final
/// component of `path` is itself a strict ancestor of the real target, so a
/// file directly beneath `/tmp`, `/var`, or `/etc` keeps its trusted
/// root-owned macOS operating-system link as the immediate parent. Every
/// other link stays refused, so a user-created symlink parent still fails
/// closed, and the target leaf keeps being checked separately by
/// [`has_symlink_component`].
fn has_symlink_component_for_parent(path: &Path) -> bool {
    walk_symlink_components(path, true)
}

/// Walk `path` component by component, reporting any untrusted symbolic link.
///
/// When `leaf_is_ancestor` is false, the final component is the leaf of the
/// walked path and every symlink in it is refused. When it is true, the path
/// names a parent directory of a longer target, so its final component is
/// trusted exactly like any other strict ancestor: only the root-owned macOS
/// operating-system links pass there, while every other final component,
/// including every user-created symlink, is still refused.
fn walk_symlink_components(path: &Path, leaf_is_ancestor: bool) -> bool {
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
        let is_target_leaf = is_leaf && !leaf_is_ancestor;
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
        if is_untrusted_symlink(&current, is_target_leaf) {
            return true;
        }
    }
    false
}

/// Refuse `path` when any existing component is a symbolic link.
fn ensure_no_symlink_components(path: &Path) -> Result<()> {
    if has_symlink_component(path) {
        return Err(refuse_symlink(path));
    }
    Ok(())
}

/// Refuse a parent `path` when any existing component is an untrusted
/// symbolic link.
///
/// The final component of `path` is the parent directory of a longer target,
/// so the trusted macOS operating-system links are accepted for it exactly
/// like for any other ancestor.
fn ensure_no_symlink_components_for_parent(path: &Path) -> Result<()> {
    if has_symlink_component_for_parent(path) {
        return Err(refuse_symlink(path));
    }
    Ok(())
}

/// Build the error reported when a path or ancestor is a symbolic link.
fn refuse_symlink(path: &Path) -> WriteAtomicError {
    WriteAtomicError::Symlink(path.to_path_buf())
}

/// Build the error reported when a path is not a regular file.
fn not_regular_file(path: &Path) -> WriteAtomicError {
    WriteAtomicError::NotRegularFile(path.to_path_buf())
}

/// Device and inode identity of a file.
///
/// Values are populated on Unix. Other platforms use zeros so identity
/// comparisons remain total while symbolic-link and regular-file checks still
/// apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileIdentity {
    dev: u64,
    ino: u64,
}

impl FileIdentity {
    /// Capture the identity reported by `metadata`.
    fn from_metadata(metadata: &Metadata) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Self {
                dev: metadata.dev(),
                ino: metadata.ino(),
            }
        }
        #[cfg(not(unix))]
        {
            let _ = metadata;
            Self { dev: 0, ino: 0 }
        }
    }

    /// Report whether two identities refer to the same file.
    fn same_as(self, other: Self) -> bool {
        self.dev == other.dev && self.ino == other.ino
    }
}

/// Report whether two metadata snapshots describe the same file on Unix.
fn same_file_identity(left: &Metadata, right: &Metadata) -> bool {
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

/// Write `bytes` atomically using the core error contract.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> crate::Result<()> {
    write_atomic_detailed(path, bytes).map_err(into_evolution_error)
}

/// Preserve the original pipeline error variant and message for each failure.
fn into_evolution_error(error: WriteAtomicError) -> EvolutionError {
    match error {
        WriteAtomicError::MissingFileName(_) => {
            EvolutionError::Value("target path has no file name".to_owned())
        }
        WriteAtomicError::Symlink(path) => {
            EvolutionError::Value(format!("refusing symlink: {}", path.display()))
        }
        WriteAtomicError::NotRegularFile(path) => {
            EvolutionError::Value(format!("{}: not a regular file", path.display()))
        }
        WriteAtomicError::NonDirectoryParent(path) => {
            EvolutionError::Value(format!("{}: not a directory", path.display()))
        }
        WriteAtomicError::ParentChanged(path) => EvolutionError::Value(format!(
            "{}: directory changed during atomic write",
            path.display()
        )),
        WriteAtomicError::TempChanged(path) => EvolutionError::Value(format!(
            "{}: temporary file changed during atomic write",
            path.display()
        )),
        WriteAtomicError::TempCollision(_) => EvolutionError::Io(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "temporary file collision",
        )),
        WriteAtomicError::Io(error) => EvolutionError::Io(error),
    }
}

/// Write `bytes` atomically by creating a sibling temporary file and renaming.
///
/// Existing symbolic links and non-regular targets are refused, and the parent
/// directory must already exist as a real directory. On Unix the existing
/// target mode is preserved and new files default to `0o600`; the temporary
/// file is opened exclusively with `O_NOFOLLOW` where supported, synced before
/// rename, and the parent directory is synced best-effort after rename.
/// Ancestor symlinks, the parent directory identity, and the temporary file
/// identity are re-verified around temp creation and immediately before
/// rename.
pub fn write_atomic_detailed(path: &Path, bytes: &[u8]) -> Result<()> {
    ensure_no_symlink_components(path)?;
    let existing_mode = existing_target_mode(path)?;
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let parent_metadata = std::fs::symlink_metadata(parent)?;
    verify_directory_metadata(parent, &parent_metadata)?;
    let Some(file_name) = path.file_name() else {
        return Err(WriteAtomicError::MissingFileName(path.to_path_buf()));
    };
    let base_name = file_name.to_string_lossy().into_owned();
    let base_name = if base_name.len() > 192 {
        hex::encode(Sha256::digest(base_name.as_bytes()))
    } else {
        base_name
    };
    let process = std::process::id();
    let mut last_error: Option<std::io::Error> = None;
    for _ in 0..100 {
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temporary = parent.join(format!(".{base_name}.{process}.{counter}.tmp"));
        ensure_no_symlink_components(&temporary)?;
        verify_parent(parent, &parent_metadata)?;
        validate_target_path(path)?;
        match temp_open_options().and_then(|options| options.open(&temporary)) {
            Ok(file) => {
                let outcome = finish_atomic_write(
                    file,
                    &temporary,
                    path,
                    parent,
                    &parent_metadata,
                    existing_mode,
                    bytes,
                );
                if let Err(error) = outcome {
                    remove_temporary(&temporary, parent, &parent_metadata);
                    return Err(error);
                }
                return Ok(());
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                last_error = Some(error);
            }
            Err(error) => return Err(WriteAtomicError::Io(error)),
        }
    }
    match last_error {
        Some(error) => Err(WriteAtomicError::Io(error)),
        None => Err(WriteAtomicError::TempCollision(path.to_path_buf())),
    }
}

/// Open options that create an exclusive owner-only temporary file on Unix.
///
/// `O_NOFOLLOW` is applied where its platform value is known, failing closed
/// otherwise, so a temporary path swapped for a symbolic link is never
/// followed.
// The Result return type keeps signature parity with the #[cfg(unix)] body,
// whose apply_no_follow call can fail; non-Unix builds never error here.
#[cfg_attr(not(unix), allow(clippy::unnecessary_wraps))]
fn temp_open_options() -> std::io::Result<OpenOptions> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    apply_no_follow(&mut options)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    Ok(options)
}

/// Return the existing target file mode on Unix, rejecting links and non-files.
fn existing_target_mode(path: &Path) -> Result<Option<u32>> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() {
                return Err(refuse_symlink(path));
            }
            if !metadata.file_type().is_file() {
                return Err(not_regular_file(path));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                Ok(Some(metadata.permissions().mode() & 0o777))
            }
            #[cfg(not(unix))]
            {
                let _ = metadata;
                Ok(None)
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(WriteAtomicError::Io(error)),
    }
}

/// Apply a preserved target mode to the opened temporary file.
#[cfg(unix)]
fn apply_file_mode(file: &File, mode: Option<u32>) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    if let Some(mode) = mode {
        file.set_permissions(std::fs::Permissions::from_mode(mode))?;
    }
    Ok(())
}

/// Non-Unix platforms keep their default temporary permissions.
// The Result return type keeps signature parity with the #[cfg(unix)]
// implementation above, which can fail; this stub never errors.
#[allow(clippy::unnecessary_wraps)]
#[cfg(not(unix))]
fn apply_file_mode(_file: &File, _mode: Option<u32>) -> Result<()> {
    Ok(())
}

/// Write, flush, sync, and rename a verified temporary file.
fn finish_atomic_write(
    mut file: File,
    temporary: &Path,
    path: &Path,
    parent: &Path,
    parent_metadata: &Metadata,
    existing_mode: Option<u32>,
    bytes: &[u8],
) -> Result<()> {
    verify_parent(parent, parent_metadata)?;
    let opened = file.metadata()?;
    if !opened.is_file() {
        return Err(not_regular_file(temporary));
    }
    let temporary_identity = FileIdentity::from_metadata(&opened);
    verify_temporary(temporary, temporary_identity)?;
    apply_file_mode(&file, existing_mode)?;
    let written = file.write_all(bytes);
    let written = written.and_then(|()| file.flush());
    let written = written.and_then(|()| file.sync_all());
    drop(file);
    written.map_err(WriteAtomicError::Io)?;
    verify_parent(parent, parent_metadata)?;
    ensure_no_symlink_components(path)?;
    verify_temporary(temporary, temporary_identity)?;
    validate_target_path(path)?;
    std::fs::rename(temporary, path).map_err(WriteAtomicError::Io)?;
    if let Ok(directory) = File::open(parent) {
        let _ = directory.sync_all();
    }
    Ok(())
}

/// Verify the parent directory still resolves to the same real directory.
///
/// The parent is a strict ancestor of the target, so the trusted macOS
/// operating-system links are accepted here, including when one of them is
/// the immediate parent of a file written directly beneath `/tmp`, `/var`,
/// or `/etc`; their lstat identity is as stable as a real directory's, so
/// the identity check is unaffected.
fn verify_parent(parent: &Path, expected: &Metadata) -> Result<()> {
    ensure_no_symlink_components_for_parent(parent)?;
    let current = std::fs::symlink_metadata(parent)?;
    let file_type = current.file_type();
    if file_type.is_symlink() {
        if !is_trusted_os_symlink(parent, false) {
            return Err(refuse_symlink(parent));
        }
    } else if !file_type.is_dir() {
        return Err(WriteAtomicError::ParentChanged(parent.to_path_buf()));
    }
    if !same_file_identity(expected, &current) {
        return Err(WriteAtomicError::ParentChanged(parent.to_path_buf()));
    }
    Ok(())
}

/// Verify the temporary path is still the regular file we opened.
fn verify_temporary(path: &Path, expected: FileIdentity) -> Result<()> {
    let metadata = std::fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() {
        return Err(refuse_symlink(path));
    }
    if !metadata.file_type().is_file() {
        return Err(not_regular_file(path));
    }
    if !FileIdentity::from_metadata(&metadata).same_as(expected) {
        return Err(WriteAtomicError::TempChanged(path.to_path_buf()));
    }
    Ok(())
}

/// Reject a target path that is a symlink or a non-regular file.
fn validate_target_path(path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() {
                return Err(refuse_symlink(path));
            }
            if !metadata.file_type().is_file() {
                return Err(not_regular_file(path));
            }
            Ok(())
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(WriteAtomicError::Io(error)),
    }
}

/// Reject symbolic links and non-directories for an existing parent path.
///
/// The path is always the parent of a target, never a target itself, so a
/// trusted macOS operating-system link resolves to a real directory and is
/// accepted; every other link is refused.
fn verify_directory_metadata(path: &Path, metadata: &Metadata) -> Result<()> {
    let file_type = metadata.file_type();
    if file_type.is_symlink() {
        if !is_trusted_os_symlink(path, false) {
            return Err(refuse_symlink(path));
        }
        return Ok(());
    }
    if !file_type.is_dir() {
        return Err(WriteAtomicError::NonDirectoryParent(path.to_path_buf()));
    }
    Ok(())
}

/// Remove a temporary file only while the parent directory is unchanged.
fn remove_temporary(temporary: &Path, parent: &Path, parent_metadata: &Metadata) {
    if verify_parent(parent, parent_metadata).is_ok() {
        let _ = std::fs::remove_file(temporary);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::fs;
    use std::io;
    use std::path::Path;
    #[cfg(unix)]
    use std::path::PathBuf;

    #[cfg(target_os = "macos")]
    use super::verify_parent;
    use super::write_atomic;
    #[cfg(unix)]
    use super::{MAX_API_KEY_FILE_BYTES, read_api_key_file};
    #[cfg(unix)]
    use super::{has_symlink_component, has_symlink_component_for_parent};
    use super::{is_trusted_macos_os_ancestor_target, is_trusted_os_symlink};
    use crate::EvolutionError;

    #[test]
    fn trusted_macos_table_accepts_only_exact_ancestor_pairs() {
        for (prefix, target) in [
            ("/var", "private/var"),
            ("/var", "/private/var"),
            ("/tmp", "private/tmp"),
            ("/tmp", "/private/tmp"),
            ("/etc", "private/etc"),
            ("/etc", "/private/etc"),
        ] {
            assert!(is_trusted_macos_os_ancestor_target(
                Path::new(prefix),
                Path::new(target),
                false
            ));
        }
    }

    #[test]
    fn trusted_macos_table_rejects_leaves_and_every_other_pair() {
        for (prefix, target) in [
            ("/var", "private/var"),
            ("/tmp", "private/tmp"),
            ("/etc", "private/etc"),
        ] {
            assert!(!is_trusted_macos_os_ancestor_target(
                Path::new(prefix),
                Path::new(target),
                true
            ));
        }
        for (prefix, target) in [
            ("/var", "/evil"),
            ("/var", "var"),
            ("/var", "private/tmp"),
            ("/var", "private/var/.."),
            ("/var", "private/var/"),
            ("/var/foo", "private/var"),
            ("/tmp/evil", "private/tmp"),
            ("/etc", "private/var"),
            ("/home", "private/var"),
            ("var", "private/var"),
            ("/var/", "private/var"),
        ] {
            assert!(!is_trusted_macos_os_ancestor_target(
                Path::new(prefix),
                Path::new(target),
                false
            ));
        }
    }

    #[test]
    fn trusted_os_symlink_never_accepts_a_leaf() {
        for prefix in ["/var", "/tmp", "/etc"] {
            assert!(!is_trusted_os_symlink(Path::new(prefix), true));
        }
    }

    #[test]
    fn trusted_table_accepts_os_links_as_parents_but_never_as_leaves() {
        // Simulates the macOS walk decisions for a file written directly
        // beneath a trusted root-owned operating-system link: the link is the
        // immediate parent and is accepted as a strict ancestor, while the
        // same link as the target leaf, a symlinked leaf beneath it, and a
        // symlinked directory beneath it all stay refused.
        for (prefix, destination) in [
            ("/var", "private/var"),
            ("/tmp", "private/tmp"),
            ("/etc", "private/etc"),
        ] {
            assert!(is_trusted_macos_os_ancestor_target(
                Path::new(prefix),
                Path::new(destination),
                false
            ));
            assert!(!is_trusted_macos_os_ancestor_target(
                Path::new(prefix),
                Path::new(destination),
                true
            ));
        }
        for (path, is_leaf) in [("/tmp/evil-link", true), ("/tmp/dir-link", false)] {
            assert!(!is_trusted_macos_os_ancestor_target(
                Path::new(path),
                Path::new("private/tmp"),
                is_leaf
            ));
        }
        // The leaf decision returns before any disk access, so a symlinked
        // leaf directly beneath /tmp stays untrusted on every platform.
        assert!(!is_trusted_os_symlink(Path::new("/tmp/evil-link"), true));
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn trusted_os_symlink_is_disabled_outside_macos() {
        for prefix in ["/var", "/tmp", "/etc"] {
            assert!(!is_trusted_os_symlink(Path::new(prefix), false));
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn trusted_os_symlink_accepts_root_owned_os_prefixes_on_macos() {
        for prefix in ["/var", "/tmp", "/etc"] {
            assert!(is_trusted_os_symlink(Path::new(prefix), false));
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn parent_checks_accept_a_trusted_os_link_as_the_immediate_parent() {
        // The exact confinement-bug scenario: a file directly beneath /tmp,
        // /var, or /etc has the trusted link as its immediate parent, so the
        // parent walk and parent verification must accept it while the target
        // walk keeps refusing the link as a leaf.
        for prefix in ["/var", "/tmp", "/etc"] {
            let metadata = fs::symlink_metadata(prefix).unwrap();
            assert!(!has_symlink_component_for_parent(Path::new(prefix)));
            assert!(has_symlink_component(Path::new(prefix)));
            assert!(verify_parent(Path::new(prefix), &metadata).is_ok());
        }
    }

    #[cfg(unix)]
    #[test]
    fn has_symlink_component_refuses_user_ancestor_and_leaf_links() {
        let temp = tempfile::tempdir().unwrap();
        fs::create_dir(temp.path().join("actual")).unwrap();
        std::os::unix::fs::symlink("actual", temp.path().join("linked")).unwrap();

        // A clean path through the system temporary directory stays walkable
        // (on macOS it lives under the trusted root-owned /var link), while
        // user links are still refused as ancestors and as the leaf.
        assert!(!has_symlink_component(
            &temp.path().join("actual").join("file.txt")
        ));
        assert!(has_symlink_component(
            &temp.path().join("linked").join("file.txt")
        ));
        assert!(has_symlink_component(&temp.path().join("linked")));
    }

    #[cfg(unix)]
    #[test]
    fn has_symlink_component_for_parent_accepts_real_dirs_and_refuses_user_links() {
        let temp = tempfile::tempdir().unwrap();
        let actual = temp.path().join("actual");
        fs::create_dir(&actual).unwrap();
        let linked = temp.path().join("linked");
        std::os::unix::fs::symlink("actual", &linked).unwrap();

        // Real parent directories stay accepted, including the system
        // temporary directory the tempdir lives in, while a user-created
        // symlink parent is still strictly refused.
        assert!(!has_symlink_component_for_parent(temp.path()));
        assert!(!has_symlink_component_for_parent(&actual));
        assert!(has_symlink_component_for_parent(&linked));
        assert!(has_symlink_component(&linked.join("file.json")));
    }

    #[cfg(unix)]
    #[test]
    fn has_symlink_component_refuses_dotdot_escape_through_user_link() {
        let temp = tempfile::tempdir().unwrap();
        fs::create_dir(temp.path().join("real")).unwrap();
        std::os::unix::fs::symlink("real", temp.path().join("alias")).unwrap();

        let current = std::env::current_dir().unwrap();
        let mut relative = PathBuf::new();
        for _ in current.ancestors().skip(1) {
            relative.push("..");
        }
        let suffix = temp
            .path()
            .strip_prefix("/")
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))
            .unwrap();
        relative.push(suffix);

        let clean = relative.join("real").join("fresh");
        assert!(!has_symlink_component(&clean));

        let escaped = relative.join("alias").join("..").join("escaped");
        assert!(has_symlink_component(&escaped));
    }

    #[cfg(unix)]
    fn write_api_key(path: &Path, contents: &[u8], mode: u32) {
        use std::os::unix::fs::PermissionsExt;

        fs::write(path, contents).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    }

    #[cfg(unix)]
    fn assert_api_key_error_without_secret(path: &Path, secret: &str) {
        let message = read_api_key_file(path).unwrap_err().to_string();
        assert!(
            !message.contains(secret),
            "API key error exposed key material"
        );
    }

    #[cfg(unix)]
    #[test]
    fn read_api_key_file_accepts_owner_only_files_and_trims_newlines() {
        let temp = tempfile::tempdir().unwrap();
        for (name, mode, contents) in [
            ("read-write", 0o600, &b"test-api-key\r\n"[..]),
            ("read-only", 0o400, &b"test-api-key\n"[..]),
        ] {
            let path = temp.path().join(name);
            write_api_key(&path, contents, mode);
            assert_eq!(read_api_key_file(&path).unwrap(), "test-api-key");
        }
    }

    #[cfg(unix)]
    #[test]
    fn read_api_key_file_rejects_symlink_target() {
        let temp = tempfile::tempdir().unwrap();
        let target = temp.path().join("target");
        write_api_key(&target, b"secret-marker\n", 0o600);
        let link = temp.path().join("link");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert_api_key_error_without_secret(&link, "secret-marker");
    }

    #[cfg(unix)]
    #[test]
    fn read_api_key_file_rejects_symlink_parent() {
        let temp = tempfile::tempdir().unwrap();
        let actual = temp.path().join("actual");
        fs::create_dir(&actual).unwrap();
        let target = actual.join("key");
        write_api_key(&target, b"secret-marker\n", 0o600);
        let linked = temp.path().join("linked");
        std::os::unix::fs::symlink(&actual, &linked).unwrap();
        assert_api_key_error_without_secret(&linked.join("key"), "secret-marker");
    }

    #[cfg(unix)]
    #[test]
    fn read_api_key_file_rejects_group_and_world_access() {
        let temp = tempfile::tempdir().unwrap();
        for mode in [0o644, 0o640, 0o666] {
            let path = temp.path().join(format!("key-{mode:o}"));
            write_api_key(&path, b"secret-marker\n", mode);
            assert_api_key_error_without_secret(&path, "secret-marker");
        }
    }

    #[cfg(unix)]
    #[test]
    fn read_api_key_file_rejects_directory() {
        let temp = tempfile::tempdir().unwrap();
        let error = read_api_key_file(temp.path()).unwrap_err();
        assert!(error.to_string().contains("not a regular file"));
    }

    #[cfg(unix)]
    #[test]
    fn read_api_key_file_rejects_empty_whitespace_and_control_contents() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("empty");
        write_api_key(&path, b"", 0o600);
        assert_api_key_error_without_secret(&path, "secret-marker");

        for (name, contents) in [
            ("whitespace", &b" \t\r\n"[..]),
            ("embedded-newline", &b"secret-marker\nsuffix"[..]),
            ("control", &b"secret-marker\0suffix"[..]),
        ] {
            let path = temp.path().join(name);
            write_api_key(&path, contents, 0o600);
            assert_api_key_error_without_secret(&path, "secret-marker");
        }
    }

    #[cfg(unix)]
    #[test]
    fn read_api_key_file_rejects_oversized_contents_without_echoing() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("oversized");
        let max_bytes = usize::try_from(MAX_API_KEY_FILE_BYTES).unwrap();
        let contents = "secret-marker".repeat(max_bytes);
        assert!(contents.len() > max_bytes);
        write_api_key(&path, contents.as_bytes(), 0o600);
        assert_api_key_error_without_secret(&path, "secret-marker");
    }

    /// Assert no sibling temporary files remain next to `name`.
    fn assert_no_temp_files(parent: &Path, name: &str) {
        let prefix = format!(".{name}.");
        let leftovers = fs::read_dir(parent)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(prefix.as_str())
            })
            .count();
        assert_eq!(leftovers, 0, "temporary files left behind for {name}");
    }

    #[test]
    fn write_atomic_creates_and_overwrites() {
        let temp = tempfile::tempdir().unwrap();
        let target = temp.path().join("artifact.txt");
        write_atomic(&target, b"first").unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"first");
        write_atomic(&target, b"second").unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"second");
        assert_no_temp_files(temp.path(), "artifact.txt");
    }

    #[test]
    fn write_atomic_rejects_missing_parent() {
        let temp = tempfile::tempdir().unwrap();
        let target = temp.path().join("missing").join("artifact.txt");
        let error = write_atomic(&target, b"payload").unwrap_err();
        assert!(matches!(
            error,
            EvolutionError::Io(error) if error.kind() == io::ErrorKind::NotFound
        ));
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_refuses_symlink_target() {
        let temp = tempfile::tempdir().unwrap();
        let destination = temp.path().join("destination.txt");
        fs::write(&destination, "unchanged").unwrap();
        let link = temp.path().join("link.txt");
        std::os::unix::fs::symlink(&destination, &link).unwrap();
        let error = write_atomic(&link, b"blocked").unwrap_err();
        assert!(error.to_string().contains("refusing symlink"));
        assert_eq!(fs::read_to_string(&destination).unwrap(), "unchanged");
        assert_no_temp_files(temp.path(), "link.txt");
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_refuses_symlinked_parent() {
        let temp = tempfile::tempdir().unwrap();
        let actual = temp.path().join("actual");
        fs::create_dir(&actual).unwrap();
        let linked = temp.path().join("linked");
        std::os::unix::fs::symlink(&actual, &linked).unwrap();
        let error = write_atomic(&linked.join("artifact.txt"), b"blocked").unwrap_err();
        assert!(error.to_string().contains("refusing symlink"));
        assert!(!actual.join("artifact.txt").exists());
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_preserves_existing_mode() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let target = temp.path().join("artifact.txt");
        fs::write(&target, b"first").unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o604)).unwrap();
        write_atomic(&target, b"second").unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"second");
        let mode = fs::metadata(&target).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o604);
        assert_no_temp_files(temp.path(), "artifact.txt");
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_drops_special_permission_bits() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let target = temp.path().join("artifact.txt");
        fs::write(&target, b"first").unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o6754)).unwrap();
        write_atomic(&target, b"second").unwrap();
        let mode = fs::metadata(&target).unwrap().permissions().mode();
        assert_eq!(mode & 0o7777, 0o754);
    }

    #[test]
    fn write_atomic_hashes_long_temporary_names() {
        let temp = tempfile::tempdir().unwrap();
        let target = temp.path().join("x".repeat(250));
        write_atomic(&target, b"payload").unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"payload");
        let temporary_left = fs::read_dir(temp.path())
            .unwrap()
            .filter_map(Result::ok)
            .any(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"));
        assert!(!temporary_left);
    }

    #[test]
    fn random_hex_uses_requested_byte_lengths() {
        let first = super::random_hex(16).unwrap();
        let second = super::random_hex(16).unwrap();
        assert_eq!(first.len(), 32);
        assert_eq!(second.len(), 32);
        assert!(first.bytes().all(|byte| byte.is_ascii_hexdigit()));
        assert!(second.bytes().all(|byte| byte.is_ascii_hexdigit()));
        assert_ne!(first, second);
        assert_eq!(super::random_hex(0).unwrap(), "");
    }

    #[test]
    fn bounded_regular_reads_enforce_the_limit() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("artifact.txt");
        fs::write(&path, b"four").unwrap();
        assert_eq!(
            super::read_regular_string_bounded(&path, 4).unwrap(),
            "four"
        );
        assert!(super::read_regular_file_bounded(&path, 3).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn regular_read_refuses_leaf_and_ancestor_symlinks() {
        let temp = tempfile::tempdir().unwrap();
        let actual = temp.path().join("actual");
        fs::create_dir(&actual).unwrap();
        let target = actual.join("artifact.txt");
        fs::write(&target, b"payload").unwrap();
        let leaf = temp.path().join("leaf");
        std::os::unix::fs::symlink(&target, &leaf).unwrap();
        assert!(super::open_regular_readonly_no_follow(&leaf).is_err());
        let ancestor = temp.path().join("ancestor");
        std::os::unix::fs::symlink(&actual, &ancestor).unwrap();
        assert!(super::open_regular_readonly_no_follow(&ancestor.join("artifact.txt")).is_err());
        assert_eq!(
            super::read_regular_string_bounded(&target, 7).unwrap(),
            "payload"
        );
    }

    #[cfg(unix)]
    #[test]
    fn regular_read_refuses_fifo_without_blocking() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("pipeline");
        let status = std::process::Command::new("mkfifo")
            .arg(&path)
            .status()
            .unwrap();
        assert!(status.success());
        assert!(super::open_regular_readonly_no_follow(&path).is_err());
    }
}
