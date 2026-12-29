//! Bounded filesystem helpers, Python-compatible numeric utilities, and input traits.

use std::cmp::Ordering;
use std::collections::VecDeque;
use std::ffi::{OsStr, OsString};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};
use serde_json::Value;

use crate::error::{Result, VerificationError};

/// Maximum bytes accepted for ordinary source and fact files.
pub const MAX_SOURCE_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum bytes accepted for panel and receipt documents.
pub const MAX_DOCUMENT_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum directory nesting depth accepted during workspace walks.
pub const MAX_DIR_DEPTH: usize = 32;
/// Maximum directory entries visited during workspace walks.
pub const MAX_DIR_ENTRIES: usize = 10_000;
/// Maximum total bytes inspected during workspace walks.
pub const MAX_TOTAL_BYTES: u64 = 128 * 1024 * 1024;

/// A file lock released explicitly on drop unless its handle is closed without unlocking.
pub(crate) struct FileLock {
    file: File,
    unlock_on_drop: bool,
}

#[cfg(unix)]
const SAFE_SUBPROCESS_ENV: [&str; 6] = ["PATH", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE", "TZ"];
#[cfg(unix)]
const DEFAULT_SUBPROCESS_PATH: &str = "/usr/local/bin:/usr/bin:/bin";

#[cfg(windows)]
const SAFE_SUBPROCESS_ENV: [&str; 7] = [
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
];

#[cfg(not(any(unix, windows)))]
const SAFE_SUBPROCESS_ENV: [&str; 8] = [
    "PATH", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL", "LC_CTYPE", "TZ",
];

/// Clear inherited environment variables on `command` and retain only minimal
/// non-secret OS runtime variables from `parent_env`.
pub(crate) fn sanitize_subprocess_env_from<I, K, V>(command: &mut Command, parent_env: I)
where
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<OsStr>,
    V: AsRef<OsStr>,
{
    command.env_clear();
    let mut saw_path = false;
    for (key, value) in parent_env {
        let Some(name) = key.as_ref().to_str() else {
            continue;
        };
        #[cfg(windows)]
        let allowed = SAFE_SUBPROCESS_ENV
            .iter()
            .any(|candidate| candidate.eq_ignore_ascii_case(name));
        #[cfg(not(windows))]
        let allowed = SAFE_SUBPROCESS_ENV.contains(&name);
        if !allowed {
            continue;
        }
        if name.eq_ignore_ascii_case("PATH") {
            if value.as_ref().is_empty() {
                continue;
            }
            saw_path = true;
        }
        command.env(key.as_ref(), value.as_ref());
    }
    #[cfg(unix)]
    if !saw_path {
        command.env("PATH", DEFAULT_SUBPROCESS_PATH);
    }
    #[cfg(not(unix))]
    let _ = saw_path;
}

/// Place a child command in its own process group so timeout termination
/// reaches descendants holding pipes open.
pub(crate) fn isolate_process_group(command: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        command.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        command.creation_flags(CREATE_NEW_PROCESS_GROUP);
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = command;
    }
}

/// Terminate an un-reaped child process together with its isolated process
/// group or tree, then reap it.
pub(crate) fn terminate_process_group(child: &mut Child) {
    #[cfg(unix)]
    {
        use std::process::Stdio;
        let target = format!("-{}", child.id());
        let sent = Command::new("/bin/kill")
            .args(["-KILL", &target])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok();
        if !sent {
            let _ = Command::new("kill")
                .args(["-KILL", &target])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }
    #[cfg(windows)]
    {
        use std::process::Stdio;
        let _ = Command::new("taskkill")
            .args(["/PID", &child.id().to_string(), "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(unix)]
const SAFE_SUBPROCESS_ENV: [&str; 6] = ["PATH", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE", "TZ"];
#[cfg(unix)]
const DEFAULT_SUBPROCESS_PATH: &str = "/usr/local/bin:/usr/bin:/bin";

#[cfg(windows)]
const SAFE_SUBPROCESS_ENV: [&str; 7] = [
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
];

#[cfg(not(any(unix, windows)))]
const SAFE_SUBPROCESS_ENV: [&str; 8] = [
    "PATH", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL", "LC_CTYPE", "TZ",
];

/// Clear inherited environment variables on `command` and retain only minimal
/// non-secret OS runtime variables from `parent_env`.
pub(crate) fn sanitize_subprocess_env_from<I, K, V>(command: &mut Command, parent_env: I)
where
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<OsStr>,
    V: AsRef<OsStr>,
{
    command.env_clear();
    let mut saw_path = false;
    for (key, value) in parent_env {
        let Some(name) = key.as_ref().to_str() else {
            continue;
        };
        #[cfg(windows)]
        let allowed = SAFE_SUBPROCESS_ENV
            .iter()
            .any(|candidate| candidate.eq_ignore_ascii_case(name));
        #[cfg(not(windows))]
        let allowed = SAFE_SUBPROCESS_ENV.contains(&name);
        if !allowed {
            continue;
        }
        if name.eq_ignore_ascii_case("PATH") {
            if value.as_ref().is_empty() {
                continue;
            }
            saw_path = true;
        }
        command.env(key.as_ref(), value.as_ref());
    }
    #[cfg(unix)]
    if !saw_path {
        command.env("PATH", DEFAULT_SUBPROCESS_PATH);
    }
    #[cfg(not(unix))]
    let _ = saw_path;
}

/// Place a child command in its own process group so timeout termination
/// reaches descendants holding pipes open.
pub(crate) fn isolate_process_group(command: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        command.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        command.creation_flags(CREATE_NEW_PROCESS_GROUP);
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = command;
    }
}

/// Terminate an un-reaped child process together with its isolated process
/// group or tree, then reap it.
pub(crate) fn terminate_process_group(child: &mut Child) {
    #[cfg(unix)]
    {
        use std::process::Stdio;
        let target = format!("-{}", child.id());
        let sent = Command::new("/bin/kill")
            .args(["-KILL", &target])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok();
        if !sent {
            let _ = Command::new("kill")
                .args(["-KILL", &target])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }
    #[cfg(windows)]
    {
        use std::process::Stdio;
        let _ = Command::new("taskkill")
            .args(["/PID", &child.id().to_string(), "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

impl FileLock {
    /// Take ownership of a file handle whose lock will be released on drop; the caller acquires the lock.
    pub(crate) fn new(file: File) -> Self {
        Self {
            file,
            unlock_on_drop: true,
        }
    }

    /// Borrow the locked file.
    pub(crate) fn file(&self) -> &File {
        &self.file
    }

    /// Borrow the locked file mutably.
    pub(crate) fn file_mut(&mut self) -> &mut File {
        &mut self.file
    }

    /// Close the file without explicitly unlocking it, leaving any duplicated descriptors locked.
    #[cfg(unix)]
    pub(crate) fn close_without_unlock(mut self) {
        self.unlock_on_drop = false;
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        if self.unlock_on_drop {
            let _ = self.file.unlock();
        }
    }
}

#[cfg(not(unix))]
const CAMPAIGN_LOCK_FILE: &str = ".shared-confirmation.lock";

/// Lock one campaign folder across selection and publication.
#[cfg(unix)]
pub(crate) fn lock_campaign_folder(folder: &Path) -> Result<FileLock> {
    use std::os::unix::fs::MetadataExt as _;

    ensure_no_symlink_components(folder)?;
    let before = fs::symlink_metadata(folder)?;
    if before.file_type().is_symlink() || !before.is_dir() {
        return Err(VerificationError::Value(format!(
            "expected a campaign directory reached without symbolic links: {}",
            folder.display()
        )));
    }
    let directory = FileLock::new(File::open(folder)?);
    directory.file().lock()?;
    ensure_no_symlink_components(folder)?;
    let opened = directory.file().metadata()?;
    let after = fs::symlink_metadata(folder)?;
    if !opened.is_dir()
        || after.file_type().is_symlink()
        || !after.is_dir()
        || opened.dev() != before.dev()
        || opened.ino() != before.ino()
        || opened.dev() != after.dev()
        || opened.ino() != after.ino()
    {
        return Err(VerificationError::Value(format!(
            "campaign folder changed while it was locked: {}",
            folder.display()
        )));
    }
    Ok(directory)
}

#[cfg(not(unix))]
fn check_lock_path(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => Err(
            VerificationError::Value(format!("expected a regular lock file: {}", path.display())),
        ),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

#[cfg(not(unix))]
fn check_locked_file(path: &Path, file: &File) -> Result<()> {
    ensure_no_symlink_components(path)?;
    let after = fs::symlink_metadata(path)?;
    if after.file_type().is_symlink() || !after.is_file() || !file.metadata()?.is_file() {
        return Err(VerificationError::Value(format!(
            "expected a regular lock file: {}",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(windows)]
/// Lock a campaign folder through a reparse-point-refusing lock file.
pub(crate) fn lock_campaign_folder(folder: &Path) -> Result<FileLock> {
    use std::os::windows::fs::OpenOptionsExt as _;

    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    let path = folder.join(CAMPAIGN_LOCK_FILE);
    ensure_no_symlink_components(&path)?;
    check_lock_path(&path)?;
    let file = FileLock::new(
        fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(&path)?,
    );
    file.file().lock()?;
    check_locked_file(&path, file.file())?;
    Ok(file)
}

#[cfg(all(not(unix), not(windows)))]
/// Lock a campaign folder through a regular lock file.
pub(crate) fn lock_campaign_folder(folder: &Path) -> Result<FileLock> {
    let path = folder.join(CAMPAIGN_LOCK_FILE);
    ensure_no_symlink_components(&path)?;
    check_lock_path(&path)?;
    let file = FileLock::new(
        fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(&path)?,
    );
    file.file().lock()?;
    check_locked_file(&path, file.file())?;
    Ok(file)
}

/// Windows `FILE_ATTRIBUTE_REPARSE_POINT`: the attribute bit shared by
/// symbolic links, NTFS junctions, and every other reparse point.
#[cfg(any(windows, test))]
const WINDOWS_FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

/// Return whether Windows file attribute bits mark a reparse point.
#[cfg(any(windows, test))]
fn windows_reparse_bits(attributes: u32) -> bool {
    attributes & WINDOWS_FILE_ATTRIBUTE_REPARSE_POINT != 0
}

/// Return whether Windows metadata marks a reparse point, which covers the
/// symbolic links and NTFS junctions a file type check alone can miss.
#[cfg(windows)]
fn metadata_is_reparse_point(metadata: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt as _;
    windows_reparse_bits(metadata.file_attributes())
}

/// Non-Windows metadata has no reparse points.
#[cfg(not(windows))]
fn metadata_is_reparse_point(metadata: &fs::Metadata) -> bool {
    let _ = metadata;
    false
}

/// Return whether metadata describes a symbolic link or a Windows reparse
/// point such as an NTFS junction.
fn metadata_is_symlink_or_reparse(metadata: &fs::Metadata) -> bool {
    metadata.file_type().is_symlink() || metadata_is_reparse_point(metadata)
}

/// Read a regular file without following symlinks or Windows reparse points
/// and with a hard byte bound.
pub fn read_bounded(path: &Path, max: u64) -> Result<Vec<u8>> {
    ensure_no_symlink_components(path)?;
    let metadata = fs::symlink_metadata(path)?;
    if metadata_is_symlink_or_reparse(&metadata) {
        return Err(VerificationError::Value(format!(
            "symbolic link refused: {}",
            path.display()
        )));
    }
    if !metadata.is_file() {
        return Err(VerificationError::Value(format!(
            "expected a regular file: {}",
            path.display()
        )));
    }
    if metadata.len() > max {
        return Err(VerificationError::Value(format!(
            "file exceeds {max} bytes: {}",
            path.display()
        )));
    }
    let file = open_read(path)?;
    ensure_no_symlink_components(path)?;
    let opened = file.metadata()?;
    if metadata_is_symlink_or_reparse(&opened) {
        return Err(VerificationError::Value(format!(
            "symbolic link refused: {}",
            path.display()
        )));
    }
    if !opened.is_file() {
        return Err(VerificationError::Value(format!(
            "expected a regular file: {}",
            path.display()
        )));
    }
    #[cfg(any(unix, windows))]
    {
        if !same_file_identity(&metadata, &opened) {
            return Err(VerificationError::Value(format!(
                "file identity changed: {}",
                path.display()
            )));
        }
    }
    if opened.len() > max {
        return Err(VerificationError::Value(format!(
            "file exceeds {max} bytes: {}",
            path.display()
        )));
    }
    let limit = max
        .checked_add(1)
        .ok_or_else(|| VerificationError::Value("file size limit overflow".to_owned()))?;
    let mut bytes = Vec::new();
    let mut reader = file.take(limit);
    reader.read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).map_or(true, |length| length > max) {
        return Err(VerificationError::Value(format!(
            "file exceeds {max} bytes: {}",
            path.display()
        )));
    }
    Ok(bytes)
}

/// Open a regular file without following symbolic links or blocking on a FIFO.
fn open_read(path: &Path) -> Result<File> {
    Ok(hermes_evolve_core::fs::open_regular_readonly_no_follow(
        path,
    )?)
}

/// Return whether two metadata records describe the same Unix file.
#[cfg(unix)]
fn same_file_identity(left: &fs::Metadata, right: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    left.dev() == right.dev() && left.ino() == right.ino()
}

/// Return whether two metadata records describe the same Windows file.
///
/// Stable stdlib Windows metadata exposes no file or handle index matching
/// the Unix device and inode pair; reading one would require unsafe FFI,
/// which this workspace forbids. The comparison instead binds the opened
/// handle to the pre-open metadata through the attribute set, the creation
/// and last-write timestamps, and the file size, and refuses a reparse
/// point on either side. Combined with [`open_read`], which never
/// traverses a reparse point, this stops symlink and junction traversal
/// and the naive swap of the file between the stat and the open. Because
/// it compares size and timestamps, it applies only across that
/// stat-to-open window, where no write intervenes.
#[cfg(windows)]
fn same_file_identity(left: &fs::Metadata, right: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt as _;
    !windows_reparse_bits(left.file_attributes())
        && !windows_reparse_bits(right.file_attributes())
        && left.file_attributes() == right.file_attributes()
        && left.creation_time() == right.creation_time()
        && left.last_write_time() == right.last_write_time()
        && left.file_size() == right.file_size()
}

/// On remaining platforms identity checks fall back to the surrounding type
/// checks because no device or inode numbers are available.
#[cfg(not(any(unix, windows)))]
fn same_file_identity(left: &fs::Metadata, right: &fs::Metadata) -> bool {
    let _ = (left, right);
    true
}

/// Read a bounded UTF-8 text file without following symlinks.
pub fn read_text(path: &Path, max: u64) -> Result<String> {
    let bytes = read_bounded(path, max)?;
    String::from_utf8(bytes).map_err(|error| {
        VerificationError::Value(format!("{}: invalid utf-8: {error}", path.display()))
    })
}

/// Write bytes to a path atomically, optionally refusing to overwrite.
///
/// Parent directories are created without following symbolic links, and every
/// existing ancestor is rejected when it is a symbolic link. The target must
/// be absent or a regular non-symlink file. Bytes are written to a sibling
/// temporary file created exclusively with mode `0o600` on Unix, flushed and
/// synced with [`File::sync_all`], then published atomically. A
/// non-exclusive write renames the temporary file over the target. An
/// exclusive write links it into place, so a target another process created
/// after the pre-checks fails with `AlreadyExists` instead of being
/// overwritten, and the temporary file is removed whether the link
/// succeeded or failed. On Unix the parent directory's device and inode are
/// verified before and after temporary file creation and again immediately
/// before publication; the target and temporary file are re-verified
/// before it.
pub fn write_bytes(path: &Path, bytes: &[u8], exclusive: bool) -> Result<()> {
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    ensure_no_symlink_components(path)?;
    create_dir_all_checked(parent)?;
    ensure_no_symlink_components(parent)?;
    let parent_metadata = fs::symlink_metadata(parent)?;
    verify_directory(parent, &parent_metadata, false)?;
    validate_target_path(path, exclusive)?;
    let base_name = path.file_name().map_or_else(
        || "output".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    );
    let mut last_error: Option<std::io::Error> = None;
    for _ in 0..100 {
        let nonce = hermes_evolve_core::fs::random_hex(16)?;
        let temporary = parent.join(format!(".{base_name}.{nonce}.tmp"));
        ensure_no_symlink_components(&temporary)?;
        verify_parent(parent, &parent_metadata)?;
        match temporary_open_options()?.open(&temporary) {
            Ok(file) => {
                let outcome = finish_atomic_write(
                    file,
                    &temporary,
                    path,
                    parent,
                    &parent_metadata,
                    bytes,
                    exclusive,
                );
                if let Err(error) = outcome {
                    let _ = fs::remove_file(&temporary);
                    return Err(error);
                }
                return Ok(());
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                last_error = Some(error);
            }
            Err(error) => return Err(VerificationError::Io(error)),
        }
    }
    let error = last_error.unwrap_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "temporary file collision",
        )
    });
    Err(VerificationError::Io(error))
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

/// Apply the platform no-follow flag to an open, failing closed when unknown.
///
/// Windows has no failing branch because the reparse-point flag is always
/// available, so the return type keeps one signature across every target.
#[cfg_attr(windows, allow(clippy::unnecessary_wraps))]
pub(crate) fn apply_no_follow(options: &mut OpenOptions) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        let flag = O_NOFOLLOW.ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "O_NOFOLLOW is unsupported on this Unix target",
            )
        })?;
        options.custom_flags(flag);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    #[cfg(any(unix, windows))]
    {
        Ok(())
    }
    #[cfg(all(not(unix), not(windows)))]
    {
        let _ = options;
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "no-follow opens are unsupported on this target",
        ))
    }
}

/// Open options that create an exclusive owner-only no-follow temporary file.
fn temporary_open_options() -> std::io::Result<OpenOptions> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    apply_no_follow(&mut options)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    Ok(options)
}

/// Write, flush, sync, re-verify, and publish a temporary file.
///
/// A non-exclusive write renames the temporary file over the target. An
/// exclusive write links it into place, which is atomic and strictly
/// exclusive, so a target another process created between the checks above
/// and the publication fails with `AlreadyExists` instead of being
/// overwritten; the temporary file is removed on every path, success or
/// failure.
fn finish_atomic_write(
    mut file: File,
    temporary: &Path,
    target: &Path,
    parent: &Path,
    parent_metadata: &fs::Metadata,
    bytes: &[u8],
    exclusive: bool,
) -> Result<()> {
    verify_parent(parent, parent_metadata)?;
    let opened = file.metadata()?;
    if !opened.is_file() {
        return Err(expected_regular_file(temporary));
    }
    verify_temporary(temporary, &opened)?;
    file.write_all(bytes)?;
    file.flush()?;
    file.sync_all()?;
    drop(file);
    verify_parent(parent, parent_metadata)?;
    ensure_no_symlink_components(target)?;
    validate_target_path(target, exclusive)?;
    verify_temporary(temporary, &opened)?;
    if exclusive {
        let linked = fs::hard_link(temporary, target);
        let _ = fs::remove_file(temporary);
        linked.map_err(VerificationError::Io)?;
    } else {
        fs::rename(temporary, target).map_err(VerificationError::Io)?;
    }
    if let Ok(directory) = File::open(parent) {
        let _ = directory.sync_all();
    }
    Ok(())
}

/// Report whether `path` is a symbolic link or, on Windows, a reparse point
/// such as an NTFS junction, including dangling links.
fn is_symlink(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|metadata| metadata_is_symlink_or_reparse(&metadata))
}

/// Report whether `path` is a symbolic link or Windows reparse point that is
/// not a trusted macOS operating-system ancestor.
fn is_untrusted_symlink(path: &Path, is_leaf: bool) -> bool {
    is_symlink(path) && !hermes_evolve_core::fs::is_trusted_os_symlink(path, is_leaf)
}

/// Refuse a path when any existing component is a symbolic link or, on
/// Windows, a reparse point such as an NTFS junction.
///
/// Relative paths are anchored against the process working directory, and
/// components are walked one at a time over clean lexical prefixes, so `.` and
/// a trailing separator never reach the filesystem. A `..` component pops the
/// walked prefix and re-probes the physical prefix it resolves through, and a
/// trailing `..` re-checks the popped prefix as the effective leaf, so
/// `/var/`, `/var/.`, and `/var/folders/..` refuse the root-owned link as a
/// leaf. The root-owned macOS operating-system links `/var`, `/tmp`, and
/// `/etc` are accepted as strict ancestors of a longer path; the leaf target
/// and every other link are refused, matching the shared trust contract in
/// [`hermes_evolve_core::fs::is_trusted_os_symlink`].
pub fn ensure_no_symlink_components(path: &Path) -> Result<()> {
    let anchored = if path.is_absolute() {
        path.to_path_buf()
    } else {
        let Ok(current) = std::env::current_dir() else {
            return Err(refuse_symlink(path));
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
                    return Err(refuse_symlink(&current));
                }
                if !current.pop() && !current.has_root() {
                    return Err(refuse_symlink(path));
                }
                if is_untrusted_symlink(&current, false) {
                    return Err(refuse_symlink(&current));
                }
            }
            Component::CurDir => {}
            component => current.push(component.as_os_str()),
        }
        if is_untrusted_symlink(&current, is_leaf) {
            return Err(refuse_symlink(&current));
        }
    }
    Ok(())
}

/// Create `path` and its parents, refusing symlinks at every component.
///
/// Components are walked exactly like [`ensure_no_symlink_components`]: `.`
/// and a trailing separator never reach the filesystem, a `..` component pops
/// the walked prefix and re-probes the physical prefix it resolves through,
/// and a trailing `..` re-checks the popped prefix as the effective leaf.
/// Existing components must be real directories - the root-owned macOS
/// operating-system links are accepted as strict ancestors - so a path like
/// `/var/folders/..` or `symlink/child/..` can never accept a symbolic link
/// as its effective leaf or create a directory through one.
fn create_dir_all_checked(path: &Path) -> Result<()> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    ensure_no_symlink_components(path)?;
    let anchored = if path.is_absolute() {
        path.to_path_buf()
    } else {
        let current = std::env::current_dir()?;
        current.join(path)
    };
    let mut current = PathBuf::new();
    let mut components = anchored.components().peekable();
    while let Some(component) = components.next() {
        let is_leaf = components.peek().is_none();
        match component {
            Component::ParentDir => {
                if is_untrusted_symlink(&current, false) {
                    return Err(refuse_symlink(&current));
                }
                if !current.pop() && !current.has_root() {
                    return Err(refuse_symlink(path));
                }
                if is_untrusted_symlink(&current, false) {
                    return Err(refuse_symlink(&current));
                }
            }
            Component::CurDir => {}
            component => current.push(component.as_os_str()),
        }
        if matches!(component, Component::Prefix(_) | Component::RootDir) {
            continue;
        }
        ensure_directory_component(&current, is_leaf)?;
    }
    ensure_no_symlink_components(path)?;
    Ok(())
}

/// Verify one directory component, creating it privately when absent.
fn ensure_directory_component(path: &Path, is_leaf: bool) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => verify_directory(path, &metadata, is_leaf),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            ensure_no_symlink_components(path)?;
            match private_dir_builder().create(path) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(VerificationError::Io(error)),
            }
            let metadata = fs::symlink_metadata(path)?;
            verify_directory(path, &metadata, is_leaf)
        }
        Err(error) => Err(VerificationError::Io(error)),
    }
}

/// Create a private directory builder using `0o700` on Unix.
fn private_dir_builder() -> fs::DirBuilder {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        let mut builder = fs::DirBuilder::new();
        builder.mode(0o700);
        builder
    }
    #[cfg(not(unix))]
    {
        fs::DirBuilder::new()
    }
}

/// Reject symbolic links and non-directories for an existing component.
///
/// A trusted macOS operating-system link is accepted as a non-leaf component
/// because it resolves to a real directory; every other link is refused.
fn verify_directory(path: &Path, metadata: &fs::Metadata, is_leaf: bool) -> Result<()> {
    let file_type = metadata.file_type();
    if file_type.is_symlink() {
        if !hermes_evolve_core::fs::is_trusted_os_symlink(path, is_leaf) {
            return Err(refuse_symlink(path));
        }
        return Ok(());
    }
    if !file_type.is_dir() {
        return Err(VerificationError::Value(format!(
            "{}: not a directory",
            path.display()
        )));
    }
    Ok(())
}

/// Verify the parent directory still resolves to the same real directory.
///
/// The parent is a strict ancestor of the target, so the trusted macOS
/// operating-system links are accepted here. The identity comparison runs
/// only where a stable index exists: the Windows binding in
/// [`same_file_identity`] also compares the size and timestamps that the
/// atomic write itself changes between captures, so it is reserved for the
/// stat-to-open window in [`read_bounded`].
fn verify_parent(path: &Path, expected: &fs::Metadata) -> Result<()> {
    #[cfg(windows)]
    let _ = expected;
    ensure_no_symlink_components(path)?;
    let current = fs::symlink_metadata(path)?;
    verify_directory(path, &current, false)?;
    #[cfg(not(windows))]
    {
        if !same_file_identity(expected, &current) {
            return Err(VerificationError::Value(format!(
                "{}: directory changed during atomic write",
                path.display()
            )));
        }
    }
    Ok(())
}

/// Reject a target that is a symlink or non-regular file.
///
/// With `exclusive` set, an existing target fails with `AlreadyExists`.
fn validate_target_path(path: &Path, exclusive: bool) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() {
                return Err(refuse_symlink(path));
            }
            if !metadata.file_type().is_file() {
                return Err(expected_regular_file(path));
            }
            if exclusive {
                return Err(VerificationError::Io(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!("{} already exists", path.display()),
                )));
            }
            Ok(())
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(VerificationError::Io(error)),
    }
}

/// Verify the temporary path is still the regular file we opened.
///
/// Like [`verify_parent`], the identity comparison runs only where a stable
/// index exists, because the Windows binding also compares the size and
/// timestamps that writing the temporary file itself changes.
fn verify_temporary(path: &Path, expected: &fs::Metadata) -> Result<()> {
    #[cfg(windows)]
    let _ = expected;
    let metadata = fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() {
        return Err(refuse_symlink(path));
    }
    if !metadata.file_type().is_file() {
        return Err(expected_regular_file(path));
    }
    #[cfg(not(windows))]
    {
        if !same_file_identity(expected, &metadata) {
            return Err(VerificationError::Value(format!(
                "{}: temporary file changed during atomic write",
                path.display()
            )));
        }
    }
    Ok(())
}

/// Build the error reported when a path is not a regular file.
fn expected_regular_file(path: &Path) -> VerificationError {
    VerificationError::Value(format!("expected a regular file: {}", path.display()))
}

/// Build the error reported when a path or ancestor is a symbolic link.
fn refuse_symlink(path: &Path) -> VerificationError {
    VerificationError::Value(format!("symbolic link refused: {}", path.display()))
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
pub fn resolve_path(path: &Path) -> Result<PathBuf> {
    resolve_path_with(path, |path| fs::symlink_metadata(path))
}

/// Resolve `path`, using `probe_metadata` for each normal component.
fn resolve_path_with<F>(path: &Path, mut probe_metadata: F) -> Result<PathBuf>
where
    F: FnMut(&Path) -> std::io::Result<fs::Metadata>,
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
            return Err(VerificationError::Value(format!(
                "too many symlink hops resolving {} at {}",
                path.display(),
                resolved.display()
            )));
        }
        let target = fs::read_link(&resolved)?;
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

/// Return an absolute path without resolving symlinks.
pub fn absolute_lexical(path: &Path) -> Result<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    Ok(normalize_lexical(&absolute))
}

/// Normalize `.` and `..` components without touching the filesystem.
pub fn normalize_lexical(path: &Path) -> PathBuf {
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

/// Return whether `path` is equal to or inside `root`.
pub fn is_within(path: &Path, root: &Path) -> bool {
    path == root || path.strip_prefix(root).is_ok()
}

/// Round like Python's `round(value)` for finite values.
#[allow(clippy::cast_possible_truncation)]
pub fn python_round_int(value: f64) -> Option<i64> {
    if !value.is_finite() {
        return None;
    }
    let rounded = value.round_ties_even();
    if rounded < -9_223_372_036_854_775_808.0 || rounded >= 9_223_372_036_854_775_808.0 {
        return None;
    }
    Some(rounded as i64)
}

/// Round a finite float to six decimal places like Python's `round(value, 6)`.
pub fn round_six(value: f64) -> f64 {
    if !value.is_finite() || value == 0.0 {
        return value;
    }
    let Some(scaled) = BigRational::from_float(value)
        .map(|rational| rational * BigRational::from_integer(BigInt::from(1_000_000)))
    else {
        return value;
    };
    let numerator = scaled.numer().clone();
    let denominator = scaled.denom().clone();
    let negative = numerator.is_negative();
    let magnitude = numerator.abs();
    let mut rounded = &magnitude / &denominator;
    let remainder = &magnitude % &denominator;
    let doubled = &remainder * BigInt::from(2);
    match doubled.cmp(&denominator) {
        Ordering::Greater => rounded += BigInt::from(1),
        Ordering::Equal => {
            if (&rounded % BigInt::from(2)) != BigInt::from(0) {
                rounded += BigInt::from(1);
            }
        }
        Ordering::Less => {}
    }
    if negative {
        rounded = -rounded;
    }
    if rounded == BigInt::from(0) && value < 0.0 {
        return -0.0;
    }
    BigRational::new(rounded, BigInt::from(1_000_000))
        .to_f64()
        .unwrap_or(value)
}

/// Sum finite floats as an exact rational and round once.
pub fn exact_sum(values: &[f64]) -> Result<f64> {
    let mut total = BigRational::from_integer(BigInt::from(0));
    for value in values {
        let Some(rational) = BigRational::from_float(*value) else {
            return Err(VerificationError::Value(
                "non-finite cost in total".to_owned(),
            ));
        };
        total += rational;
    }
    rational_to_f64(&total)
}

/// Convert an exact rational to a finite JSON float.
pub fn rational_to_f64(value: &BigRational) -> Result<f64> {
    let Some(float) = value.to_f64() else {
        return Err(VerificationError::Value(
            "result overflows float".to_owned(),
        ));
    };
    if !float.is_finite() {
        return Err(VerificationError::Value(
            "result overflows float".to_owned(),
        ));
    }
    Ok(float)
}

/// Convert a finite float into a JSON value.
pub fn finite_f64_value(value: f64) -> Result<Value> {
    serde_json::Number::from_f64(value)
        .map(Value::Number)
        .ok_or_else(|| VerificationError::Value("expected a finite result".to_owned()))
}

/// Convert an unsigned integer into a JSON number.
pub fn u64_value(value: u64) -> Value {
    Value::Number(serde_json::Number::from(value))
}

/// Convert a signed integer into a JSON number.
pub fn i64_value(value: i64) -> Value {
    Value::Number(serde_json::Number::from(value))
}

/// Convert a big integer into a JSON number when it fits an unsigned 64-bit value.
pub fn bigint_value(value: &BigInt) -> Result<Value> {
    let unsigned = value
        .to_u64()
        .ok_or_else(|| VerificationError::Value("integer exceeds supported range".to_owned()))?;
    Ok(u64_value(unsigned))
}

/// Return the Unix permission bits of metadata, or a conservative default.
pub fn permission_bits(metadata: &fs::Metadata) -> u32 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        metadata.permissions().mode()
    }
    #[cfg(not(unix))]
    {
        let _ = metadata;
        0o644
    }
}

/// List of strings accepted by document-shaped verification functions.
pub trait StringList {
    /// Extract the strings in order.
    fn strings(&self) -> Result<Vec<String>>;
}

impl StringList for Value {
    fn strings(&self) -> Result<Vec<String>> {
        let items = self
            .as_array()
            .ok_or_else(|| VerificationError::Value("expected a list of strings".to_owned()))?;
        items
            .iter()
            .map(|item| {
                item.as_str().map(str::to_owned).ok_or_else(|| {
                    VerificationError::Value("expected a list of strings".to_owned())
                })
            })
            .collect()
    }
}

impl StringList for [String] {
    fn strings(&self) -> Result<Vec<String>> {
        Ok(self.to_vec())
    }
}

impl StringList for Vec<String> {
    fn strings(&self) -> Result<Vec<String>> {
        Ok(self.clone())
    }
}

impl StringList for [&str] {
    fn strings(&self) -> Result<Vec<String>> {
        Ok(self.iter().map(|item| (*item).to_owned()).collect())
    }
}

impl<const N: usize> StringList for [String; N] {
    fn strings(&self) -> Result<Vec<String>> {
        Ok(self.to_vec())
    }
}

impl<const N: usize> StringList for [&str; N] {
    fn strings(&self) -> Result<Vec<String>> {
        Ok(self.iter().map(|item| (*item).to_owned()).collect())
    }
}

#[cfg(all(test, unix))]
mod tests {
    use std::fs::{self, OpenOptions};
    use std::path::Path;

    use crate::error::{Result, VerificationError};

    use super::{
        FileLock, create_dir_all_checked, ensure_no_symlink_components, same_file_identity,
        write_bytes,
    };

    #[test]
    fn dropping_file_lock_unlocks_a_cloned_open_file_description() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("locked");
        fs::write(&path, b"")?;
        let file = OpenOptions::new().read(true).write(true).open(&path)?;
        let lock = FileLock::new(file);
        lock.file().lock()?;
        let clone = lock.file().try_clone()?;

        drop(lock);

        let fresh = OpenOptions::new().read(true).write(true).open(&path)?;
        fresh.try_lock().map_err(|error| match error {
            std::fs::TryLockError::WouldBlock => {
                VerificationError::Value("cloned handle retained the lock".to_owned())
            }
            std::fs::TryLockError::Error(error) => VerificationError::Io(error),
        })?;
        assert_eq!(clone.metadata()?.len(), 0);
        fresh.unlock()?;
        Ok(())
    }

    #[test]
    fn file_identity_compares_device_and_inode() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let first = temp.path().join("first");
        let second = temp.path().join("second");
        fs::write(&first, b"first")?;
        fs::write(&second, b"second")?;
        let first_meta = fs::metadata(&first)?;
        let same_meta = fs::metadata(&first)?;
        let second_meta = fs::metadata(&second)?;
        assert!(same_file_identity(&first_meta, &same_meta));
        assert!(!same_file_identity(&first_meta, &second_meta));
        Ok(())
    }

    #[test]
    fn symlink_components_refuse_trailing_separator_and_dot_leaves() -> Result<()> {
        let temp = tempfile::tempdir()?;
        fs::create_dir(temp.path().join("actual"))?;
        std::os::unix::fs::symlink("actual", temp.path().join("linked"))?;

        assert!(ensure_no_symlink_components(&temp.path().join("actual").join("file.txt")).is_ok());
        for leaf in ["linked/", "linked/."] {
            let path = temp.path().join(leaf);
            assert!(
                ensure_no_symlink_components(&path).is_err(),
                "trailing {leaf} must refuse the linked leaf"
            );
        }
        Ok(())
    }

    #[test]
    fn symlink_components_refuse_terminal_dotdot_effective_leaf() -> Result<()> {
        let temp = tempfile::tempdir()?;
        fs::create_dir(temp.path().join("actual"))?;
        fs::create_dir(temp.path().join("actual").join("child"))?;
        std::os::unix::fs::symlink("actual", temp.path().join("linked"))?;

        for tail in ["linked/child/..", "linked/missing/.."] {
            let path = temp.path().join(tail);
            assert!(
                ensure_no_symlink_components(&path).is_err(),
                "{tail} must refuse the linked effective leaf"
            );
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn symlink_components_refuse_trusted_os_prefixes_as_effective_leaves() {
        for leaf in [
            "/var/",
            "/var/.",
            "/var/folders/..",
            "/tmp/foo/..",
            "/etc/foo/..",
        ] {
            assert!(
                ensure_no_symlink_components(std::path::Path::new(leaf)).is_err(),
                "{leaf} must refuse the root-owned link as its effective leaf"
            );
        }
    }

    #[test]
    fn create_dir_all_checked_creates_clean_directories() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let target = temp.path().join("nested").join("deeper");
        create_dir_all_checked(&target)?;
        assert!(fs::symlink_metadata(&target)?.file_type().is_dir());
        Ok(())
    }

    #[test]
    fn create_dir_all_checked_refuses_linked_leaves_and_terminal_dotdot() -> Result<()> {
        let temp = tempfile::tempdir()?;
        fs::create_dir(temp.path().join("actual"))?;
        fs::create_dir(temp.path().join("actual").join("child"))?;
        std::os::unix::fs::symlink("actual", temp.path().join("linked"))?;

        for tail in [
            "linked/",
            "linked/.",
            "linked/child/..",
            "linked/missing/..",
        ] {
            let path = temp.path().join(tail);
            assert!(
                create_dir_all_checked(&path).is_err(),
                "{tail} must refuse the linked effective leaf"
            );
        }
        assert!(!temp.path().join("actual").join("missing").exists());
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn create_dir_all_checked_refuses_trusted_os_prefixes_as_effective_leaves() {
        for leaf in ["/var/", "/var/.", "/var/folders/.."] {
            assert!(
                create_dir_all_checked(std::path::Path::new(leaf)).is_err(),
                "{leaf} must refuse the root-owned link as its effective leaf"
            );
        }
    }

    /// Assert no sibling temporary files remain next to `name`.
    fn assert_no_temp_files(parent: &Path, name: &str) -> Result<()> {
        let prefix = format!(".{name}.");
        for entry in fs::read_dir(parent)? {
            let entry = entry?;
            let raw_name = entry.file_name();
            let file_name = raw_name.to_string_lossy();
            assert!(
                !file_name.starts_with(prefix.as_str()),
                "temporary file left behind: {file_name}"
            );
        }
        Ok(())
    }

    #[test]
    fn exclusive_write_publishes_one_new_file_and_removes_its_temporary() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let target = temp.path().join("selection.json");
        write_bytes(&target, b"first", true)?;
        assert_eq!(fs::read(&target)?, b"first");
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = fs::metadata(&target)?.permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        assert_no_temp_files(temp.path(), "selection.json")?;
        Ok(())
    }

    #[test]
    fn exclusive_write_refuses_an_existing_target_without_touching_it() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let target = temp.path().join("selection.json");
        fs::write(&target, b"existing")?;
        let error = match write_bytes(&target, b"replacement", true) {
            Ok(()) => {
                return Err(VerificationError::Value(
                    "an exclusive write must refuse an existing target".to_owned(),
                ));
            }
            Err(error) => error,
        };
        let already_exists = match &error {
            VerificationError::Io(error) => error.kind() == std::io::ErrorKind::AlreadyExists,
            _ => false,
        };
        assert!(
            already_exists,
            "exclusive writes must fail with AlreadyExists: {error}"
        );
        assert_eq!(fs::read(&target)?, b"existing");
        assert_no_temp_files(temp.path(), "selection.json")?;
        Ok(())
    }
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

#[cfg(test)]
mod windows_attribute_tests {
    use super::{WINDOWS_FILE_ATTRIBUTE_REPARSE_POINT, windows_reparse_bits};

    #[test]
    fn reparse_point_attribute_bits_are_detected() {
        const FILE_ATTRIBUTE_READONLY: u32 = 0x0001;
        const FILE_ATTRIBUTE_HIDDEN: u32 = 0x0002;
        const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0010;
        const FILE_ATTRIBUTE_ARCHIVE: u32 = 0x0020;
        const FILE_ATTRIBUTE_NORMAL: u32 = 0x0080;
        assert!(windows_reparse_bits(WINDOWS_FILE_ATTRIBUTE_REPARSE_POINT));
        assert!(windows_reparse_bits(
            WINDOWS_FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY
        ));
        assert!(!windows_reparse_bits(FILE_ATTRIBUTE_NORMAL));
        assert!(!windows_reparse_bits(
            FILE_ATTRIBUTE_READONLY | FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_ARCHIVE
        ));
        assert!(!windows_reparse_bits(0));
    }
}
