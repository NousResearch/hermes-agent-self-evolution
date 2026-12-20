//! Bounded reads, symbolic-link refusal, atomic writes, and timestamp helpers.

use std::ffi::OsStr;
use std::fs::{DirBuilder, File, Metadata, OpenOptions};
use std::io::{Read as _, Write as _};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::{PipelineError, Result};

/// Counter used to build unique sibling temporary names for atomic writes.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Device and inode identity of a file.
///
/// Values are populated on Unix. Other platforms use zeros so identity
/// comparisons remain total while symbolic-link and regular-file checks still
/// apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FileIdentity {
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
    pub(crate) fn same_as(self, other: Self) -> bool {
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

/// Report whether `path` is a symbolic link, including dangling links.
fn is_symlink(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_symlink())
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
/// caller fails closed instead of walking an unanchored path.
pub fn has_symlink_component(path: &Path) -> bool {
    let anchored = if path.is_absolute() {
        path.to_path_buf()
    } else {
        let Ok(current) = std::env::current_dir() else {
            return true;
        };
        current.join(path)
    };
    let mut current = PathBuf::new();
    for component in anchored.components() {
        match component {
            Component::ParentDir => {
                if is_symlink(&current) {
                    return true;
                }
                if !current.pop() && !current.has_root() {
                    return true;
                }
                if is_symlink(&current) {
                    return true;
                }
            }
            Component::CurDir => {}
            component => current.push(component.as_os_str()),
        }
        if is_symlink(&current) {
            return true;
        }
    }
    false
}

/// Build the error reported when a path or ancestor is a symbolic link.
fn refuse_symlink(path: &Path) -> PipelineError {
    PipelineError::Value(format!("refusing symlink: {}", path.display()))
}

/// Refuse `path` when any existing component is a symbolic link.
pub(crate) fn ensure_no_symlink_components(path: &Path) -> Result<()> {
    if has_symlink_component(path) {
        return Err(refuse_symlink(path));
    }
    Ok(())
}

/// Record the device and inode identity of an existing regular file.
///
/// Symbolic links, symlinked ancestors, and non-regular files are refused.
pub(crate) fn file_identity(path: &Path) -> Result<FileIdentity> {
    ensure_no_symlink_components(path)?;
    let metadata = std::fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() {
        return Err(refuse_symlink(path));
    }
    if !metadata.file_type().is_file() {
        return Err(not_regular_file(path));
    }
    Ok(FileIdentity::from_metadata(&metadata))
}

/// Read a regular UTF-8 file with a hard byte cap.
///
/// Symbolic links are refused, the pre-open metadata identity is compared
/// against the opened file handle on Unix after verifying `is_file()`, and the
/// read is limited with `Read::take(max + 1)` so a file that grows during
/// reading still fails once it exceeds `max_bytes`.
pub fn read_bounded_utf8(path: &Path, max_bytes: usize) -> Result<String> {
    read_bounded_utf8_with_identity(path, max_bytes).map(|(text, _)| text)
}

/// Read a bounded UTF-8 file and return its opened-file identity.
pub(crate) fn read_bounded_utf8_with_identity(
    path: &Path,
    max_bytes: usize,
) -> Result<(String, FileIdentity)> {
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
    if !same_file_identity(&metadata, &opened) {
        return Err(PipelineError::Value(format!(
            "{}: file identity changed or symlink followed during open",
            path.display()
        )));
    }
    let identity = FileIdentity::from_metadata(&opened);
    let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    if opened.len() > limit {
        return Err(too_large(path, max_bytes));
    }
    let read_limit = limit.saturating_add(1);
    let mut reader = file.take(read_limit);
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    if bytes.len() > max_bytes {
        return Err(too_large(path, max_bytes));
    }
    let text = String::from_utf8(bytes).map_err(|error| {
        PipelineError::Value(format!("{}: invalid UTF-8: {error}", path.display()))
    })?;
    Ok((text, identity))
}

/// Create a private directory builder using `0o700` on Unix.
fn private_dir_builder() -> DirBuilder {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        let mut builder = DirBuilder::new();
        builder.mode(0o700);
        builder
    }
    #[cfg(not(unix))]
    {
        DirBuilder::new()
    }
}

/// Create one fresh private directory, failing when the path already exists.
pub(crate) fn create_private_dir(path: &Path) -> Result<()> {
    private_dir_builder().create(path)?;
    Ok(())
}

/// Create `path` and its parents, refusing symbolic links at every component.
///
/// Existing components must be real directories. Newly created directories use
/// mode `0o700` on Unix.
pub fn create_dir_all_checked(path: &Path) -> Result<()> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    ensure_no_symlink_components(path)?;
    let mut current = PathBuf::new();
    for component in path.components() {
        current.push(component.as_os_str());
        if matches!(component, Component::Prefix(_) | Component::RootDir) {
            continue;
        }
        ensure_directory_component(&current)?;
    }
    ensure_no_symlink_components(path)?;
    Ok(())
}

/// Verify one directory component, creating it privately when absent.
fn ensure_directory_component(path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) => verify_directory_metadata(path, &metadata),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            ensure_no_symlink_components(path)?;
            match private_dir_builder().create(path) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(PipelineError::Io(error)),
            }
            let metadata = std::fs::symlink_metadata(path)?;
            verify_directory_metadata(path, &metadata)
        }
        Err(error) => Err(PipelineError::Io(error)),
    }
}

/// Reject symbolic links and non-directories for an existing component.
fn verify_directory_metadata(path: &Path, metadata: &Metadata) -> Result<()> {
    if metadata.file_type().is_symlink() {
        return Err(refuse_symlink(path));
    }
    if !metadata.file_type().is_dir() {
        return Err(PipelineError::Value(format!(
            "{}: not a directory",
            path.display()
        )));
    }
    Ok(())
}

/// Write `bytes` atomically by creating a sibling temporary file and renaming.
///
/// Existing symbolic links and non-regular targets are refused. Parent
/// directories are created with checked, owner-only components. On Unix the
/// existing target mode is preserved and new files default to `0o600`; the
/// temporary file is opened exclusively, synced before rename, and the parent
/// directory is synced best-effort after rename. Ancestor symlinks, the parent
/// directory identity, and the temporary file identity are re-verified around
/// temp creation and immediately before rename.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    ensure_no_symlink_components(path)?;
    let existing_mode = existing_target_mode(path)?;
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    create_dir_all_checked(parent)?;
    ensure_no_symlink_components(parent)?;
    let parent_metadata = std::fs::symlink_metadata(parent)?;
    verify_directory_metadata(parent, &parent_metadata)?;
    let Some(file_name) = path.file_name() else {
        return Err(PipelineError::Value(
            "target path has no file name".to_owned(),
        ));
    };
    let base_name = file_name.to_string_lossy().into_owned();
    let process = std::process::id();
    let mut last_error: Option<std::io::Error> = None;
    for _ in 0..100 {
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temporary = parent.join(format!(".{base_name}.{process}.{counter}.tmp"));
        ensure_no_symlink_components(&temporary)?;
        verify_parent(parent, &parent_metadata)?;
        validate_target_path(path)?;
        match temp_open_options().open(&temporary) {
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
            Err(error) => return Err(PipelineError::Io(error)),
        }
    }
    let error = last_error.unwrap_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "temporary file collision",
        )
    });
    Err(PipelineError::Io(error))
}

/// Open options that create an exclusive owner-only temporary file on Unix.
fn temp_open_options() -> OpenOptions {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options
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
                Ok(Some(metadata.permissions().mode() & 0o7777))
            }
            #[cfg(not(unix))]
            {
                let _ = metadata;
                Ok(None)
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(PipelineError::Io(error)),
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
    written.map_err(PipelineError::Io)?;
    verify_parent(parent, parent_metadata)?;
    ensure_no_symlink_components(path)?;
    verify_temporary(temporary, temporary_identity)?;
    validate_target_path(path)?;
    std::fs::rename(temporary, path).map_err(PipelineError::Io)?;
    if let Ok(directory) = File::open(parent) {
        let _ = directory.sync_all();
    }
    Ok(())
}

/// Verify the parent directory still resolves to the same real directory.
fn verify_parent(parent: &Path, expected: &Metadata) -> Result<()> {
    ensure_no_symlink_components(parent)?;
    let current = std::fs::symlink_metadata(parent)?;
    if current.file_type().is_symlink() {
        return Err(refuse_symlink(parent));
    }
    if !current.file_type().is_dir() || !same_file_identity(expected, &current) {
        return Err(PipelineError::Value(format!(
            "{}: directory changed during atomic write",
            parent.display()
        )));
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
        return Err(PipelineError::Value(format!(
            "{}: temporary file changed during atomic write",
            path.display()
        )));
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
        Err(error) => Err(PipelineError::Io(error)),
    }
}

/// Remove a temporary file only while the parent directory is unchanged.
fn remove_temporary(temporary: &Path, parent: &Path, parent_metadata: &Metadata) {
    if verify_parent(parent, parent_metadata).is_ok() {
        let _ = std::fs::remove_file(temporary);
    }
}

/// Expand a leading `~` component using the home directory from the process.
pub fn expand_tilde(path: &Path) -> PathBuf {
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
    let suffix = components.as_path();
    if suffix.as_os_str().is_empty() {
        PathBuf::from(home)
    } else {
        PathBuf::from(home).join(suffix)
    }
}

/// Build a `YYYYMMDD_HHMMSS_ffffff` UTC timestamp from the system clock.
pub fn current_timestamp() -> Result<String> {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|_| PipelineError::Value("system clock is before the Unix epoch".to_owned()))?;
    let seconds = i64::try_from(now.as_secs())
        .map_err(|_| PipelineError::Value("system clock is out of range".to_owned()))?;
    format_timestamp(seconds, now.subsec_micros())
}

/// Reject empty, dot, dot-dot, and separator-bearing path components.
pub(crate) fn validate_component(value: &str, label: &str) -> Result<()> {
    let invalid = value.is_empty()
        || value == "."
        || value == ".."
        || value.contains('/')
        || value.contains('\\')
        || value.contains('\0');
    if invalid {
        return Err(PipelineError::Value(format!("invalid {label}: {value:?}")));
    }
    Ok(())
}

/// Reject timestamps that are not plain filename components.
pub(crate) fn validate_timestamp(timestamp: &str) -> Result<()> {
    validate_component(timestamp, "timestamp")?;
    let valid = timestamp
        .chars()
        .all(|character| character.is_ascii_alphanumeric() || character == '_' || character == '-');
    if valid {
        Ok(())
    } else {
        Err(PipelineError::Value(format!(
            "invalid timestamp: {timestamp:?}"
        )))
    }
}

/// Build the error reported when a path is not a regular file.
fn not_regular_file(path: &Path) -> PipelineError {
    PipelineError::Value(format!("{}: not a regular file", path.display()))
}

/// Build the error reported when a file exceeds its byte cap.
fn too_large(path: &Path, max_bytes: usize) -> PipelineError {
    PipelineError::Value(format!(
        "{} exceeds maximum size of {max_bytes} bytes",
        path.display()
    ))
}

/// Format Unix seconds and microseconds into a UTC timestamp string.
fn format_timestamp(seconds: i64, micros: u32) -> Result<String> {
    let days = seconds.div_euclid(86_400);
    let seconds_of_day = seconds.rem_euclid(86_400);
    let hour = seconds_of_day / 3_600;
    let minute = (seconds_of_day % 3_600) / 60;
    let second = seconds_of_day % 60;
    let (year, month, day) = civil_from_days(days)?;
    if !(0..=9999).contains(&year) {
        return Err(PipelineError::Value(
            "timestamp year is out of range".to_owned(),
        ));
    }
    Ok(format!(
        "{year:04}{month:02}{day:02}_{hour:02}{minute:02}{second:02}_{micros:06}"
    ))
}

/// Convert days since the Unix epoch into a civil calendar date.
fn civil_from_days(days: i64) -> Result<(i64, u32, u32)> {
    let z = days
        .checked_add(719_468)
        .ok_or_else(|| PipelineError::Value("timestamp is out of range".to_owned()))?;
    let era = if z >= 0 {
        z / 146_097
    } else {
        (z - 146_096) / 146_097
    };
    let day_of_era = z - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
    let month = month_prime + if month_prime < 10 { 3 } else { -9 };
    let adjusted_year = year + i64::from(month <= 2);
    let month = u32::try_from(month)
        .map_err(|_| PipelineError::Value("timestamp is out of range".to_owned()))?;
    let day = u32::try_from(day)
        .map_err(|_| PipelineError::Value("timestamp is out of range".to_owned()))?;
    Ok((adjusted_year, month, day))
}

#[cfg(all(test, unix))]
mod tests {
    use std::io;
    use std::path::PathBuf;

    #[test]
    fn relative_parent_walk_refuses_symlink_traversal() -> io::Result<()> {
        let temp = tempfile::tempdir()?;
        std::fs::create_dir(temp.path().join("real"))?;
        std::os::unix::fs::symlink("real", temp.path().join("alias"))?;

        let current = std::env::current_dir()?;
        let mut relative = PathBuf::new();
        for _ in current.ancestors().skip(1) {
            relative.push("..");
        }
        relative.push(
            temp.path()
                .strip_prefix("/")
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?,
        );

        let clean = relative.join("real").join("fresh");
        assert!(!super::has_symlink_component(&clean));

        let escaped = relative.join("alias").join("..").join("escaped");
        assert!(super::has_symlink_component(&escaped));
        Ok(())
    }
}
