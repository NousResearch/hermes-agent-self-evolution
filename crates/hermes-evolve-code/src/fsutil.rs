//! Bounded, symlink-refusing file reads and temporary directory management.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::{CodeError, Result};

/// Maximum number of bytes accepted when loading a source file.
pub(crate) const MAX_SOURCE_BYTES: u64 = 16 * 1024 * 1024;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Read a regular file without following symlinks and with a byte limit.
pub(crate) fn read_regular_file(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() {
        return Err(CodeError::Symlink(path.display().to_string()));
    }
    if !metadata.is_file() {
        return Err(CodeError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("not a regular file: {}", path.display()),
        )));
    }
    if metadata.len() > limit {
        return Err(CodeError::Limit(format!(
            "file exceeds {limit} bytes: {}",
            path.display()
        )));
    }
    let file = fs::File::open(path)?;
    let mut limited = file.take(limit.saturating_add(1));
    let mut bytes = Vec::new();
    limited.read_to_end(&mut bytes)?;
    match u64::try_from(bytes.len()) {
        Ok(length) if length <= limit => Ok(bytes),
        Ok(_) | Err(_) => Err(CodeError::Limit(format!(
            "file exceeds {limit} bytes: {}",
            path.display()
        ))),
    }
}

/// Read a regular UTF-8 text file without following symlinks.
pub(crate) fn read_text(path: &Path, limit: u64) -> Result<String> {
    let bytes = read_regular_file(path, limit)?;
    String::from_utf8(bytes).map_err(|error| {
        CodeError::InvalidUtf8(format!("{}: {}", path.display(), error.utf8_error()))
    })
}

/// Return an absolute path without failing on missing components.
pub(crate) fn absolute_path(path: &Path) -> PathBuf {
    match std::path::absolute(path) {
        Ok(absolute) => absolute,
        Err(_) => path.to_path_buf(),
    }
}

/// Resolve symlinks when possible, falling back to an absolute path.
pub(crate) fn resolve_or_absolute(path: &Path) -> PathBuf {
    match fs::canonicalize(path) {
        Ok(resolved) => resolved,
        Err(_) => absolute_path(path),
    }
}

/// Report whether a path names an executable regular file.
fn is_executable_file(path: &Path) -> bool {
    let Ok(metadata) = fs::metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Locate an executable by name using the current search path.
pub(crate) fn resolve_executable(name: &str) -> Option<PathBuf> {
    if name.is_empty() {
        return None;
    }
    let path = Path::new(name);
    if name.contains('/') {
        return is_executable_file(path).then(|| path.to_path_buf());
    }
    let search_path = std::env::var_os("PATH")?;
    for directory in std::env::split_paths(&search_path) {
        let candidate = directory.join(name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

/// A uniquely named temporary directory removed when dropped.
pub(crate) struct TempDir {
    path: PathBuf,
}

impl TempDir {
    /// Create a temporary directory with the given name prefix.
    pub(crate) fn create(prefix: &str) -> Result<Self> {
        let base = std::env::temp_dir();
        let pid = std::process::id();
        for _ in 0..1000_u32 {
            let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let candidate = base.join(format!("{prefix}{pid}-{counter}"));
            match fs::create_dir(&candidate) {
                Ok(()) => return Ok(Self { path: candidate }),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(CodeError::Io(error)),
            }
        }
        Err(CodeError::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "could not create temporary directory",
        )))
    }

    /// Return the directory path.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}
