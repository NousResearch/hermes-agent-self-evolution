//! Bounded, symlink-refusing file access and scratch capability helpers.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(unix)]
use std::os::unix::fs::MetadataExt;

use crate::error::{InstrumentsError, Result};

/// Maximum source file size accepted by definition loaders.
pub(crate) const MAX_FILE_BYTES: usize = 16 * 1024 * 1024;

/// Read a regular file without following symlinks and with a hard byte limit.
///
/// The on-disk length is checked before reading, and the reader is capped at
/// `limit + 1` bytes so growing files cannot exceed the limit.
pub(crate) fn read_bounded_bytes(path: &Path, limit: usize) -> Result<Vec<u8>> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() {
        return Err(InstrumentsError::Symlink(path.display().to_string()));
    }
    if !metadata.is_file() {
        return Err(InstrumentsError::Value(
            "refusing non-regular file".to_owned(),
        ));
    }
    let file = File::open(path)?;
    let file_metadata = file.metadata()?;
    if !file_metadata.is_file() {
        return Err(InstrumentsError::Value(
            "refusing non-regular file".to_owned(),
        ));
    }
    #[cfg(unix)]
    {
        if metadata.dev() != file_metadata.dev() || metadata.ino() != file_metadata.ino() {
            return Err(InstrumentsError::Value(
                "file changed while opening".to_owned(),
            ));
        }
    }
    let limit_u64 = u64::try_from(limit).unwrap_or(u64::MAX);
    if file_metadata.len() > limit_u64 {
        return Err(InstrumentsError::Value(format!(
            "file exceeds maximum size of {limit} bytes"
        )));
    }
    let mut limited = file.take(limit_u64.saturating_add(1));
    let mut bytes = Vec::new();
    limited.read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(InstrumentsError::Value(format!(
            "file exceeds maximum size of {limit} bytes"
        )));
    }
    Ok(bytes)
}

/// Read a bounded UTF-8 text file without following symlinks.
pub(crate) fn read_bounded_text(path: &Path, limit: usize) -> Result<String> {
    let bytes = read_bounded_bytes(path, limit)?;
    String::from_utf8(bytes)
        .map_err(|error| InstrumentsError::Value(format!("invalid UTF-8: {error}")))
}

/// Return lowercase hexadecimal random bytes suitable for probe identifiers.
pub(crate) fn random_hex(count: usize) -> Result<String> {
    if count == 0 || count > 64 {
        return Err(InstrumentsError::Value(
            "random byte count outside supported range".to_owned(),
        ));
    }
    if let Ok(file) = File::open("/dev/urandom") {
        let mut limited = file.take(u64::try_from(count).unwrap_or(u64::MAX));
        let mut bytes = vec![0_u8; count];
        if limited.read_exact(&mut bytes).is_ok() {
            return Ok(hex::encode(bytes));
        }
    }
    Ok(hex::encode(fallback_random_bytes(count)))
}

/// Time and counter based fallback used only when the random device fails.
fn fallback_random_bytes(count: usize) -> Vec<u8> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let counter = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let mut material = format!("{nanos}:{}:{counter}", std::process::id()).into_bytes();
    let mut output = Vec::with_capacity(count.saturating_add(32));
    while output.len() < count {
        let digest = hermes_evolve_core::digest::sha256_hex(&material);
        let bytes = hex::decode(digest).unwrap_or_default();
        if bytes.is_empty() {
            break;
        }
        output.extend_from_slice(&bytes);
        material.extend_from_slice(&bytes);
    }
    output.truncate(count);
    output
}

/// Removes a scratch file when dropped.
pub(crate) struct TempGuard {
    /// Path of the created scratch file.
    path: PathBuf,
}

impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Create a uniquely named scratch file in `directory` containing one byte.
pub(crate) fn create_probe_file(directory: &Path) -> Option<TempGuard> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    if !directory.is_dir() {
        return None;
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    for _ in 0..16 {
        let sequence = COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!(".probe-{}-{nanos}-{sequence}", std::process::id());
        let path = directory.join(name);
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut file) => {
                if file.write_all(b"x").is_ok() {
                    return Some(TempGuard { path });
                }
                let _ = fs::remove_file(&path);
                return None;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(_) => return None,
        }
    }
    None
}

/// Probe Python's temporary-file fallback directory order for writability.
pub(crate) fn python_temp_available() -> bool {
    let mut candidates: Vec<PathBuf> = Vec::new();
    for key in ["TMPDIR", "TEMP", "TMP"] {
        if let Some(value) = std::env::var_os(key)
            && !value.is_empty()
        {
            candidates.push(PathBuf::from(value));
        }
    }
    for candidate in ["/tmp", "/var/tmp", "/usr/tmp"] {
        candidates.push(PathBuf::from(candidate));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    candidates
        .into_iter()
        .any(|directory| create_probe_file(&directory).is_some())
}

/// Directory a portable shell utility would use for `mktemp`.
pub(crate) fn shell_temp_dir() -> PathBuf {
    if let Some(value) = std::env::var_os("TMPDIR")
        && !value.is_empty()
    {
        return PathBuf::from(value);
    }
    PathBuf::from("/tmp")
}
