//! Bounded filesystem helpers, Python-compatible numeric utilities, and input traits.

use std::cmp::Ordering;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};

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

/// Read a regular file without following symlinks and with a hard byte bound.
pub fn read_bounded(path: &Path, max: u64) -> Result<Vec<u8>> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() {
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
    let file = File::open(path)?;
    let opened = file.metadata()?;
    if !opened.is_file() {
        return Err(VerificationError::Value(format!(
            "expected a regular file: {}",
            path.display()
        )));
    }
    #[cfg(unix)]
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

/// Return whether two metadata records describe the same Unix file.
#[cfg(unix)]
fn same_file_identity(left: &fs::Metadata, right: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    left.dev() == right.dev() && left.ino() == right.ino()
}

/// Read a bounded UTF-8 text file without following symlinks.
pub fn read_text(path: &Path, max: u64) -> Result<String> {
    let bytes = read_bounded(path, max)?;
    String::from_utf8(bytes).map_err(|error| {
        VerificationError::Value(format!("{}: invalid utf-8: {error}", path.display()))
    })
}

/// Write bytes to a path, optionally refusing to overwrite an existing file.
pub fn write_bytes(path: &Path, bytes: &[u8], exclusive: bool) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut options = OpenOptions::new();
    if exclusive {
        options.write(true).create_new(true);
    } else {
        options.write(true).create(true).truncate(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    file.write_all(bytes)?;
    file.flush()?;
    Ok(())
}

/// Resolve a path to an absolute path, following existing symlinks.
pub fn resolve_path(path: &Path) -> Result<PathBuf> {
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
    use std::fs;

    use crate::error::Result;

    use super::same_file_identity;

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
}
