//! Bounded, symlink-refusing file access and scratch capability helpers.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};

use crate::{CodeError, Result};

/// Maximum number of bytes accepted when loading a source file.
pub(crate) const MAX_SOURCE_BYTES: u64 = 16 * 1024 * 1024;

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

/// Read a regular file without following symlinks and with a byte limit.
pub(crate) fn read_regular_file(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() {
        return Err(CodeError::Symlink(path.display().to_string()));
    }
    if !metadata.is_file() {
        return Err(CodeError::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("not a regular file: {}", path.display()),
        )));
    }
    if metadata.len() > limit {
        return Err(CodeError::Limit(format!(
            "file exceeds {limit} bytes: {}",
            path.display()
        )));
    }
    let file = hermes_evolve_core::fs::open_regular_readonly_no_follow(path)?;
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
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.is_file() && metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        metadata.is_file()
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

fn verify_directory(path: &Path) -> Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() {
        if hermes_evolve_core::fs::is_trusted_os_symlink(path, false) {
            return Ok(());
        }
        return Err(CodeError::Symlink(path.display().to_string()));
    }
    if !metadata.is_dir() {
        return Err(CodeError::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("not a directory: {}", path.display()),
        )));
    }
    Ok(())
}

/// Create each missing directory privately, refusing symbolic-link components.
pub(crate) fn ensure_private_directory(path: &Path) -> Result<()> {
    let anchored = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut current = PathBuf::new();
    for component in anchored.components() {
        match component {
            Component::CurDir => continue,
            Component::ParentDir => {
                current.pop();
                continue;
            }
            Component::Prefix(_) | Component::RootDir => {
                current.push(component.as_os_str());
                continue;
            }
            Component::Normal(part) => current.push(part),
        }
        match fs::symlink_metadata(&current) {
            Ok(_) => verify_directory(&current)?,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                let mut builder = fs::DirBuilder::new();
                #[cfg(unix)]
                {
                    use std::os::unix::fs::DirBuilderExt as _;
                    builder.mode(0o700);
                }
                builder.create(&current)?;
                verify_directory(&current)?;
            }
            Err(error) => return Err(CodeError::Io(error)),
        }
    }
    Ok(())
}

/// Open a newly created owner-only regular file without following links.
pub(crate) fn open_private_new(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        let flag = O_NOFOLLOW.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::Unsupported,
                "O_NOFOLLOW is unsupported on this Unix target",
            )
        })?;
        options.mode(0o600).custom_flags(flag);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = options.open(path)?;
    let metadata = file.metadata()?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt as _;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
        if metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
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

/// A uniquely named private source file removed when dropped.
pub(crate) struct ScratchFile {
    path: PathBuf,
}

impl ScratchFile {
    /// Create one unpredictable source file in `workdir`.
    pub(crate) fn create(workdir: &Path, contents: &[u8]) -> Result<Self> {
        ensure_private_directory(workdir)?;
        for _ in 0..128 {
            let path = workdir.join(format!(
                ".int-bridge-{}.lean",
                hermes_evolve_core::fs::random_hex(16)?
            ));
            match open_private_new(&path) {
                Ok(mut file) => {
                    if let Err(error) = file.write_all(contents).and_then(|()| file.sync_all()) {
                        drop(file);
                        let _ = fs::remove_file(&path);
                        return Err(CodeError::Io(error));
                    }
                    return Ok(Self { path });
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(CodeError::Io(error)),
            }
        }
        Err(CodeError::Io(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "could not create a unique source file",
        )))
    }

    /// Return the source path.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScratchFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// A uniquely named owner-only temporary directory removed when dropped.
pub(crate) struct TempDir {
    path: PathBuf,
}

impl TempDir {
    /// Create a temporary directory with the given name prefix.
    pub(crate) fn create(prefix: &str) -> Result<Self> {
        let base = std::env::temp_dir();
        ensure_private_directory(&base)?;
        for _ in 0..128 {
            let candidate = base.join(format!(
                "{prefix}{}",
                hermes_evolve_core::fs::random_hex(16)?
            ));
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt as _;
                builder.mode(0o700);
            }
            match builder.create(&candidate) {
                Ok(()) => return Ok(Self { path: candidate }),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(CodeError::Io(error)),
            }
        }
        Err(CodeError::Io(io::Error::new(
            io::ErrorKind::AlreadyExists,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporary_directories_use_random_names_and_private_modes() {
        let first = TempDir::create("prefix-");
        assert!(first.is_ok());
        let Ok(first) = first else {
            return;
        };
        let Some(name) = first.path().file_name().and_then(|name| name.to_str()) else {
            return;
        };
        let Some(suffix) = name.strip_prefix("prefix-") else {
            return;
        };
        assert_eq!(suffix.len(), 32);
        assert!(suffix.bytes().all(|byte| byte.is_ascii_hexdigit()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = first
                .path()
                .metadata()
                .map(|metadata| metadata.permissions().mode() & 0o777);
            assert_eq!(mode.ok(), Some(0o700));
        }
    }
}
