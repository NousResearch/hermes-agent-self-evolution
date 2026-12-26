//! Integration contracts for the frozen asset manifest and retired legacy sources.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

use hermes_evolve_core::digest::sha256_hex;

const MANIFEST_PATH: &str = "assets/MANIFEST.sha256";
const RETIRED_LEGACY_TREE: &str = "evolution/code";
const EXPECTED_MANIFEST_ENTRIES: usize = 31;

#[test]
fn manifest_entries_match_regular_files_inside_the_repository() {
    let root = repository_root();
    let retired_root = root.join(RETIRED_LEGACY_TREE);
    assert!(
        !retired_root.exists(),
        "retired legacy tree {} must not exist",
        retired_root.display()
    );
    assert!(
        fs::symlink_metadata(&retired_root).is_err_and(|error| error.kind() == ErrorKind::NotFound),
        "retired legacy tree {} must not exist as a symlink either",
        retired_root.display()
    );
    let manifest =
        fs::read_to_string(root.join(MANIFEST_PATH)).expect("asset manifest should be readable");
    let mut entries = 0_usize;
    let mut seen = BTreeSet::new();

    for (index, line) in manifest.lines().enumerate() {
        let line_number = index + 1;
        assert!(!line.is_empty(), "manifest line {line_number} is empty");
        let (expected, relative) = line.split_once("  ").unwrap_or_else(|| {
            panic!("manifest line {line_number} must separate digest and path with two spaces")
        });
        assert_eq!(
            expected.len(),
            64,
            "manifest line {line_number} digest must contain 64 hexadecimal characters"
        );
        assert!(
            expected
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
            "manifest line {line_number} digest must be lowercase hexadecimal"
        );
        assert!(
            !relative.is_empty(),
            "manifest line {line_number} path is empty"
        );
        let relative_path = Path::new(relative);
        assert!(
            !relative.starts_with("evolution/code/")
                && !relative_path.starts_with(Path::new(RETIRED_LEGACY_TREE)),
            "manifest line {line_number} references the retired evolution/code tree: {relative}"
        );
        assert!(
            relative_path
                .components()
                .all(|component| matches!(component, Component::Normal(_))),
            "manifest line {line_number} path must stay inside the repository"
        );
        assert!(
            seen.insert(relative.to_owned()),
            "manifest line {line_number} repeats {relative}"
        );

        let path = root.join(relative_path);

        // Walk every component without following symlinks so a linked directory or
        // final file cannot disguise a path that leaves the frozen fixture tree.
        let mut components = relative_path.components().peekable();
        let mut current = root.clone();
        while let Some(component) = components.next() {
            let Component::Normal(part) = component else {
                unreachable!("manifest paths were checked to contain only normal components");
            };
            current.push(part);
            if components.peek().is_none() {
                continue;
            }
            let metadata = fs::symlink_metadata(&current).unwrap_or_else(|error| {
                panic!(
                    "manifest line {line_number} path {relative} component {} is unavailable: {error}",
                    current.display()
                )
            });
            let file_type = metadata.file_type();
            assert!(
                !file_type.is_symlink(),
                "manifest line {line_number} path {relative} traverses symlink {}",
                current.display()
            );
            assert!(
                file_type.is_dir(),
                "manifest line {line_number} path {relative} component {} is not a directory",
                current.display()
            );
        }

        let canonical = fs::canonicalize(&path).unwrap_or_else(|error| {
            panic!("manifest line {line_number} path {relative} does not resolve: {error}")
        });
        assert!(
            canonical.starts_with(&root),
            "manifest line {line_number} path {relative} escapes the repository"
        );
        let metadata = fs::symlink_metadata(&path).unwrap_or_else(|error| {
            panic!("manifest line {line_number} path {relative} metadata is unavailable: {error}")
        });
        assert!(
            metadata.file_type().is_file(),
            "manifest line {line_number} path {relative} is not a regular file"
        );
        let bytes = fs::read(&canonical).unwrap_or_else(|error| {
            panic!("manifest line {line_number} path {relative} is unreadable: {error}")
        });
        assert_eq!(
            sha256_hex(&bytes),
            expected,
            "manifest line {line_number} digest mismatch for {relative}"
        );
        entries += 1;
    }

    assert_eq!(
        entries, EXPECTED_MANIFEST_ENTRIES,
        "asset manifest must list exactly {EXPECTED_MANIFEST_ENTRIES} files"
    );
    assert_eq!(
        seen.len(),
        EXPECTED_MANIFEST_ENTRIES,
        "asset manifest must list exactly {EXPECTED_MANIFEST_ENTRIES} unique files"
    );
}

#[test]
fn no_python_sources_exist_anywhere() {
    let root = repository_root();
    let mut python_files = Vec::new();
    collect_python_files(&root, &root, &mut python_files);
    python_files.sort();

    assert!(
        python_files.is_empty(),
        "Python source files or symlinks exist in the repository: {python_files:?}"
    );
}

fn repository_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root should resolve")
}

fn collect_python_files(root: &Path, directory: &Path, python_files: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(directory).unwrap_or_else(|error| {
        panic!("failed to read directory {}: {error}", directory.display())
    });
    let mut entries: Vec<_> = entries
        .map(|entry| {
            entry.unwrap_or_else(|error| {
                panic!(
                    "failed to read directory entry in {}: {error}",
                    directory.display()
                )
            })
        })
        .collect();
    entries.sort_by_key(fs::DirEntry::file_name);

    for entry in entries {
        let file_name = entry.file_name();
        if directory == root
            && (file_name.as_os_str() == OsStr::new(".git")
                || file_name.as_os_str() == OsStr::new("target"))
        {
            continue;
        }
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).unwrap_or_else(|error| {
            panic!("failed to inspect metadata for {}: {error}", path.display())
        });
        let file_type = metadata.file_type();
        if file_type.is_dir() {
            collect_python_files(root, &path, python_files);
        } else if (file_type.is_file() || file_type.is_symlink()) && has_python_extension(&path) {
            let relative = path
                .strip_prefix(root)
                .expect("walked paths should stay inside the repository");
            python_files.push(relative.to_path_buf());
        }
    }
}

fn has_python_extension(path: &Path) -> bool {
    path.extension()
        .and_then(OsStr::to_str)
        .is_some_and(|extension| extension.eq_ignore_ascii_case("py"))
}
