//! Error reporting for text analysis.

/// Errors raised while reading or interpreting text artifacts.
#[derive(Debug, thiserror::Error)]
pub enum TextError {
    /// A document could not be read from disk.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// The YAML frontmatter block could not be parsed.
    #[error("invalid YAML: {0}")]
    InvalidYaml(String),
    /// The YAML frontmatter block parsed but its root is not a mapping.
    #[error("frontmatter is not a YAML mapping")]
    NotAMapping,
}

/// Result alias for fallible operations in this crate.
pub type Result<T> = std::result::Result<T, TextError>;
