//! Error reporting for Python source scanning and restricted parsing.

/// Errors raised while reading or interpreting Python source text.
#[derive(Debug, thiserror::Error)]
pub enum PySrcError {
    /// A source file could not be read.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// A source file contains bytes that are not valid UTF-8.
    #[error("invalid UTF-8: {0}")]
    InvalidUtf8(String),
    /// A symbol could not be extracted from its source.
    #[error("{0}")]
    Source(String),
}

/// Result alias for fallible operations in this crate.
pub type Result<T> = std::result::Result<T, PySrcError>;
