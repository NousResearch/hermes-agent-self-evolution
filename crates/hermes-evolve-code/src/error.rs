//! Error reporting for code search, replay, and bridge operations.

use thiserror::Error;

/// Errors raised by code search, replay, and integer bridge operations.
///
/// Validation and rejection variants display their payload verbatim so callers
/// can match the reference messages exactly.
#[derive(Debug, Error)]
pub enum CodeError {
    /// A filesystem operation failed.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// A source file could not be decoded as UTF-8.
    #[error("invalid UTF-8: {0}")]
    InvalidUtf8(String),
    /// JSON encoding or decoding failed.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    /// An input is outside the whitelisted subset; mirrors the reference rejection.
    #[error("{0}")]
    Reject(String),
    /// Python source could not be parsed.
    #[error("{0}")]
    Syntax(String),
    /// A value failed validation; the message matches the reference text.
    #[error("{0}")]
    Value(String),
    /// A subprocess failed or returned an unexpected status.
    #[error("{0}")]
    Subprocess(String),
    /// A bounded input limit was exceeded.
    #[error("{0}")]
    Limit(String),
    /// A symlink was refused while loading a file.
    #[error("refusing symlink: {0}")]
    Symlink(String),
}

/// Result alias for fallible code search operations.
pub type Result<T> = std::result::Result<T, CodeError>;
