//! Error reporting shared by the factory modules.

/// Errors raised by search, transfer checks, and catalog development.
///
/// [`FactoryError::Value`] messages mirror the reference `ValueError` texts
/// verbatim so callers can rely on the exact wording.
#[derive(Debug, thiserror::Error)]
pub enum FactoryError {
    /// A rejected input or witnessed contract violation.
    #[error("{0}")]
    Value(String),
    /// A filesystem operation failed.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON encoding or decoding failed.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Result alias for factory operations.
pub type Result<T> = std::result::Result<T, FactoryError>;
