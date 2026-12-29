//! Error types for report export and library inspection.

/// Errors produced by report export and library inspection.
#[derive(Debug, thiserror::Error)]
pub enum ReportError {
    /// A filesystem operation failed.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON encoding or decoding failed.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    /// An input value failed validation.
    #[error("{0}")]
    Value(String),
}

impl ReportError {
    /// Construct a validation error from a message.
    pub fn value(message: impl Into<String>) -> Self {
        Self::Value(message.into())
    }
}

/// Result alias for report operations.
pub type Result<T> = std::result::Result<T, ReportError>;
