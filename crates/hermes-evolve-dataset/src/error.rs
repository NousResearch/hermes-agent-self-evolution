//! Error reporting for dataset loading, splitting, and auditing.

/// Errors raised while reading, validating, splitting, or auditing datasets.
#[derive(Debug, thiserror::Error)]
pub enum DatasetError {
    /// A filesystem operation failed.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON encoding or decoding failed.
    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// A JSONL line was malformed or held an invalid row.
    #[error("{0}")]
    MalformedLine(String),
    /// A JSONL line exceeded the configured byte limit.
    #[error("{0}")]
    OversizedLine(String),
    /// A case identifier appeared more than once.
    #[error("{0}")]
    DuplicateId(String),
    /// An input contained no rows where at least one row is required.
    #[error("{0}")]
    EmptyInput(String),
    /// A split name is not one of train, val, or holdout.
    #[error("{0}")]
    InvalidSplit(String),
    /// An explicit group appeared in more than one split.
    #[error("{0}")]
    StraddlingGroup(String),
    /// A row or label failed validation.
    #[error("{0}")]
    Validation(String),
    /// A bounded input limit was exceeded.
    #[error("{0}")]
    LimitExceeded(String),
}

/// Result alias for fallible dataset operations.
pub type Result<T> = std::result::Result<T, DatasetError>;
