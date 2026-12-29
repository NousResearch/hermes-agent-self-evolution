//! Error reporting for ingestion, redaction, and dataset operations.

/// Errors raised by the ingestion crate.
#[derive(Debug, thiserror::Error)]
pub enum IngestError {
    /// A file or directory could not be read or written.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// A JSON document could not be decoded.
    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// A SQLite store could not be queried.
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    /// A golden dataset row is malformed; the message names the file and line.
    #[error("{0}")]
    GoldenCase(String),
    /// A value failed validation before scoring or dataset creation.
    #[error("{0}")]
    Validation(String),
    /// A generator answered, but its output cannot form an evaluation dataset.
    #[error("{0}")]
    SyntheticDataset(String),
    /// A relevance judge request failed or did not return a valid scoring object.
    #[error("{0}")]
    RelevanceScore(String),
    /// A required skill or golden dataset file was not found.
    #[error("{0}")]
    FileNotFound(String),
}

/// Result alias for fallible operations in this crate.
pub type Result<T> = std::result::Result<T, IngestError>;
