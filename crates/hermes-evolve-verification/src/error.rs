//! Shared error type for verification instruments.

use thiserror::Error;

/// A verification integrity failure, a rejected input, or an I/O problem.
#[derive(Debug, Error)]
pub enum VerificationError {
    /// An integrity check failed; nothing may be scored or accepted.
    #[error("{0}")]
    Integrity(String),
    /// An input value was outside its accepted domain.
    #[error("{0}")]
    Value(String),
    /// A document could not be parsed as strict JSON.
    #[error("{0}")]
    Parse(String),
    /// A filesystem operation failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// A JSON document could not be serialized.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// A statistics computation failed.
    #[error(transparent)]
    Stats(#[from] hermes_evolve_stats::StatsError),
}

impl VerificationError {
    /// Return the upstream exception class name for diagnostic output.
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Integrity(_) => "VerificationError",
            Self::Value(_) | Self::Parse(_) | Self::Json(_) | Self::Stats(_) => "ValueError",
            Self::Io(_) => "OSError",
        }
    }

    /// Return the process exit status associated with this error category.
    pub const fn exit_code(&self) -> i32 {
        2
    }
}

/// Result alias for verification operations.
pub type Result<T> = std::result::Result<T, VerificationError>;
