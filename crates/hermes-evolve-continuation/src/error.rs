//! Error and result types shared by the continuation modules.

use hermes_evolve_lm::LmError;
use hermes_evolve_stats::StatsError;
use thiserror::Error;

/// Errors raised by continuation generation, execution, and verification.
#[derive(Debug, Error)]
pub enum ContinuationError {
    /// A value failed validation; the message matches the reference text.
    #[error("{0}")]
    Value(String),
    /// A checkpoint or runtime invariant failed.
    #[error("{0}")]
    Runtime(String),
    /// A shared model-call budget was exhausted.
    #[error("{0}")]
    BudgetExceeded(String),
    /// A bounded file or response exceeded its configured byte limit.
    #[error("{0}")]
    FileTooLarge(String),
    /// A filesystem operation failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// A JSON document could not be parsed or encoded.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// A shared inference route error propagated from the client layer.
    #[error(transparent)]
    Lm(#[from] LmError),
}

impl ContinuationError {
    /// Create a validation error from a message.
    pub(crate) fn value(message: impl Into<String>) -> Self {
        Self::Value(message.into())
    }

    /// Create a runtime error from a message.
    pub(crate) fn runtime(message: impl Into<String>) -> Self {
        Self::Runtime(message.into())
    }

    /// Convert a statistics error into the reference error category.
    pub(crate) fn from_stats(error: StatsError) -> Self {
        match error {
            StatsError::Value(message) => Self::Value(message),
            StatsError::Overflow(message) => Self::Runtime(message),
        }
    }

    /// Convert a shared inference error into the reference error category.
    pub(crate) fn from_lm(error: LmError) -> Self {
        match error {
            LmError::InvalidValue(message) => Self::Value(message),
            LmError::HttpStatus { provider, status } => {
                Self::Runtime(format!("{provider} returned HTTP {status}"))
            }
            LmError::Client(message) => Self::Runtime(message),
            other => Self::Lm(other),
        }
    }
}

/// Result alias for continuation operations.
pub type Result<T> = std::result::Result<T, ContinuationError>;
