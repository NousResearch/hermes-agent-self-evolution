//! Error type shared by the optimization modules.

use thiserror::Error;

/// Errors raised by optimization helpers.
#[derive(Debug, Error)]
pub enum OptimizeError {
    /// A filesystem operation failed.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// A value failed validation.
    #[error("{0}")]
    Value(String),
    /// An inference client call failed.
    #[error(transparent)]
    Lm(#[from] hermes_evolve_lm::LmError),
}

impl OptimizeError {
    /// Create a validation error from a message.
    pub fn value(message: impl Into<String>) -> Self {
        Self::Value(message.into())
    }
}

/// Result alias for optimization operations.
pub type Result<T> = std::result::Result<T, OptimizeError>;
