//! Error types shared by the core modules.

use thiserror::Error;

/// Errors produced while evaluating core contracts.
#[derive(Debug, Error)]
pub enum EvolutionError {
    /// An invalid value or usage request.
    #[error("{0}")]
    Value(String),
    /// A required file or directory was not found.
    #[error("{0}")]
    FileNotFound(String),
    /// A filesystem operation failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// JSON encoding or decoding failed.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// A random stream seed was invalid.
    #[error("{0}")]
    InvalidSeed(String),
    /// A value was outside its supported range.
    #[error("{0}")]
    InvalidRange(String),
}

impl EvolutionError {
    /// Return the process status associated with this error category.
    pub fn exit_code(&self) -> u8 {
        match self {
            Self::Value(_) | Self::Json(_) | Self::InvalidSeed(_) | Self::InvalidRange(_) => 2,
            Self::FileNotFound(_) | Self::Io(_) => 1,
        }
    }
}

/// Result type used by core operations.
pub type Result<T> = std::result::Result<T, EvolutionError>;
