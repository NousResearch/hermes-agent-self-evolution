//! Error types shared by the verification instrument modules.

use thiserror::Error;

/// Errors produced by instrument validation or bounded file access.
///
/// The [`InstrumentsError::Value`] messages mirror the reference validation
/// texts so callers can rely on the exact wording where it is explicit.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum InstrumentsError {
    /// An input failed validation; the message matches the reference text.
    #[error("{0}")]
    Value(String),
    /// A filesystem operation failed.
    #[error("{0}")]
    Io(String),
    /// A symbolic link was refused while loading a file.
    #[error("refusing symlink: {0}")]
    Symlink(String),
}

impl From<std::io::Error> for InstrumentsError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error.to_string())
    }
}

impl From<hermes_evolve_stats::StatsError> for InstrumentsError {
    fn from(error: hermes_evolve_stats::StatsError) -> Self {
        Self::Value(error.to_string())
    }
}

/// Result alias for instrument operations.
pub type Result<T> = std::result::Result<T, InstrumentsError>;
