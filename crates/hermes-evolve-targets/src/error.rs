//! Shared error type for target contracts, policies, search, and the CLI.

use thiserror::Error;

/// Errors raised by target suite operations.
#[derive(Debug, Error)]
pub enum TargetsError {
    /// A suite or gate contract was violated; the message matches the reference text.
    #[error("{0}")]
    Contract(String),
    /// A decision policy or proposer could not produce an answer.
    #[error("{0}")]
    Policy(String),
    /// Source text could not be read or extracted.
    #[error("{0}")]
    Source(String),
    /// A filesystem operation failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// A JSON document could not be parsed or encoded.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// A statistics computation failed.
    #[error(transparent)]
    Stats(#[from] hermes_evolve_stats::StatsError),
    /// An inference provider raised an exception with a known class name.
    #[error("{message}")]
    Lm {
        /// Upstream exception class name.
        kind: String,
        /// Upstream exception detail.
        message: String,
    },
}

impl TargetsError {
    /// Return the upstream exception class name associated with this error.
    pub fn kind_name(&self) -> &str {
        match self {
            Self::Contract(_) => "ContractError",
            Self::Policy(_) => "PolicyError",
            Self::Source(_) => "SourceError",
            Self::Io(_) => "OSError",
            Self::Json(_) => "JSONDecodeError",
            Self::Stats(_) => "StatsError",
            Self::Lm { kind, .. } => kind,
        }
    }
}

/// Result alias for target operations.
pub type Result<T> = std::result::Result<T, TargetsError>;
