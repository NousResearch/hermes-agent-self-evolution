//! Error type shared by the routing modules.

use thiserror::Error;

/// Errors raised by routing operations.
#[derive(Debug, Error)]
pub enum RoutingError {
    /// A filesystem operation failed.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// A JSON document could not be parsed or encoded.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    /// A value failed validation; the message matches the reference text.
    #[error("{0}")]
    Value(String),
    /// A YAML document could not be parsed.
    #[error("invalid YAML: {0}")]
    InvalidYaml(String),
    /// A statistics computation failed.
    #[error("statistics error: {0}")]
    Stats(#[from] hermes_evolve_stats::StatsError),
}

/// Result alias for fallible routing operations.
pub type Result<T> = std::result::Result<T, RoutingError>;
