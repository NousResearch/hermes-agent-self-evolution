//! Error type shared by the statistics modules.

/// A rejected input or an unrecoverable numeric condition.
///
/// The [`StatsError::Value`] messages mirror the reference `ValueError`
/// texts verbatim so callers can rely on the exact wording.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum StatsError {
    /// An input failed validation; the message matches the reference text.
    #[error("{0}")]
    Value(String),
    /// An exact intermediate result left the floating point range; the
    /// message matches the reference `OverflowError` text.
    #[error("{0}")]
    Overflow(String),
}

/// Result alias for statistics operations.
pub type Result<T> = std::result::Result<T, StatsError>;
