//! Error type shared by the gate modules.

use hermes_evolve_core::EvolutionError;

/// A rejected input, exhausted budget, or runtime failure.
///
/// [`GatesError::Value`] mirrors the reference `ValueError` texts verbatim,
/// [`GatesError::Runtime`] and [`GatesError::Timeout`] mirror the reference
/// `RuntimeError` texts with timeout attribution kept in the variant, and
/// [`GatesError::BudgetExhausted`] reports a spent model call budget.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GatesError {
    /// An input or protocol violated a precondition.
    #[error("{0}")]
    Value(String),
    /// A runtime operation failed.
    #[error("{0}")]
    Runtime(String),
    /// A runtime operation could not finish before its timeout.
    ///
    /// Kept separate from [`GatesError::Runtime`] so callers can attribute a
    /// timeout without inspecting the message.
    #[error("{0}")]
    Timeout(String),
    /// A model call budget was spent before the operation completed.
    #[error("{0}")]
    BudgetExhausted(String),
}

impl GatesError {
    /// Return the upstream exception category used by failure ledgers.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Value(_) => "ValueError",
            Self::Runtime(message) if message == "AdapterParseError: [omitted]" => {
                "AdapterParseError"
            }
            Self::Runtime(_) | Self::Timeout(_) => "RuntimeError",
            Self::BudgetExhausted(_) => "BudgetExhausted",
        }
    }

    /// Report whether a timeout caused this error, using only its variant.
    pub const fn is_timeout(&self) -> bool {
        matches!(self, Self::Timeout(_))
    }
}

impl From<EvolutionError> for GatesError {
    fn from(error: EvolutionError) -> Self {
        match error {
            EvolutionError::Value(message)
            | EvolutionError::FileNotFound(message)
            | EvolutionError::InvalidSeed(message)
            | EvolutionError::InvalidRange(message) => Self::Value(message),
            EvolutionError::Json(error) => Self::Value(error.to_string()),
            EvolutionError::Io(error) => Self::Runtime(error.to_string()),
        }
    }
}

/// Result alias for gate operations.
pub type Result<T> = std::result::Result<T, GatesError>;
