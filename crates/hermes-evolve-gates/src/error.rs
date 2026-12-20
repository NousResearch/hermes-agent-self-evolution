//! Error type shared by the gate modules.

use hermes_evolve_core::EvolutionError;

/// A rejected input or runtime failure.
///
/// [`GatesError::Value`] mirrors the reference `ValueError` texts verbatim
/// and [`GatesError::Runtime`] mirrors the reference `RuntimeError` texts.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GatesError {
    /// An input or protocol violated a precondition.
    #[error("{0}")]
    Value(String),
    /// A runtime operation failed.
    #[error("{0}")]
    Runtime(String),
}

impl GatesError {
    /// Return the upstream exception category used by failure ledgers.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Value(_) => "ValueError",
            Self::Runtime(message) if message == "AdapterParseError: [omitted]" => {
                "AdapterParseError"
            }
            Self::Runtime(_) => "RuntimeError",
        }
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
