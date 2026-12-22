//! Error types for inference configuration, budgets, and route validation.

use thiserror::Error;

/// Errors raised while configuring or invoking inference routes.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LmError {
    /// Invalid role, endpoint, budget, or retry configuration.
    #[error("{0}")]
    Config(String),
    /// A call, wall-clock, or token budget was spent before a request.
    #[error("LM budget exhausted ({reason}) before a {role} call")]
    BudgetExhausted {
        /// Budget dimension that was exhausted.
        reason: String,
        /// Role whose call was refused.
        role: String,
    },
    /// The response stopped at the output limit.
    #[error("Model response stopped at the length limit")]
    IncompleteGeneration,
    /// The response did not report a normal text stop.
    #[error("Expected a completed text response")]
    IncompleteResponse,
    /// A pinned role did not return the required provider model ID.
    #[error("Missing or unexpected {role} model ID")]
    ModelIdentity {
        /// Role whose provider assertion failed validation.
        role: String,
    },
    /// An earlier identity failure closed a dedicated run budget.
    #[error("Model identity check already failed for this run")]
    ModelIdentityCheckFailed,
    /// A value failed validation.
    #[error("{0}")]
    InvalidValue(String),
    /// A provider returned a non-success HTTP status.
    #[error("{provider} returned HTTP {status}")]
    HttpStatus {
        /// Provider label used in the message.
        provider: String,
        /// HTTP status code.
        status: u16,
    },
    /// An SSRF endpoint policy refused the destination before connecting.
    ///
    /// Raised when every resolved address of a host was blocked (loopback,
    /// link-local, cloud metadata, or private without an allowlist entry).
    /// Policy refusals are never retried.
    #[error(
        "endpoint policy refused the request to {host} (blocked or non-allowlisted private address)"
    )]
    PolicyRefused {
        /// Destination host refused by policy.
        host: String,
    },
    /// A transport or client operation failed.
    #[error("{0}")]
    Client(String),
    /// A request could not finish before its timeout.
    ///
    /// Kept separate from [`LmError::Client`] so callers can attribute a
    /// timeout without inspecting a message that may quote the request.
    #[error("{0}")]
    Timeout(String),
    /// A scripted replay queue had no remaining outcome.
    #[error("scripted response queue is exhausted")]
    MockExhausted,
}

impl LmError {
    /// Create a configuration error from a message.
    pub fn config(message: impl Into<String>) -> Self {
        Self::Config(message.into())
    }

    /// Create a validation error from a message.
    pub fn invalid_value(message: impl Into<String>) -> Self {
        Self::InvalidValue(message.into())
    }

    /// Create a budget exhaustion error.
    pub fn budget_exhausted(reason: impl Into<String>, role: impl Into<String>) -> Self {
        Self::BudgetExhausted {
            reason: reason.into(),
            role: role.into(),
        }
    }

    /// Return the upstream error class name used for failure accounting.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Config(_) => "ModelConfigError",
            Self::BudgetExhausted { .. } => "BudgetExhausted",
            Self::IncompleteGeneration | Self::IncompleteResponse => "IncompleteGeneration",
            Self::ModelIdentity { .. } | Self::ModelIdentityCheckFailed => "ModelIdentityError",
            Self::InvalidValue(_) => "ValueError",
            Self::HttpStatus { .. } | Self::Client(_) | Self::Timeout(_) => "RuntimeError",
            Self::PolicyRefused { .. } => "SSRFPolicyError",
            Self::MockExhausted => "MockExhausted",
        }
    }

    /// Report whether a request timeout caused this error.
    ///
    /// Attribution uses the variant alone; a message may quote the request.
    pub const fn is_timeout(&self) -> bool {
        matches!(self, Self::Timeout(_))
    }
}

/// Result alias for fallible operations in this crate.
pub type Result<T> = std::result::Result<T, LmError>;
