//! Error and result types shared by the pipeline modules.

use thiserror::Error;

use crate::{EXIT_BUDGET, EXIT_ERROR};

/// Errors raised by the evolution pipeline.
#[derive(Debug, Error)]
pub enum PipelineError {
    /// An invalid option, configuration value, or pipeline state.
    #[error("{0}")]
    Value(String),
    /// The requested skill could not be located.
    #[error("{0}")]
    SkillNotFound(String),
    /// A lesson probe sidecar failed validation.
    #[error("Invalid lesson probes: {0}")]
    InvalidLessonProbes(String),
    /// The evaluation dataset could not be loaded or validated.
    #[error("{0}")]
    Dataset(String),
    /// A model-backed evaluation failed while constructing the dataset.
    #[error("{message}")]
    DatasetModel {
        /// Stable exception-style category used by metrics and the call ledger.
        kind: &'static str,
        /// Diagnostic text retained for the caller, not persisted in metrics.
        message: String,
    },
    /// The optimizer failed to return a candidate body.
    #[error("{0}")]
    Optimizer(String),
    /// The rubric judge or fitness metric failed.
    #[error("{0}")]
    Judge(String),
    /// A paired statistics calculation failed.
    #[error("{0}")]
    Stats(String),
    /// Holdout evaluation stopped without a verdict.
    #[error("Incomplete holdout ({type_name}): {location}; no verdict")]
    IncompleteHoldout {
        /// Exception-style category reported in metrics.
        type_name: String,
        /// Arm, one-based case and phase, or a pre-case description.
        location: String,
    },
    /// The source skill changed while optimization ran.
    #[error("Skill changed during optimization; refusing to overwrite it")]
    SourceChanged,
    /// A shared call or wall-clock budget was exhausted.
    #[error("LM budget exhausted: {0}")]
    BudgetExhausted(String),
    /// A filesystem operation failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// JSON encoding or decoding failed.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

impl PipelineError {
    /// Create a validation error from a message.
    pub fn value(message: impl Into<String>) -> Self {
        Self::Value(message.into())
    }

    /// Create a structured dataset evaluation failure.
    pub fn dataset_model(kind: &'static str, message: impl Into<String>) -> Self {
        Self::DatasetModel {
            kind,
            message: message.into(),
        }
    }

    /// Return the process exit status associated with this error.
    pub const fn exit_code(&self) -> u8 {
        match self {
            Self::BudgetExhausted(_) => EXIT_BUDGET,
            Self::Value(_)
            | Self::SkillNotFound(_)
            | Self::InvalidLessonProbes(_)
            | Self::Dataset(_)
            | Self::DatasetModel { .. }
            | Self::Optimizer(_)
            | Self::Judge(_)
            | Self::Stats(_)
            | Self::IncompleteHoldout { .. }
            | Self::SourceChanged
            | Self::Io(_)
            | Self::Json(_) => EXIT_ERROR,
        }
    }
}

impl From<hermes_evolve_dataset::DatasetError> for PipelineError {
    fn from(error: hermes_evolve_dataset::DatasetError) -> Self {
        Self::Dataset(error.to_string())
    }
}

impl From<hermes_evolve_ingest::IngestError> for PipelineError {
    fn from(error: hermes_evolve_ingest::IngestError) -> Self {
        match error {
            hermes_evolve_ingest::IngestError::SyntheticDataset(message) => {
                Self::dataset_model("SyntheticDatasetError", message)
            }
            hermes_evolve_ingest::IngestError::RelevanceScore(message) => {
                Self::dataset_model("RelevanceScoreError", message)
            }
            other => Self::Dataset(other.to_string()),
        }
    }
}

impl From<hermes_evolve_optimize::OptimizeError> for PipelineError {
    fn from(error: hermes_evolve_optimize::OptimizeError) -> Self {
        Self::Optimizer(error.to_string())
    }
}

impl From<hermes_evolve_stats::StatsError> for PipelineError {
    fn from(error: hermes_evolve_stats::StatsError) -> Self {
        Self::Stats(error.to_string())
    }
}

impl From<hermes_evolve_lm::LmError> for PipelineError {
    fn from(error: hermes_evolve_lm::LmError) -> Self {
        match &error {
            hermes_evolve_lm::LmError::BudgetExhausted { .. } => {
                Self::BudgetExhausted(error.to_string())
            }
            hermes_evolve_lm::LmError::Config(_) => Self::Value(error.to_string()),
            _ => Self::dataset_model(error.kind(), error.to_string()),
        }
    }
}

/// Result alias for pipeline operations.
pub type Result<T> = std::result::Result<T, PipelineError>;
