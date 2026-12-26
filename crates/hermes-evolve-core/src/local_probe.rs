//! Explicit selection for local diagnostics.

use crate::{EvolutionError, Result};

/// Local diagnostic tags accepted by the reference contract.
pub const LOCAL_MODELS: [&str; 2] = ["nemotron-3-super:latest", "qwen4:35b"];

const INVALID_SELECTION: &str = "Set EVOLUTION_LOCAL_MODEL to a locally provisioned tag in ('nemotron-3-super:latest', 'qwen4:35b')";

/// Return the explicitly configured local diagnostic tag.
pub fn local_probe_model() -> Result<&'static str> {
    local_probe_model_from(std::env::var("EVOLUTION_LOCAL_MODEL").ok().as_deref())
}

/// Validate an optional local diagnostic tag without reading the environment.
pub fn local_probe_model_from(val: Option<&str>) -> Result<&'static str> {
    match val {
        Some("nemotron-3-super:latest") => Ok(LOCAL_MODELS[0]),
        Some("qwen4:35b") => Ok(LOCAL_MODELS[1]),
        _ => Err(EvolutionError::Value(INVALID_SELECTION.to_owned())),
    }
}
