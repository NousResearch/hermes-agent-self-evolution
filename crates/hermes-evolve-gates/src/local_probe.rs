//! Explicit local diagnostics with a deterministic transport boundary.
//!
//! Selection and response validation mirror the reference loopback probe.
//! The network call itself is represented by [`LocalProbeTransport`], so this
//! crate never opens sockets or spawns processes.

use serde_json::Value;

use crate::error::{GatesError, Result};
use crate::pycompat::trim_python;

pub use hermes_evolve_core::local_probe::{
    LOCAL_MODELS, local_probe_model, local_probe_model_from,
};

/// Loopback host used by the local probe.
pub const PROBE_HOST: &str = "127.0.0.1";
/// Loopback port used by the local probe.
pub const PROBE_PORT: u16 = 11434;
/// HTTP path of the local chat endpoint.
pub const PROBE_PATH: &str = "/api/chat";
/// Content type sent with probe requests.
pub const PROBE_CONTENT_TYPE: &str = "application/json";
/// Default timeout for one probe request, in seconds.
pub const DEFAULT_TIMEOUT_SECONDS: u64 = 120;

/// Message for a packet that must be a JSON object.
const OBJECT_ERROR: &str = "Expected a JSON object";
/// Message for a packet with the wrong model or a streaming request.
const INVALID_PACKET: &str = "Expected the configured local model and a non-streaming request";
/// Message for a response carrying a different or missing model.
const MODEL_MISMATCH: &str = "local probe returned a different or missing model";
/// Message for a response without a complete single decision.
const INCOMPLETE_DECISION: &str = "incomplete model decision";

/// One prepared loopback chat request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeRequest {
    /// Loopback host address.
    pub host: &'static str,
    /// Loopback port.
    pub port: u16,
    /// HTTP path for the chat endpoint.
    pub path: &'static str,
    /// Request content type header.
    pub content_type: &'static str,
    /// Request timeout in seconds.
    pub timeout_seconds: u64,
    /// Compact JSON request body.
    pub body: String,
}

/// HTTP status and body returned by a probe transport.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeHttpResponse {
    /// HTTP status code.
    pub status: u16,
    /// Response body text.
    pub body: String,
}

/// Sends one loopback chat request and returns its HTTP status and body.
pub trait LocalProbeTransport {
    /// Post `request` to the configured local endpoint.
    fn post_json(&self, request: &ProbeRequest) -> Result<ProbeHttpResponse>;
}

/// Validate a packet and send it with an explicitly selected local model.
pub fn local_chat_with<T: LocalProbeTransport>(
    transport: &T,
    model: &str,
    packet: &Value,
    timeout_seconds: u64,
) -> Result<Value> {
    let Some(object) = packet.as_object() else {
        return Err(GatesError::Value(OBJECT_ERROR.to_owned()));
    };
    let selected = local_probe_model_from(Some(model)).map_err(GatesError::from)?;
    let model_matches = object.get("model").and_then(Value::as_str) == Some(selected);
    let non_streaming = matches!(object.get("stream"), Some(Value::Bool(false)));
    if !model_matches || !non_streaming {
        return Err(GatesError::Value(INVALID_PACKET.to_owned()));
    }
    let body =
        serde_json::to_string(packet).map_err(|error| GatesError::Value(error.to_string()))?;
    let request = ProbeRequest {
        host: PROBE_HOST,
        port: PROBE_PORT,
        path: PROBE_PATH,
        content_type: PROBE_CONTENT_TYPE,
        timeout_seconds,
        body,
    };
    let response = transport.post_json(&request)?;
    if response.status != 200 {
        let status = response.status;
        return Err(GatesError::Runtime(format!(
            "local Ollama returned HTTP {status}"
        )));
    }
    let data: Value = serde_json::from_str(&response.body)
        .map_err(|error| GatesError::Value(error.to_string()))?;
    validate_probe_response(&data, selected)
}

/// Send one loopback chat request using the environment-selected model.
pub fn local_chat<T: LocalProbeTransport>(
    transport: &T,
    packet: &Value,
    timeout_seconds: u64,
) -> Result<Value> {
    let model = local_probe_model().map_err(GatesError::from)?;
    local_chat_with(transport, model, packet, timeout_seconds)
}

/// Send one loopback chat request with the default timeout.
pub fn local_chat_default<T: LocalProbeTransport>(transport: &T, packet: &Value) -> Result<Value> {
    local_chat(transport, packet, DEFAULT_TIMEOUT_SECONDS)
}

/// Validate the complete single decision returned by the probe endpoint.
fn validate_probe_response(data: &Value, expected_model: &str) -> Result<Value> {
    let Some(object) = data.as_object() else {
        return Err(GatesError::Value(MODEL_MISMATCH.to_owned()));
    };
    let model_matches = object.get("model").and_then(Value::as_str) == Some(expected_model);
    if !model_matches {
        return Err(GatesError::Value(MODEL_MISMATCH.to_owned()));
    }
    let text = object
        .get("message")
        .and_then(Value::as_object)
        .and_then(|message| message.get("content"))
        .and_then(Value::as_str);
    let done = matches!(object.get("done"), Some(Value::Bool(true)));
    let done_reason = object.get("done_reason").and_then(Value::as_str) == Some("stop");
    let has_text = text.is_some_and(|content| !trim_python(content).is_empty());
    if !done || !done_reason || !has_text {
        return Err(GatesError::Value(INCOMPLETE_DECISION.to_owned()));
    }
    Ok(data.clone())
}
