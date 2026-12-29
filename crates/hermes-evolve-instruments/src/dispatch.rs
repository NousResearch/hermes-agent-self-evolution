//! Offline Chat Completions canary for a disposable repair worker.

use serde_json::{Map, Value};

use crate::error::Result;
use crate::fsutil::random_hex;
use crate::pyjson::{PyJson, json_default, ordered_default};
use crate::value::invalid;

/// Callback contract for one isolated dispatch exchange.
pub trait Exchange {
    /// Stage the probe file, serve the scripted stream and return the follow-up
    /// outbound request without forwarding it to any provider.
    fn exchange(
        &mut self,
        path: &str,
        marker: &str,
        respond: &mut dyn FnMut(&Value) -> Result<Vec<u8>>,
    ) -> Result<Value>;
}

impl<F> Exchange for F
where
    F: FnMut(&str, &str, &mut dyn FnMut(&Value) -> Result<Vec<u8>>) -> Result<Value>,
{
    fn exchange(
        &mut self,
        path: &str,
        marker: &str,
        respond: &mut dyn FnMut(&Value) -> Result<Vec<u8>>,
    ) -> Result<Value> {
        self(path, marker, respond)
    }
}

/// Validate the read_file tool offer in a first request.
fn read_file_offered(first: &Map<String, Value>) -> Result<bool> {
    let Some(tools) = first.get("tools") else {
        return Ok(false);
    };
    let Value::Array(items) = tools else {
        return invalid("read_file not offered");
    };
    let mut offered = false;
    for item in items {
        let Some(tool) = item.as_object() else {
            return invalid("read_file not offered");
        };
        let Some(function) = tool.get("function") else {
            continue;
        };
        let Some(function) = function.as_object() else {
            return invalid("read_file not offered");
        };
        if function.get("name").and_then(Value::as_str) == Some("read_file") {
            offered = true;
        }
    }
    Ok(offered)
}

/// Build one streaming chunk frame for the scripted tool call.
fn chunk_frame(model: &str, delta: PyJson, finish: Option<&str>) -> Result<String> {
    let choice = PyJson::Object(vec![
        ("index".to_owned(), PyJson::Int(0)),
        ("delta".to_owned(), delta),
        (
            "finish_reason".to_owned(),
            match finish {
                Some(reason) => PyJson::Str(reason.to_owned()),
                None => PyJson::Null,
            },
        ),
    ]);
    let chunk = PyJson::Object(vec![
        ("id".to_owned(), PyJson::Str("chatcmpl-probe".to_owned())),
        (
            "object".to_owned(),
            PyJson::Str("chat.completion.chunk".to_owned()),
        ),
        ("created".to_owned(), PyJson::Int(1)),
        ("model".to_owned(), PyJson::Str(model.to_owned())),
        ("choices".to_owned(), PyJson::Array(vec![choice])),
    ]);
    Ok(format!("data: {}", ordered_default(&chunk)?))
}

/// Validate the follow-up request that must carry the fresh file marker.
fn validate_follow_up(
    second: &Value,
    model: &str,
    marker: &str,
    path: &str,
    call_id: &str,
) -> Result<()> {
    let failure = "read_file did not return the workspace marker to the agent";
    let Some(second) = second.as_object() else {
        return invalid("missing follow-up request for the selected model");
    };
    if second.get("model").and_then(Value::as_str) != Some(model) {
        return invalid("missing follow-up request for the selected model");
    }
    let Some(messages) = second.get("messages").and_then(Value::as_array) else {
        return invalid(failure);
    };
    if messages.len() < 2 {
        return invalid(failure);
    }
    let Some(assistant) = messages.get(messages.len() - 2).and_then(Value::as_object) else {
        return invalid(failure);
    };
    let Some(result) = messages.last().and_then(Value::as_object) else {
        return invalid(failure);
    };
    let Some(tool_calls) = assistant.get("tool_calls").and_then(Value::as_array) else {
        return invalid(failure);
    };
    if tool_calls.len() != 1 {
        return invalid(failure);
    }
    let Some(call) = tool_calls.first().and_then(Value::as_object) else {
        return invalid(failure);
    };
    let Some(function) = call.get("function").and_then(Value::as_object) else {
        return invalid(failure);
    };
    let Some(arguments_text) = function.get("arguments").and_then(Value::as_str) else {
        return invalid(failure);
    };
    let Ok(arguments) = serde_json::from_str::<Value>(arguments_text) else {
        return invalid(failure);
    };
    let mut expected = Map::new();
    expected.insert("path".to_owned(), Value::String(path.to_owned()));
    expected.insert("limit".to_owned(), Value::from(1_u64));
    let content = result
        .get("content")
        .and_then(Value::as_str)
        .is_some_and(|text| text.contains(marker));
    let valid = assistant.get("role").and_then(Value::as_str) == Some("assistant")
        && call.get("id").and_then(Value::as_str) == Some(call_id)
        && function.get("name").and_then(Value::as_str) == Some("read_file")
        && arguments == Value::Object(expected)
        && result.get("role").and_then(Value::as_str) == Some("tool")
        && result.get("tool_call_id").and_then(Value::as_str) == Some(call_id)
        && content;
    if valid { Ok(()) } else { invalid(failure) }
}

/// Require one real read_file round trip before starting a separate paid run.
pub fn preflight<E: Exchange + ?Sized>(model: &str, exchange: &mut E) -> Result<()> {
    let path = format!("probe_{}.txt", random_hex(8)?);
    let marker = random_hex(24)?;
    let call_id = format!("call_{}", random_hex(12)?);
    let arguments = PyJson::Object(vec![
        ("path".to_owned(), PyJson::Str(path.clone())),
        ("limit".to_owned(), PyJson::Int(1)),
    ]);
    let arguments_json = ordered_default(&arguments)?;
    let mut sent = false;
    let mut respond = |first: &Value| -> Result<Vec<u8>> {
        let request_message = "expected one streaming request for the selected model";
        if sent {
            return invalid(request_message);
        }
        let Some(request) = first.as_object() else {
            return invalid(request_message);
        };
        if request.get("model").and_then(Value::as_str) != Some(model)
            || !matches!(request.get("stream"), Some(Value::Bool(true)))
        {
            return invalid(request_message);
        }
        if !read_file_offered(request)? {
            return invalid("read_file not offered");
        }
        let serialized = json_default(first)?;
        if serialized.contains(marker.as_str()) {
            return invalid("marker visible before dispatch");
        }
        let call = PyJson::Object(vec![
            ("index".to_owned(), PyJson::Int(0)),
            ("id".to_owned(), PyJson::Str(call_id.clone())),
            ("type".to_owned(), PyJson::Str("function".to_owned())),
            (
                "function".to_owned(),
                PyJson::Object(vec![
                    ("name".to_owned(), PyJson::Str("read_file".to_owned())),
                    ("arguments".to_owned(), PyJson::Str(arguments_json.clone())),
                ]),
            ),
        ]);
        let delta = PyJson::Object(vec![
            ("role".to_owned(), PyJson::Str("assistant".to_owned())),
            ("content".to_owned(), PyJson::Null),
            ("tool_calls".to_owned(), PyJson::Array(vec![call])),
        ]);
        let frames = [
            chunk_frame(model, delta, None)?,
            chunk_frame(model, PyJson::Object(Vec::new()), Some("tool_calls"))?,
        ];
        sent = true;
        let body = format!("{}\n\ndata: [DONE]\n\n", frames.join("\n\n"));
        Ok(body.into_bytes())
    };
    let second = exchange.exchange(&path, &marker, &mut respond)?;
    drop(respond);
    if !sent {
        return invalid("missing follow-up request for the selected model");
    }
    validate_follow_up(&second, model, &marker, &path, &call_id)
}
