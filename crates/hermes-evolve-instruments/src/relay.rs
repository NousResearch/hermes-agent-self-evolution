//! Check the last JSON boundary of a text-only Chat Completions relay.

use std::net::IpAddr;

use serde_json::{Map, Value};

use crate::error::{InstrumentsError, Result};
use crate::pyjson::json_compact;
use crate::value::{has_content, invalid, keys_equal};

/// Route and cache settings passed to a relay planner.
#[derive(Clone, Copy, Debug)]
pub struct PlanRoute<'a> {
    /// Provider label.
    pub provider: &'a str,
    /// Pinned HTTPS base URL.
    pub base_url: &'a str,
    /// Selected model identifier.
    pub model: &'a str,
    /// API mode label passed to the planner.
    pub api_mode: &'a str,
    /// Whether cache markers are disabled.
    pub cache_disabled: bool,
    /// Cache TTL label.
    pub cache_ttl: &'a str,
}

/// Planner callback contract for one outbound message plan.
pub trait Planner {
    /// Plan cache markers on messages and return the planned messages and tools.
    fn plan(
        &mut self,
        messages: Value,
        tools: Option<Value>,
        route: &PlanRoute<'_>,
    ) -> Result<(Value, Option<Value>)>;
}

impl<F> Planner for F
where
    F: for<'a> FnMut(Value, Option<Value>, &PlanRoute<'a>) -> Result<(Value, Option<Value>)>,
{
    fn plan(
        &mut self,
        messages: Value,
        tools: Option<Value>,
        route: &PlanRoute<'_>,
    ) -> Result<(Value, Option<Value>)> {
        self(messages, tools, route)
    }
}

/// Immutable destination plan for one outbound chat request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packet {
    /// Provider used when the request was planned.
    provider: String,
    /// Pinned base URL used when the request was planned.
    base_url: String,
    /// Compact JSON expected outbound body.
    expected: String,
}

impl Packet {
    /// Provider label bound to this packet.
    pub fn provider(&self) -> &str {
        &self.provider
    }

    /// Base URL bound to this packet.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Decode a fresh body object from the expected compact JSON.
    pub fn body(&self) -> Result<Value> {
        serde_json::from_str(&self.expected)
            .map_err(|error| InstrumentsError::Value(error.to_string()))
    }

    /// Check that a final body and destination still match this packet.
    pub fn verify(&self, body: &Value, provider: &str, base_url: &str) -> Result<()> {
        if (provider, base_url) != (self.provider.as_str(), self.base_url.as_str()) {
            return invalid("outbound destination changed");
        }
        if json_compact(body)? != self.expected {
            return invalid("outbound request differs from the destination plan");
        }
        Ok(())
    }
}

/// Parsed destination components needed by the relay check.
struct UrlParts {
    /// Lowercased scheme, or an empty string when absent.
    scheme: String,
    /// Lowercased host, when the network location had one.
    hostname: Option<String>,
    /// Whether userinfo was present before the host.
    username_present: bool,
    /// Whether a nonempty query string was present.
    query_present: bool,
    /// Whether a nonempty fragment was present.
    fragment_present: bool,
}

/// Split an absolute URL into the components needed for destination checks.
fn split_url(input: &str) -> Option<UrlParts> {
    let (before_fragment, fragment) = input
        .split_once('#')
        .map_or((input, ""), |(prefix, fragment)| (prefix, fragment));
    let (before_query, query) = before_fragment
        .split_once('?')
        .map_or((before_fragment, ""), |(prefix, query)| (prefix, query));
    let bytes = before_query.as_bytes();
    let mut scheme_end = 0_usize;
    if bytes.first().is_some_and(u8::is_ascii_alphabetic) {
        scheme_end = 1;
        while bytes
            .get(scheme_end)
            .is_some_and(|byte| byte.is_ascii_alphanumeric() || matches!(*byte, b'+' | b'-' | b'.'))
        {
            scheme_end += 1;
        }
    }
    if scheme_end == 0 || bytes.get(scheme_end) != Some(&b':') {
        return Some(UrlParts {
            scheme: String::new(),
            hostname: None,
            username_present: false,
            query_present: !query.is_empty(),
            fragment_present: !fragment.is_empty(),
        });
    }
    let scheme = before_query
        .get(..scheme_end)
        .unwrap_or("")
        .to_ascii_lowercase();
    let after = before_query
        .get(scheme_end.saturating_add(1)..)
        .unwrap_or("");
    let netloc = if let Some(rest) = after.strip_prefix("//") {
        let end = rest.find('/').unwrap_or(rest.len());
        rest.get(..end).unwrap_or("")
    } else {
        ""
    };
    let username_present = netloc.contains('@');
    let hostport = netloc.rsplit_once('@').map_or(netloc, |(_, host)| host);
    let hostname = if netloc.is_empty() {
        None
    } else if let Some(rest) = hostport.strip_prefix('[') {
        let close = rest.find(']')?;
        rest.get(..close).map(str::to_ascii_lowercase)
    } else {
        let host = hostport.split(':').next().unwrap_or("");
        if host.is_empty() {
            None
        } else {
            Some(host.to_ascii_lowercase())
        }
    };
    Some(UrlParts {
        scheme,
        hostname,
        username_present,
        query_present: !query.is_empty(),
        fragment_present: !fragment.is_empty(),
    })
}

/// Return true when a hostname resolves to a loopback destination name.
fn is_local_host(hostname: &str) -> bool {
    let host = hostname.trim_end_matches('.');
    if let Ok(address) = host.parse::<IpAddr>() {
        return address.is_loopback();
    }
    host == "localhost" || host.ends_with(".localhost")
}

/// Remove cache markers from text blocks and collapse plain single blocks.
fn plain_messages(messages: &Value, disabled: bool) -> Result<String> {
    let Some(items) = messages.as_array() else {
        return invalid("expected message list");
    };
    let mut plain: Vec<Value> = Vec::with_capacity(items.len());
    for item in items {
        let Some(object) = item.as_object() else {
            return invalid("expected message object");
        };
        let mut message = object.clone();
        if let Some(Value::Array(parts)) = object.get("content").cloned() {
            let mut cleaned: Vec<Value> = Vec::with_capacity(parts.len());
            for part_value in parts {
                let Some(part) = part_value.as_object() else {
                    return invalid("expected text blocks");
                };
                if part.get("type").and_then(Value::as_str) != Some("text")
                    || !matches!(part.get("text"), Some(Value::String(_)))
                {
                    return invalid("expected text blocks");
                }
                let mut normalized = part.clone();
                if !disabled {
                    normalized.remove("cache_control");
                }
                cleaned.push(Value::Object(normalized));
            }
            if cleaned.len() == 1 {
                let collapse = cleaned
                    .first()
                    .and_then(Value::as_object)
                    .filter(|part| keys_equal(part, &["type", "text"]))
                    .and_then(|part| part.get("text"))
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                if let Some(text) = collapse {
                    message.insert("content".to_owned(), Value::String(text));
                } else {
                    message.insert("content".to_owned(), Value::Array(cleaned));
                }
            } else {
                message.insert("content".to_owned(), Value::Array(cleaned));
            }
        }
        plain.push(Value::Object(message));
    }
    json_compact(&Value::Array(plain))
}

/// Plan cache markers on a copy and build a verifiable outbound packet.
pub fn prepare<P: Planner + ?Sized>(
    request: &Value,
    planner: &mut P,
    provider: &str,
    base_url: &str,
    model: &str,
    cache_disabled: &Value,
    cache_ttl: &str,
) -> Result<Packet> {
    let destination_message = "expected a pinned HTTPS destination and matching model";
    let Some(parts) = split_url(base_url) else {
        return invalid(destination_message);
    };
    let Some(hostname) = parts.hostname.as_deref() else {
        return invalid(destination_message);
    };
    let local = is_local_host(hostname);
    let request_object = request.as_object();
    let model_matches = request_object
        .and_then(|object| object.get("model"))
        .and_then(Value::as_str)
        == Some(model);
    let disabled = match cache_disabled {
        Value::Bool(flag) => *flag,
        _ => return invalid(destination_message),
    };
    if local
        || parts.scheme != "https"
        || parts.username_present
        || parts.query_present
        || parts.fragment_present
        || !has_content(provider)
        || !has_content(model)
        || !model_matches
    {
        return invalid(destination_message);
    }
    let Some(request_object) = request_object else {
        return invalid("missing messages");
    };
    let Some(messages) = request_object.get("messages").cloned() else {
        return invalid("missing messages");
    };
    let tools = request_object.get("tools").cloned();
    let route = PlanRoute {
        provider,
        base_url,
        model,
        api_mode: "chat_completions",
        cache_disabled: disabled,
        cache_ttl,
    };
    let planner_tools = tools.clone().filter(|value| !value.is_null());
    let (planned_messages, output_tools) = planner.plan(messages.clone(), planner_tools, &route)?;
    if plain_messages(&planned_messages, disabled)? != plain_messages(&messages, false)? {
        return invalid("cache planning changed message content or left disabled markers");
    }
    let request_tools_compare = request_object
        .get("tools")
        .cloned()
        .unwrap_or_else(|| Value::Array(Vec::new()));
    let planned_json = json_compact(output_tools.as_ref().unwrap_or(&Value::Null))?;
    let request_json = json_compact(&request_tools_compare)?;
    if planned_json != request_json && !(tools.is_none() && output_tools.is_none()) {
        return invalid("cache planning changed tool definitions");
    }
    let mut body: Map<String, Value> = request_object.clone();
    body.insert("messages".to_owned(), planned_messages);
    if request_object.contains_key("tools") {
        body.insert("tools".to_owned(), output_tools.unwrap_or(Value::Null));
    }
    let expected = json_compact(&Value::Object(body))?;
    Ok(Packet {
        provider: provider.to_owned(),
        base_url: base_url.to_owned(),
        expected,
    })
}
