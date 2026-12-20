//! Check the last JSON boundary of a text-only Chat Completions relay.

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr};

use serde_json::{Map, Value, json};

use hermes_evolve_instruments::relay::{PlanRoute, Planner};

use crate::error::{Result, VerificationError};
use crate::json::{canonical_string, parse_unique};

/// Immutable destination plan for one outbound chat request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packet {
    provider: String,
    base_url: String,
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
        parse_unique(&self.expected)
    }

    /// Check that a final body and destination still match this packet.
    pub fn verify(&self, body: &Value, provider: &str, base_url: &str) -> Result<()> {
        if (provider, base_url) != (self.provider.as_str(), self.base_url.as_str()) {
            return Err(VerificationError::Value(
                "outbound destination changed".to_owned(),
            ));
        }
        if canonical_string(body)? != self.expected {
            return Err(VerificationError::Value(
                "outbound request differs from the destination plan".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Parsed destination components needed by the relay check.
struct UrlParts {
    scheme: String,
    hostname: Option<String>,
    username_present: bool,
    query_present: bool,
    fragment_present: bool,
}

/// Split an absolute URL into the components needed for destination checks.
#[allow(clippy::manual_map, clippy::option_if_let_else)]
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

/// Return whether an IPv4 address denotes loopback.
fn ipv4_loopback(address: Ipv4Addr) -> bool {
    address.is_loopback()
}

/// Return true when a hostname resolves to a loopback destination name.
///
/// Scoped IPv6 literals (any host carrying a `%` zone delimiter) are refused
/// fail-closed because link-local and zone-scoped destinations are inherently
/// local. IPv4-mapped and deprecated IPv4-compatible IPv6 forms are
/// canonicalized before classification so `::ffff:127.0.0.1` and
/// `::ffff:7f00:1` are refused while non-loopback mapped addresses remain
/// valid.
fn is_local_host(hostname: &str) -> bool {
    let host = hostname.trim_end_matches('.');
    if host.contains('%') {
        return true;
    }
    if let Ok(parsed) = host.parse::<IpAddr>() {
        return match parsed {
            IpAddr::V4(v4) => v4.is_loopback(),
            IpAddr::V6(v6) => {
                v6.is_loopback()
                    || v6.to_ipv4_mapped().is_some_and(ipv4_loopback)
                    || v6.to_ipv4().is_some_and(ipv4_loopback)
            }
        };
    }
    host == "localhost" || host.ends_with(".localhost")
}

/// Return whether a map has exactly the two keys `type` and `text`.
fn only_type_and_text(part: &Map<String, Value>) -> bool {
    part.len() == 2 && part.contains_key("type") && part.contains_key("text")
}

/// Remove cache markers from text blocks and collapse plain single blocks.
fn plain_messages(messages: &Value, disabled: bool) -> Result<String> {
    let Some(items) = messages.as_array() else {
        return Err(VerificationError::Value("expected message list".to_owned()));
    };
    let mut plain: Vec<Value> = Vec::with_capacity(items.len());
    for item in items {
        let Some(object) = item.as_object() else {
            return Err(VerificationError::Value(
                "expected message object".to_owned(),
            ));
        };
        let mut message = object.clone();
        if let Some(Value::Array(parts)) = object.get("content").cloned() {
            let mut cleaned: Vec<Value> = Vec::with_capacity(parts.len());
            for part_value in parts {
                let Some(part) = part_value.as_object() else {
                    return Err(VerificationError::Value("expected text blocks".to_owned()));
                };
                if part.get("type").and_then(Value::as_str) != Some("text")
                    || !matches!(part.get("text"), Some(Value::String(_)))
                {
                    return Err(VerificationError::Value("expected text blocks".to_owned()));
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
                    .filter(|part| only_type_and_text(part))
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
    canonical_string(&Value::Array(plain))
}

fn scaffold_error() -> VerificationError {
    VerificationError::Value(
        "expected an enabled user scaffold at a valid message index".to_owned(),
    )
}

fn split_error() -> VerificationError {
    VerificationError::Value("expected a declared proper prefix of a user string".to_owned())
}

/// Plan cache markers on a copy and build a verifiable outbound packet.
///
/// `user_prefixes` declares the only user-string splits the planner may
/// introduce: a map from message index to a nonempty proper prefix. Each
/// declared index must name a user message with string content and a
/// non-whitespace remainder. When no prefixes are declared, the whole message
/// content must be unchanged; undeclared splits are refused.
#[allow(clippy::cognitive_complexity, clippy::too_many_arguments)]
pub fn prepare<P: Planner + ?Sized>(
    request: &Value,
    planner: &mut P,
    provider: &str,
    base_url: &str,
    model: &str,
    cache_disabled: bool,
    cache_ttl: &str,
    user_prefixes: Option<&BTreeMap<i64, String>>,
) -> Result<Packet> {
    let destination_message = "expected a pinned HTTPS destination and matching model";
    let Some(parts) = split_url(base_url) else {
        return Err(VerificationError::Value(destination_message.to_owned()));
    };
    let Some(hostname) = parts.hostname.as_deref() else {
        return Err(VerificationError::Value(destination_message.to_owned()));
    };
    let local = is_local_host(hostname);
    let request_object = request.as_object();
    let model_matches = request_object
        .and_then(|object| object.get("model"))
        .and_then(Value::as_str)
        == Some(model);
    if local
        || parts.scheme != "https"
        || parts.username_present
        || parts.query_present
        || parts.fragment_present
        || provider.trim().is_empty()
        || model.trim().is_empty()
        || !model_matches
    {
        return Err(VerificationError::Value(destination_message.to_owned()));
    }
    let Some(request_object) = request_object else {
        return Err(VerificationError::Value("missing messages".to_owned()));
    };
    let Some(messages) = request_object.get("messages").cloned() else {
        return Err(VerificationError::Value("missing messages".to_owned()));
    };
    let tools = request_object.get("tools").cloned();
    let route = PlanRoute {
        provider,
        base_url,
        model,
        api_mode: "chat_completions",
        cache_disabled,
        cache_ttl,
    };
    let planner_tools = tools.clone().filter(|value| !value.is_null());
    let (planned_messages, output_tools) = planner
        .plan(messages, planner_tools, &route)
        .map_err(|error| VerificationError::Value(error.to_string()))?;
    let mut expected = messages_base(request_object)?;
    if let Some(prefixes) = user_prefixes {
        for (index, prefix) in prefixes {
            if cache_disabled {
                return Err(scaffold_error());
            }
            let Ok(index) = usize::try_from(*index) else {
                return Err(scaffold_error());
            };
            let Some(items) = expected.as_array_mut() else {
                return Err(scaffold_error());
            };
            let Some(message) = items.get_mut(index).and_then(Value::as_object_mut) else {
                return Err(scaffold_error());
            };
            let role_ok = message.get("role").and_then(Value::as_str) == Some("user");
            let Some(text) = message.get("content").and_then(Value::as_str) else {
                return Err(split_error());
            };
            if !role_ok || prefix.is_empty() || !text.starts_with(prefix.as_str()) {
                return Err(split_error());
            }
            let Some(remainder) = text.strip_prefix(prefix.as_str()) else {
                return Err(split_error());
            };
            if remainder.trim().is_empty() {
                return Err(split_error());
            }
            let remainder = remainder.to_owned();
            message.insert(
                "content".to_owned(),
                json!([
                    {"type": "text", "text": prefix},
                    {"type": "text", "text": remainder}
                ]),
            );
        }
    }
    if plain_messages(&planned_messages, cache_disabled)? != plain_messages(&expected, false)? {
        return Err(VerificationError::Value(
            "cache planning changed message content or left disabled markers".to_owned(),
        ));
    }
    let no_tools = Value::Array(Vec::new());
    let request_tools_compare = request_object.get("tools").cloned().unwrap_or(no_tools);
    let planned_json = canonical_string(output_tools.as_ref().unwrap_or(&Value::Null))?;
    let request_json = canonical_string(&request_tools_compare)?;
    if planned_json != request_json && !(tools.is_none() && output_tools.is_none()) {
        return Err(VerificationError::Value(
            "cache planning changed tool definitions".to_owned(),
        ));
    }
    let mut body: Map<String, Value> = request_object.clone();
    body.insert("messages".to_owned(), planned_messages);
    if request_object.contains_key("tools") {
        body.insert("tools".to_owned(), output_tools.unwrap_or(Value::Null));
    }
    let expected = canonical_string(&Value::Object(body))?;
    Ok(Packet {
        provider: provider.to_owned(),
        base_url: base_url.to_owned(),
        expected,
    })
}

/// Copy the original message array for the declared-prefix comparison.
fn messages_base(request: &Map<String, Value>) -> Result<Value> {
    request
        .get("messages")
        .cloned()
        .ok_or_else(|| VerificationError::Value("missing messages".to_owned()))
}
