//! Decision policies mapping rendered cards and a request to one label.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Result, TargetsError};
use crate::util::trim_py;

/// Label returned when a policy abstains.
pub const NO_DECISION: &str = "__none__";

/// Default instruction shared by direct and predictor-style policies.
pub const DEFAULT_INSTRUCTION: &str =
    "Pick the single option that best handles the request. Answer with the option name only.";

const STOP_WORDS: &str = "the a an and or of to in on for with is are be it this that from by as \
at use used when you your can will not into via any all its their they them than then also only \
file files";

fn is_stop_word(word: &str) -> bool {
    STOP_WORDS.split_whitespace().any(|stop| stop == word)
}

/// Tokenize text into lowercase content terms with plural suffixes removed.
pub fn tokens(text: &str) -> Vec<String> {
    let lowered: String = text.to_lowercase();
    let bytes = lowered.as_bytes();
    let mut output = Vec::new();
    let mut index = 0_usize;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte.is_ascii_lowercase() {
            let start = index;
            index += 1;
            while index < bytes.len() {
                let next = bytes[index];
                if next.is_ascii_lowercase() || next.is_ascii_digit() || next == b'_' {
                    index += 1;
                } else {
                    break;
                }
            }
            if index - start >= 2 {
                let word = &lowered[start..index];
                if word.len() >= 3 && !is_stop_word(word) {
                    let token = if word.ends_with('s') && word.len() > 4 {
                        &word[..word.len() - 1]
                    } else {
                        word
                    };
                    output.push(token.to_owned());
                }
            }
        } else {
            index += 1;
        }
    }
    output
}

/// Render cards as sorted bullet options.
fn options_text(cards: &BTreeMap<String, String>) -> String {
    cards
        .iter()
        .map(|(label, text)| format!("- {label}: {text}"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// One chat message sent to a backend.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmMessage {
    /// Message role such as `user` or `system`.
    pub role: String,
    /// Message content.
    pub content: String,
}

impl LlmMessage {
    /// Create a message with an explicit role and content.
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }

    /// Create a user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }
}

/// One normalized inference request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LlmRequest {
    /// Configured model identifier.
    pub model: String,
    /// Optional system instruction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    /// Ordered conversation messages.
    pub messages: Vec<LlmMessage>,
    /// Sampling temperature when requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// Output token ceiling when requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<i64>,
}

/// One normalized inference response.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LlmResponse {
    /// Assembled text content when present.
    #[serde(default)]
    pub text: Option<String>,
    /// Provider finish reason.
    #[serde(default)]
    pub finish_reason: String,
    /// Provider payload fields, including the served model identifier.
    #[serde(default)]
    pub provider_data: Option<BTreeMap<String, Value>>,
}

/// Backend interface for normalized inference calls.
pub trait Lm {
    /// Return the configured model identifier.
    fn model(&self) -> &str;
    /// Execute one normalized request.
    fn complete(&self, request: &LlmRequest) -> Result<LlmResponse>;
}

impl<T: Lm + ?Sized> Lm for Rc<T> {
    fn model(&self) -> &str {
        (**self).model()
    }

    fn complete(&self, request: &LlmRequest) -> Result<LlmResponse> {
        (**self).complete(request)
    }
}

/// Decision policy mapping cards and a request to one label.
pub trait Policy {
    /// Stable policy name reported in run documents.
    fn name(&self) -> &str;
    /// Choose one label, an abstention marker, or fail closed.
    fn decide(&self, cards: &BTreeMap<String, String>, request: &str) -> Result<String>;
}

/// Deterministic offline policy using length-normalized IDF overlap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LexicalPolicy;

impl LexicalPolicy {
    /// Stable policy name.
    pub const NAME: &'static str = "lexical";

    /// Create a lexical policy.
    pub fn new() -> Self {
        Self
    }
}

impl Policy for LexicalPolicy {
    fn name(&self) -> &str {
        Self::NAME
    }

    #[allow(clippy::cast_precision_loss)]
    fn decide(&self, cards: &BTreeMap<String, String>, request: &str) -> Result<String> {
        if cards.is_empty() {
            return Err(TargetsError::Policy(
                "max() arg is an empty sequence".to_owned(),
            ));
        }
        let mut card_tokens: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
        let mut document_frequency: BTreeMap<String, usize> = BTreeMap::new();
        for (label, text) in cards {
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            for token in tokens(text) {
                *counts.entry(token).or_insert(0) += 1;
            }
            for token in counts.keys() {
                *document_frequency.entry(token.clone()).or_insert(0) += 1;
            }
            card_tokens.insert(label.clone(), counts);
        }
        let request_tokens: BTreeSet<String> = tokens(request).into_iter().collect();
        let card_count = cards.len() as f64;
        let mut scores: BTreeMap<String, f64> = BTreeMap::new();
        for (label, counts) in &card_tokens {
            let mut hit = 0.0_f64;
            for token in &request_tokens {
                if counts.contains_key(token) {
                    let frequency = document_frequency.get(token).copied().unwrap_or(1) as f64;
                    hit += (1.0 + card_count / frequency).ln();
                }
            }
            let total: usize = counts.values().sum();
            let denominator = (1.0 + total as f64).sqrt();
            scores.insert(label.clone(), hit / denominator);
        }
        let mut best = f64::NEG_INFINITY;
        for score in scores.values() {
            if *score > best {
                best = *score;
            }
        }
        let winners: Vec<&String> = scores
            .iter()
            .filter(|(_, score)| (**score).total_cmp(&best).is_eq())
            .map(|(label, _)| label)
            .collect();
        if best <= 0.0 || winners.len() != 1 {
            return Ok(NO_DECISION.to_owned());
        }
        Ok(winners
            .first()
            .map_or_else(|| NO_DECISION.to_owned(), |label| (**label).clone()))
    }
}

/// Verify that a response reports the exact expected served model identifier.
pub fn verify_model(response: &LlmResponse, expected: &str, role: &str) -> Result<()> {
    let served = response
        .provider_data
        .as_ref()
        .and_then(|data| data.get("model"))
        .and_then(Value::as_str);
    if trim_py(expected).is_empty() || served != Some(expected) {
        return Err(TargetsError::Policy(format!(
            "missing or unexpected {role} model ID; check --served-{role}-model"
        )));
    }
    Ok(())
}

/// Return the model identifier a well-behaved endpoint reports for `model`.
///
/// Endpoints echo the wire identifier back, and only one leading `openai/`
/// provider prefix is stripped on the wire, so the default expectation keeps
/// every other prefix intact (`azure/foo` expects `azure/foo`).
pub fn default_served_model(model: &str) -> String {
    model.strip_prefix("openai/").unwrap_or(model).to_owned()
}

/// One direct exact-label invocation per decision, without adapter fallback.
pub struct DirectPolicy {
    lm: Box<dyn Lm>,
    max_tokens: i64,
    served_model: String,
}

impl DirectPolicy {
    /// Stable policy name.
    pub const NAME: &'static str = "direct";
    /// Default generation cap per direct decision.
    pub const DEFAULT_MAX_TOKENS: i64 = 24;

    /// Create a direct policy with the default generation cap and no pin.
    pub fn with_default_tokens(lm: Box<dyn Lm>) -> Self {
        Self::new(lm, Self::DEFAULT_MAX_TOKENS, None)
    }

    /// Create a direct policy over a backend.
    pub fn new(lm: Box<dyn Lm>, max_tokens: i64, served_model: Option<String>) -> Self {
        let model = lm.model().to_owned();
        let served = served_model.unwrap_or_else(|| default_served_model(&model));
        Self {
            lm,
            max_tokens,
            served_model: served,
        }
    }

    /// Return the exact model identifier expected in provider payloads.
    pub fn served_model(&self) -> &str {
        &self.served_model
    }

    /// Return the generation cap requested per decision.
    pub fn max_tokens(&self) -> i64 {
        self.max_tokens
    }
}

impl Policy for DirectPolicy {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn decide(&self, cards: &BTreeMap<String, String>, request: &str) -> Result<String> {
        let options = options_text(cards);
        let system = format!("{DEFAULT_INSTRUCTION}\n{options}");
        let query = LlmRequest {
            model: self.lm.model().to_owned(),
            system: Some(system),
            messages: vec![LlmMessage::user(request)],
            temperature: Some(0.0),
            max_tokens: Some(self.max_tokens),
        };
        let response = match self.lm.complete(&query) {
            Ok(response) => response,
            Err(error) => {
                return Err(TargetsError::Policy(error.kind_name().to_owned()));
            }
        };
        verify_model(&response, &self.served_model, "task")?;
        if response.finish_reason != "stop" {
            return Err(TargetsError::Policy(
                "incomplete direct decision; check the generation budget".to_owned(),
            ));
        }
        let Some(result) = response.text.as_deref() else {
            return Err(TargetsError::Policy(
                "missing or malformed decision".to_owned(),
            ));
        };
        let choice = trim_py(result);
        if choice.is_empty() {
            return Err(TargetsError::Policy(
                "missing or malformed decision".to_owned(),
            ));
        }
        if cards.contains_key(choice) {
            Ok(choice.to_owned())
        } else {
            Ok(NO_DECISION.to_owned())
        }
    }
}

/// Predictor-style policy that extracts one option name from model text.
pub struct DSPyPolicy {
    lm: Box<dyn Lm>,
    instructions: String,
}

impl DSPyPolicy {
    /// Stable policy name.
    pub const NAME: &'static str = "dspy";

    /// Create a predictor-style policy over a backend.
    pub fn new(lm: Box<dyn Lm>, instructions: Option<String>) -> Self {
        Self {
            lm,
            instructions: instructions.unwrap_or_else(|| DEFAULT_INSTRUCTION.to_owned()),
        }
    }

    /// Return the signature instructions.
    pub fn instructions(&self) -> &str {
        &self.instructions
    }
}

impl Policy for DSPyPolicy {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn decide(&self, cards: &BTreeMap<String, String>, request: &str) -> Result<String> {
        let options = options_text(cards);
        let prompt = format!("options:\n{options}\n\nrequest: {request}");
        let query = LlmRequest {
            model: self.lm.model().to_owned(),
            system: Some(self.instructions.clone()),
            messages: vec![LlmMessage::user(prompt)],
            temperature: None,
            max_tokens: None,
        };
        let response = match self.lm.complete(&query) {
            Ok(response) => response,
            Err(TargetsError::Policy(message)) => {
                return Err(TargetsError::Policy(message));
            }
            Err(error) => {
                return Err(TargetsError::Policy(format!(
                    "{}: {error}",
                    error.kind_name()
                )));
            }
        };
        let raw = response.text.as_deref().unwrap_or("");
        let stripped = trim_py(raw);
        let choice = stripped.trim_matches(|character| matches!(character, '`' | '\'' | '"'));
        if choice.is_empty() {
            return Err(TargetsError::Policy("empty model choice".to_owned()));
        }
        let label = choice.trim_end_matches(['.', ',', ':']);
        if cards.contains_key(label) {
            Ok(label.to_owned())
        } else {
            Ok(NO_DECISION.to_owned())
        }
    }
}

/// Backend wrapper that checks model identity and completion on every response.
pub struct CheckedLm {
    inner: Box<dyn Lm>,
    role: String,
    expected: String,
    checked: Cell<usize>,
}

impl CheckedLm {
    /// Wrap a backend with a fixed role and optional expected model pin.
    pub fn new(inner: Box<dyn Lm>, role: impl Into<String>, pin: Option<String>) -> Self {
        let expected = pin
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| default_served_model(inner.model()));
        Self {
            inner,
            role: role.into(),
            expected,
            checked: Cell::new(0),
        }
    }

    /// Return the exact model identifier expected in provider payloads.
    pub fn expected(&self) -> &str {
        &self.expected
    }

    /// Return the number of verified complete responses.
    pub fn checked(&self) -> usize {
        self.checked.get()
    }
}

impl Lm for CheckedLm {
    fn model(&self) -> &str {
        self.inner.model()
    }

    fn complete(&self, request: &LlmRequest) -> Result<LlmResponse> {
        let response = self.inner.complete(request)?;
        verify_model(&response, &self.expected, &self.role)?;
        if response.finish_reason != "stop" {
            return Err(TargetsError::Policy(format!(
                "incomplete {} response",
                self.role
            )));
        }
        self.checked.set(self.checked.get() + 1);
        Ok(response)
    }
}
