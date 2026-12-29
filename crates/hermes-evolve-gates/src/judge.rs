//! Rubric judging with strict wire adapters, decimal validation, and failure reporting.

use std::cell::Cell;
use std::collections::BTreeMap;

use hermes_evolve_core::config::EvolutionConfig;

use crate::decimal::Decimal;
use crate::error::{GatesError, Result};
use crate::fitness::{FitnessScore, ScoreValue, at_most};
use crate::pycompat::{trim_python, usize_to_f64};

const JUDGE_FIELDS: [&str; 4] = [
    "correctness",
    "procedure_following",
    "conciseness",
    "feedback",
];
const MAX_JSON_DEPTH: usize = 128;

/// Inputs supplied to a rubric judge for one candidate output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JudgeRequest<'a> {
    /// The task the agent was given.
    pub task_input: &'a str,
    /// Rubric describing what a good response looks like.
    pub expected_behavior: &'a str,
    /// The agent's actual response.
    pub agent_output: &'a str,
}

/// Raw judge fields before decimal range validation.
#[derive(Debug, Clone, PartialEq)]
pub struct JudgeResult {
    /// Raw correctness score.
    pub correctness: ScoreValue,
    /// Raw procedure-following score.
    pub procedure_following: ScoreValue,
    /// Raw conciseness score.
    pub conciseness: ScoreValue,
    /// Textual feedback for reflective mutation.
    pub feedback: Option<String>,
}

/// Scores one candidate output against a rubric.
pub trait RubricJudge {
    /// Evaluate the request and return the raw judge fields.
    fn evaluate(&self, request: &JudgeRequest<'_>) -> Result<JudgeResult>;
}

/// Wire format used for judge predictions. XML remains the implicit default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum JudgeAdapter {
    /// `[[ ## field ## ]]`-style field markers.
    #[default]
    Xml,
    /// One unambiguous judge JSON object.
    Json,
}

impl JudgeAdapter {
    /// Parse score fields while preserving decimal lexemes until validation.
    pub fn parse(self, completion: &str) -> Result<JudgeResult> {
        match self {
            Self::Xml => parse_xml(completion),
            Self::Json => parse_json(completion),
        }
    }
}

/// Deterministic completion adapter usable anywhere a rubric judge is injected.
#[derive(Debug, Clone)]
pub struct JudgeCompletion {
    completion: String,
    adapter: JudgeAdapter,
}

impl JudgeCompletion {
    /// Construct a raw completion evaluator with the XML default or JSON opt-in.
    pub fn new(completion: impl Into<String>, adapter: JudgeAdapter) -> Self {
        Self {
            completion: completion.into(),
            adapter,
        }
    }
}

impl RubricJudge for JudgeCompletion {
    fn evaluate(&self, _request: &JudgeRequest<'_>) -> Result<JudgeResult> {
        self.adapter.parse(&self.completion)
    }
}

/// Rubric-based judge scorer with length penalty and sticky failure reporting.
pub struct LLMJudge {
    config: EvolutionConfig,
    judge: Box<dyn RubricJudge>,
    failed: Cell<bool>,
    adapter_failures: Cell<u64>,
}

impl LLMJudge {
    /// Build a judge from configuration and a rubric evaluator.
    pub fn new(config: EvolutionConfig, judge: impl RubricJudge + 'static) -> Self {
        Self::from_boxed(config, Box::new(judge))
    }

    /// Build a judge from an already boxed rubric evaluator.
    pub fn from_boxed(config: EvolutionConfig, judge: Box<dyn RubricJudge>) -> Self {
        Self {
            config,
            judge,
            failed: Cell::new(false),
            adapter_failures: Cell::new(0),
        }
    }

    /// Configuration held by this judge.
    pub fn config(&self) -> &EvolutionConfig {
        &self.config
    }

    /// Whether any prediction or rejected grade has failed on this judge.
    pub fn failed(&self) -> bool {
        self.failed.get()
    }

    /// Number of invalid JSON adapter failures, excluding recovered fallbacks.
    pub fn adapter_failures(&self) -> u64 {
        self.adapter_failures.get()
    }

    /// Model identifier used for judging.
    ///
    /// The judge model is preferred; when it is empty the evaluation model is
    /// used, matching the reference temperature-zero judge selection.
    pub fn model(&self) -> &str {
        if self.config.judge_model.is_empty() {
            self.config.eval_model.as_str()
        } else {
            self.config.judge_model.as_str()
        }
    }

    /// Score one agent output and apply the length penalty.
    pub fn score(
        &self,
        task_input: &str,
        expected_behavior: &str,
        agent_output: &str,
        artifact_size: Option<usize>,
        max_size: Option<usize>,
    ) -> Result<FitnessScore> {
        let request = JudgeRequest {
            task_input,
            expected_behavior,
            agent_output,
        };
        let outcome = self
            .judge
            .evaluate(&request)
            .and_then(|result| score_judge_result(&result, artifact_size, max_size));
        if let Err(error) = &outcome {
            self.failed.set(true);
            if error.kind() == "AdapterParseError" {
                self.adapter_failures
                    .set(self.adapter_failures.get().saturating_add(1));
            }
        }
        outcome
    }
}

/// Validate raw judge decimals before binary rounding and produce a fitness score.
pub fn score_judge_result(
    result: &JudgeResult,
    artifact_size: Option<usize>,
    max_size: Option<usize>,
) -> Result<FitnessScore> {
    let correctness = judge_dimension(&result.correctness)?;
    let procedure_following = judge_dimension(&result.procedure_following)?;
    let conciseness = judge_dimension(&result.conciseness)?;
    Ok(FitnessScore {
        correctness,
        procedure_following,
        conciseness,
        length_penalty: length_penalty(artifact_size, max_size),
        feedback: result.feedback.clone().unwrap_or_default(),
    })
}

/// Validate one raw decimal field before converting it to `f64`.
fn judge_dimension(value: &ScoreValue) -> Result<f64> {
    let text = match value {
        ScoreValue::Bool(_) => return Err(numeric_error()),
        ScoreValue::Number(number) => {
            if !number.is_finite() {
                return Err(range_error());
            }
            number.to_string()
        }
        ScoreValue::Text(text) => trim_python(unquote(trim_python(text))).to_owned(),
    };
    if is_non_finite(&text) {
        return Err(range_error());
    }
    let decimal = Decimal::parse(&text).ok_or_else(numeric_error)?;
    if !decimal.is_in_unit_interval() {
        return Err(range_error());
    }
    Ok(decimal.to_f64())
}

fn unquote(text: &str) -> &str {
    if text.len() >= 2 {
        let first = text.as_bytes().first().copied();
        let last = text.as_bytes().last().copied();
        if matches!(first, Some(b'\'' | b'"')) && first == last {
            return text.get(1..text.len() - 1).unwrap_or(text);
        }
    }
    text
}

fn is_non_finite(text: &str) -> bool {
    matches!(
        text.to_ascii_lowercase().as_str(),
        "nan"
            | "+nan"
            | "-nan"
            | "snan"
            | "+snan"
            | "-snan"
            | "inf"
            | "+inf"
            | "-inf"
            | "infinity"
            | "+infinity"
            | "-infinity"
    )
}

fn numeric_error() -> GatesError {
    GatesError::Value("Judge dimensions must be numeric".to_owned())
}

fn range_error() -> GatesError {
    GatesError::Value("Judge dimensions must be in [0, 1]".to_owned())
}

fn adapter_error() -> GatesError {
    GatesError::Runtime("AdapterParseError: [omitted]".to_owned())
}

/// Compute the length penalty for an artifact size relative to a maximum.
pub fn length_penalty(artifact_size: Option<usize>, max_size: Option<usize>) -> f64 {
    let (Some(size), Some(maximum)) = (artifact_size, max_size) else {
        return 0.0;
    };
    if maximum == 0 {
        return 0.0;
    }
    let ratio = usize_to_f64(size) / usize_to_f64(maximum);
    if ratio > 0.9 {
        at_most((ratio - 0.9) * 3.0, 0.3)
    } else {
        0.0
    }
}

fn parse_xml(completion: &str) -> Result<JudgeResult> {
    let mut markers = Vec::new();
    for field in JUDGE_FIELDS {
        let marker = format!("[[ ## {field} ## ]]");
        let matches: Vec<usize> = completion
            .match_indices(&marker)
            .map(|(index, _)| index)
            .collect();
        if matches.len() != 1 {
            return Err(adapter_error());
        }
        let start = matches.first().copied().ok_or_else(adapter_error)?;
        markers.push((field, start, start + marker.len()));
    }
    markers.sort_by_key(|(_, start, _)| *start);
    let mut values = BTreeMap::new();
    for (index, (field, _, content_start)) in markers.iter().enumerate() {
        let content_end = markers
            .get(index + 1)
            .map_or(completion.len(), |(_, start, _)| *start);
        let content = completion
            .get(*content_start..content_end)
            .ok_or_else(adapter_error)?;
        values.insert(*field, trim_python(content).to_owned());
    }
    Ok(JudgeResult {
        correctness: ScoreValue::Text(take_text(&mut values, "correctness")?),
        procedure_following: ScoreValue::Text(take_text(&mut values, "procedure_following")?),
        conciseness: ScoreValue::Text(take_text(&mut values, "conciseness")?),
        feedback: Some(take_text(&mut values, "feedback")?),
    })
}

fn take_text(values: &mut BTreeMap<&str, String>, field: &str) -> Result<String> {
    values.remove(field).ok_or_else(adapter_error)
}

#[derive(Debug)]
enum JsonValue {
    Null,
    Bool,
    Number(String),
    String(String),
    Array,
    Object(BTreeMap<String, JsonValue>),
}

fn parse_json(completion: &str) -> Result<JudgeResult> {
    let trimmed = trim_python(completion);
    let unfenced = strip_json_fence(trimmed);
    let value = JsonParser::new(unfenced)
        .parse()
        .map_err(|()| adapter_error())?;
    let JsonValue::Object(mut fields) = value else {
        return Err(adapter_error());
    };
    Ok(JudgeResult {
        correctness: take_json_score(&mut fields, "correctness")?,
        procedure_following: take_json_score(&mut fields, "procedure_following")?,
        conciseness: take_json_score(&mut fields, "conciseness")?,
        feedback: match fields.remove("feedback") {
            Some(JsonValue::String(feedback)) => Some(feedback),
            _ => None,
        },
    })
}

fn strip_json_fence(text: &str) -> &str {
    let normalized = text.strip_suffix("\r\n").unwrap_or(text);
    if (normalized.starts_with("```json\r\n") || normalized.starts_with("```\r\n"))
        && normalized.ends_with("```")
        && let Some(start) = normalized.find("\r\n").map(|index| index + 2)
    {
        return normalized
            .get(start..normalized.len() - 3)
            .unwrap_or(normalized);
    }
    if (normalized.starts_with("```json\n") || normalized.starts_with("```\n"))
        && normalized.ends_with("```")
        && let Some(start) = normalized.find('\n').map(|index| index + 1)
    {
        return normalized
            .get(start..normalized.len() - 3)
            .unwrap_or(normalized);
    }
    normalized
}

fn take_json_score(fields: &mut BTreeMap<String, JsonValue>, field: &str) -> Result<ScoreValue> {
    match fields.remove(field).ok_or_else(adapter_error)? {
        JsonValue::Number(number) | JsonValue::String(number) => Ok(ScoreValue::Text(number)),
        JsonValue::Bool | JsonValue::Null | JsonValue::Array | JsonValue::Object(_) => {
            Err(numeric_error())
        }
    }
}

struct JsonParser<'a> {
    input: &'a [u8],
    source: &'a str,
    position: usize,
}

impl<'a> JsonParser<'a> {
    fn new(source: &'a str) -> Self {
        Self {
            input: source.as_bytes(),
            source,
            position: 0,
        }
    }

    fn parse(mut self) -> std::result::Result<JsonValue, ()> {
        self.skip_whitespace();
        let value = self.value(0)?;
        self.skip_whitespace();
        if self.position == self.input.len() {
            Ok(value)
        } else {
            Err(())
        }
    }

    fn value(&mut self, depth: usize) -> std::result::Result<JsonValue, ()> {
        if depth > MAX_JSON_DEPTH {
            return Err(());
        }
        match self.peek() {
            Some(b'{') => self.object(depth + 1),
            Some(b'[') => self.array(depth + 1),
            Some(b'"') => self.string().map(JsonValue::String),
            Some(b't') => {
                self.literal("true")?;
                Ok(JsonValue::Bool)
            }
            Some(b'f') => {
                self.literal("false")?;
                Ok(JsonValue::Bool)
            }
            Some(b'n') => {
                self.literal("null")?;
                Ok(JsonValue::Null)
            }
            Some(b'N') => {
                self.literal("NaN")?;
                Ok(JsonValue::Number("NaN".to_owned()))
            }
            Some(b'I') => {
                self.literal("Infinity")?;
                Ok(JsonValue::Number("Infinity".to_owned()))
            }
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => Err(()),
        }
    }

    fn object(&mut self, depth: usize) -> std::result::Result<JsonValue, ()> {
        self.expect(b'{')?;
        self.skip_whitespace();
        let mut fields = BTreeMap::new();
        if self.consume(b'}') {
            return Ok(JsonValue::Object(fields));
        }
        loop {
            self.skip_whitespace();
            let key = self.string()?;
            self.skip_whitespace();
            self.expect(b':')?;
            self.skip_whitespace();
            let value = self.value(depth)?;
            if fields.insert(key, value).is_some() {
                return Err(());
            }
            self.skip_whitespace();
            if self.consume(b'}') {
                return Ok(JsonValue::Object(fields));
            }
            self.expect(b',')?;
        }
    }

    fn array(&mut self, depth: usize) -> std::result::Result<JsonValue, ()> {
        self.expect(b'[')?;
        self.skip_whitespace();
        if self.consume(b']') {
            return Ok(JsonValue::Array);
        }
        loop {
            self.skip_whitespace();
            self.value(depth)?;
            self.skip_whitespace();
            if self.consume(b']') {
                return Ok(JsonValue::Array);
            }
            self.expect(b',')?;
        }
    }

    fn string(&mut self) -> std::result::Result<String, ()> {
        self.expect(b'"')?;
        let start = self.position;
        let mut escaped = false;
        while let Some(byte) = self.peek() {
            if escaped {
                escaped = false;
                self.position += 1;
                continue;
            }
            match byte {
                b'\\' => {
                    escaped = true;
                    self.position += 1;
                }
                b'"' => {
                    let raw = self.source.get(start..self.position).ok_or(())?;
                    let text = format!("\"{raw}\"");
                    self.position += 1;
                    return serde_json::from_str(&text).map_err(|_| ());
                }
                0x00..=0x1f => return Err(()),
                _ => self.position += 1,
            }
        }
        Err(())
    }

    fn number(&mut self) -> std::result::Result<JsonValue, ()> {
        let start = self.position;
        self.consume(b'-');
        if self.literal_if("Infinity") {
            return Ok(JsonValue::Number("-Infinity".to_owned()));
        }
        match self.peek() {
            Some(b'0') => self.position += 1,
            Some(b'1'..=b'9') => {
                self.position += 1;
                self.digits();
            }
            _ => return Err(()),
        }
        if self.consume(b'.') {
            let before = self.position;
            self.digits();
            if self.position == before {
                return Err(());
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.position += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.position += 1;
            }
            let before = self.position;
            self.digits();
            if self.position == before {
                return Err(());
            }
        }
        let text = self.source.get(start..self.position).ok_or(())?.to_owned();
        Ok(JsonValue::Number(text))
    }

    fn digits(&mut self) {
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.position += 1;
        }
    }

    fn literal(&mut self, literal: &str) -> std::result::Result<(), ()> {
        if self
            .source
            .get(self.position..)
            .is_some_and(|rest| rest.starts_with(literal))
        {
            self.position += literal.len();
            Ok(())
        } else {
            Err(())
        }
    }

    fn literal_if(&mut self, literal: &str) -> bool {
        self.literal(literal).is_ok()
    }

    fn expect(&mut self, expected: u8) -> std::result::Result<(), ()> {
        if self.consume(expected) {
            Ok(())
        } else {
            Err(())
        }
    }

    fn consume(&mut self, expected: u8) -> bool {
        if self.peek() == Some(expected) {
            self.position += 1;
            true
        } else {
            false
        }
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.position += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.input.get(self.position).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::strip_json_fence;

    #[test]
    fn json_fences_accept_lf_and_crlf_only() {
        assert_eq!(strip_json_fence("```json\n{}\n```"), "{}\n");
        assert_eq!(strip_json_fence("```json\r\n{}\r\n```"), "{}\r\n");
        assert_eq!(strip_json_fence("```json\t{}\t```"), "```json\t{}\t```");
    }
}
