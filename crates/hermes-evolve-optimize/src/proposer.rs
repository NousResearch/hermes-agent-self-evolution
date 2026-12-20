//! Constraint-aware instruction proposer for skill evolution.
//!
//! The proposer asks a reflection model for a revision of a skill document,
//! checks the revision against the same growth, retention and nested header
//! checks the final gate enforces, repairs one rejected draft with the named
//! violations, and otherwise keeps the parent text for that round.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use hermes_evolve_lm::client::{ChatMessage, LlmClient, LlmRequest};
use hermes_evolve_text::constraints::{char_count, code_span_retention};
use hermes_evolve_text::frontmatter::{
    collapse_whitespace, parse_frontmatter, split_frontmatter, split_lines,
};
use regex::Regex;
use serde_json::Value;

use crate::error::{OptimizeError, Result};

/// Prompt template asking for a revised skill document.
pub const PROMPT_TEMPLATE: &str = r"I provided an AI agent with the following skill document as its instructions for a task:
<skill>
<curr_param>
</skill>

The following are examples of task inputs given to the agent, the agent's response for each, and feedback on how the response could be better:
```
<side_info>
```

Your task is to revise the skill document so the agent does better on tasks like these.

- Read the feedback carefully and change the document to address the recurring failures. Add niche, domain-specific facts the agent was missing.
- Revise, don't rewrite: keep the document's markdown structure, and keep every command, flag, file path and code snippet unless the feedback shows it is wrong. These details are expensive to rediscover.
- Prefer tightening and clarifying existing text over adding new sections.
- The revised document must be at most {max_chars} characters long (the current one is {cur_chars}).

Return the complete revised skill document between <skill> and </skill> tags, and nothing after the closing tag.";

/// Prompt template asking to repair a rejected revision.
pub const RETRY_TEMPLATE: &str = r"Your revision of an AI agent's skill document was rejected because {issues}.

Here is the rejected revision:
<skill>
<curr_param>
</skill>

For reference, here is the original document it was revised from:
<original>
{original}
</original>

And the task feedback that motivated the revision:
```
<side_info>
```

Fix the problems above with minimal edits to the rejected revision: restore any dropped commands/code snippets from the original verbatim, and cut redundant or wordy text until the document is at most {max_chars} characters.

Return the complete fixed skill document between <skill> and </skill> tags, and nothing after the closing tag.";

static SKILL_TAGS: OnceLock<Option<Regex>> = OnceLock::new();

/// Reflection model binding that sends one rendered proposal prompt.
pub struct ReflectionLm<'a> {
    client: &'a dyn LlmClient,
    model: String,
    temperature: Option<f64>,
    max_tokens: Option<u32>,
}

impl<'a> ReflectionLm<'a> {
    /// Bind an inference client and model identifier.
    pub fn new(client: &'a dyn LlmClient, model: impl Into<String>) -> Self {
        Self {
            client,
            model: model.into(),
            temperature: None,
            max_tokens: None,
        }
    }

    /// Return the bound model identifier.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Set the sampling temperature, rejecting non-finite values.
    pub fn with_temperature(mut self, temperature: f64) -> Result<Self> {
        if !temperature.is_finite() {
            return Err(OptimizeError::value("temperature must be a finite number"));
        }
        self.temperature = Some(temperature);
        Ok(self)
    }

    /// Set the output token ceiling.
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Send one prompt and return the raw response text.
    ///
    /// Responses that stopped at the output limit fail closed.
    pub fn complete_text(&self, prompt: &str) -> Result<String> {
        let mut request = LlmRequest::new(self.model.clone(), vec![ChatMessage::user(prompt)]);
        if let Some(temperature) = self.temperature {
            request = request.with_temperature(temperature);
        }
        if let Some(max_tokens) = self.max_tokens {
            request = request.with_max_tokens(max_tokens);
        }
        let response = self.client.complete(&request)?;
        response.check_complete()?;
        Ok(response.text)
    }
}

/// Constraint-aware instruction proposer that keeps revisions within skill limits.
#[derive(Debug, Clone, PartialEq)]
pub struct SkillEditProposer {
    baseline_body: String,
    max_chars: usize,
    min_retention: f64,
    max_attempts: usize,
    rejected: usize,
}

impl SkillEditProposer {
    /// Create a proposer for `baseline_body` with a character budget and retention floor.
    ///
    /// `min_retention` must be finite. The attempt limit defaults to two.
    pub fn new(
        baseline_body: impl Into<String>,
        max_chars: usize,
        min_retention: f64,
    ) -> Result<Self> {
        if !min_retention.is_finite() {
            return Err(OptimizeError::value(
                "min_retention must be a finite number",
            ));
        }
        Ok(Self {
            baseline_body: baseline_body.into(),
            max_chars,
            min_retention,
            max_attempts: 2,
            rejected: 0,
        })
    }

    /// Set the number of model attempts per component, clamped to at least one.
    pub fn with_max_attempts(mut self, max_attempts: usize) -> Self {
        self.max_attempts = max_attempts.max(1);
        self
    }

    /// Return the baseline skill body.
    pub fn baseline_body(&self) -> &str {
        &self.baseline_body
    }

    /// Return the character budget for a proposed body.
    pub fn max_chars(&self) -> usize {
        self.max_chars
    }

    /// Return the minimum code-span retention fraction.
    pub fn min_retention(&self) -> f64 {
        self.min_retention
    }

    /// Return the attempt limit per component.
    pub fn max_attempts(&self) -> usize {
        self.max_attempts
    }

    /// Return how many proposals were discarded and replaced with the parent.
    pub fn rejected(&self) -> usize {
        self.rejected
    }

    /// Return constraint violations for a proposed skill body.
    ///
    /// An empty list means the proposal is acceptable.
    pub fn problems(&self, text: &str) -> Vec<String> {
        self.problems_against(text, &self.baseline_body)
    }

    /// Return constraint violations for `text`, retaining code spans from `baseline`.
    fn problems_against(&self, text: &str, baseline: &str) -> Vec<String> {
        let mut found = Vec::new();
        if text.trim().is_empty() {
            found.push("the document was empty".to_owned());
        }
        let length = char_count(text);
        let max_chars = self.max_chars;
        if length > max_chars {
            found.push(format!(
                "it was {length} characters, over the {max_chars}-character limit"
            ));
        }
        // Match the line normalization of split_frontmatter on the assembled file.
        let body = normalized_lines(text);
        if has_nested_frontmatter(&body) {
            found.push("remove the nested skill frontmatter; return only the body".to_owned());
        }
        if let Some(failure) = prose_retention_failure(&body, baseline) {
            found.push(failure);
        }
        let (retention, lost) = code_span_retention(text, baseline);
        if retention < self.min_retention {
            let sample = lost.iter().take(8).cloned().collect::<Vec<_>>().join("; ");
            let lost_count = lost.len();
            let kept_percent = retention * 100.0;
            let need_percent = self.min_retention * 100.0;
            found.push(format!(
                "it dropped {lost_count} commands/code snippets from the original skill (kept {kept_percent:.0}%, need {need_percent:.0}%), e.g.: {sample}"
            ));
        }
        found
    }

    /// Ask for one revision of `current`, repairing a rejected draft on later attempts.
    ///
    /// Returns `None` when every attempt violates the limits.
    pub fn propose_component(
        &mut self,
        lm: &ReflectionLm<'_>,
        current: &str,
        dataset: &[Value],
    ) -> Result<Option<String>> {
        let max_chars_text = self.max_chars.to_string();
        let mut proposal = ask(
            lm,
            current,
            dataset,
            PROMPT_TEMPLATE,
            &[("max_chars", max_chars_text.as_str())],
        )?;
        let mut attempt = 0;
        while attempt < self.max_attempts {
            let issues = self.problems_against(&proposal, current);
            if issues.is_empty() {
                return Ok(Some(proposal));
            }
            attempt += 1;
            if attempt >= self.max_attempts {
                break;
            }
            let joined_issues = issues.join("; and ");
            let retry_max_chars = self.max_chars.to_string();
            proposal = ask(
                lm,
                &proposal,
                dataset,
                RETRY_TEMPLATE,
                &[
                    ("issues", joined_issues.as_str()),
                    ("original", current),
                    ("max_chars", retry_max_chars.as_str()),
                ],
            )?;
        }
        Ok(None)
    }

    /// Propose updated instructions for every named component.
    ///
    /// Components whose proposal cannot be repaired keep their parent text and
    /// increment [`SkillEditProposer::rejected`].
    pub fn propose(
        &mut self,
        lm: &ReflectionLm<'_>,
        candidate: &BTreeMap<String, String>,
        reflective_dataset: &BTreeMap<String, Vec<Value>>,
        components_to_update: &[String],
    ) -> Result<BTreeMap<String, String>> {
        let mut updates = BTreeMap::new();
        for name in components_to_update {
            let Some(current) = candidate.get(name) else {
                return Err(OptimizeError::value(format!("unknown component: {name}")));
            };
            let empty: Vec<Value> = Vec::new();
            let dataset = reflective_dataset.get(name).unwrap_or(&empty);
            let proposal = if let Some(text) = self.propose_component(lm, current, dataset)? {
                text
            } else {
                self.rejected = self.rejected.saturating_add(1);
                current.clone()
            };
            updates.insert(name.clone(), proposal);
        }
        Ok(updates)
    }
}

/// Joins lines and trims the result, matching `split_frontmatter`'s handling
/// of the assembled skill file (a trailing newline is not part of the body).
fn normalized_lines(text: &str) -> String {
    split_lines(text).join("\n").trim().to_owned()
}

/// Reports whether `body` opens with a second skill frontmatter block.
///
/// Only a nested block declaring `name` or `description` counts; an unrelated
/// frontmatter-shaped header stays part of the body.
fn has_nested_frontmatter(body: &str) -> bool {
    let (nested, _) = split_frontmatter(body);
    if nested.is_empty() {
        return false;
    }
    let meta = parse_frontmatter(&nested);
    meta.get("name").is_some() || meta.get("description").is_some()
}

/// Returns the first prose-retention violation between a body and its baseline.
///
/// Prominent warning lines must survive verbatim after whitespace collapse and
/// the body may not shrink below half of the baseline. An empty body is
/// reported as empty by the caller, not as a prose loss.
fn prose_retention_failure(body: &str, baseline: &str) -> Option<String> {
    let original = split_frontmatter(baseline.trim()).1;
    let text = split_frontmatter(body).1;
    if text.trim().is_empty() {
        return None;
    }
    let flat_body = collapse_whitespace(&text);
    for line in split_lines(&original) {
        if is_warning_line(line) && !flat_body.contains(collapse_whitespace(line).as_str()) {
            return Some("Removed or modified warning line".to_owned());
        }
    }
    if char_count(&text) * 2 < char_count(&original) {
        return Some("Removed over half of the original body".to_owned());
    }
    None
}

/// Reports whether a line opens with a prominent warning keyword.
fn is_warning_line(line: &str) -> bool {
    const KEYWORDS: [&str; 5] = ["warning", "important", "caution", "incident", "never"];
    let stripped = line.trim_start_matches(|character: char| {
        matches!(character, ' ' | '>' | '*' | '#' | '_' | '!' | '-')
    });
    KEYWORDS
        .into_iter()
        .any(|keyword| starts_with_keyword(stripped, keyword))
}

/// Reports whether `text` starts with `keyword` as a whole word.
fn starts_with_keyword(text: &str, keyword: &str) -> bool {
    let mut characters = text.chars();
    for expected in keyword.chars() {
        let matched = characters
            .next()
            .is_some_and(|actual| actual.eq_ignore_ascii_case(&expected));
        if !matched {
            return false;
        }
    }
    !characters.next().is_some_and(is_word_char)
}

/// Reports whether a character continues a word for boundary purposes.
fn is_word_char(character: char) -> bool {
    character.is_alphanumeric() || character == '_'
}

/// Render a prompt, ask the reflection model, and extract the revised skill.
fn ask(
    lm: &ReflectionLm<'_>,
    doc: &str,
    dataset: &[Value],
    template: &str,
    values: &[(&str, &str)],
) -> Result<String> {
    let prompt = render_prompt_with_values(template, doc, dataset, values);
    let output = lm.complete_text(&prompt)?;
    Ok(extract_skill(&output))
}

/// Render a proposal prompt from a template, current document, and feedback records.
///
/// `{cur_chars}` is replaced with the character count of
/// `current_instruction_doc`, `<curr_param>` is replaced with
/// `current_instruction_doc`, and `<side_info>` is replaced with each feedback
/// record rendered as pretty JSON and joined by newlines. Substitution is a
/// single pass: inserted text is never rescanned.
pub fn render_prompt(
    template: &str,
    current_instruction_doc: &str,
    dataset_with_feedback: &[Value],
) -> String {
    render_prompt_with_values(
        template,
        current_instruction_doc,
        dataset_with_feedback,
        &[],
    )
}

/// Renders a prompt template with `{name}` values and literal tags in one pass.
fn render_prompt_with_values(
    template: &str,
    current_instruction_doc: &str,
    dataset_with_feedback: &[Value],
    values: &[(&str, &str)],
) -> String {
    let feedback = dataset_with_feedback
        .iter()
        .map(render_feedback)
        .collect::<Vec<_>>()
        .join("\n");
    let current_chars = char_count(current_instruction_doc).to_string();
    let mut replacements = Vec::with_capacity(values.len() + 1);
    replacements.push(("cur_chars", current_chars.as_str()));
    replacements.extend_from_slice(values);
    render_single_pass(
        template,
        &[
            ("<curr_param>", current_instruction_doc),
            ("<side_info>", feedback.as_str()),
        ],
        &replacements,
    )
}

/// Replaces `{name}` placeholders and literal tags in `template` in one pass.
///
/// `tags` are matched literally and `{name}` placeholders are looked up in
/// `values`. Inserted text is appended verbatim and never rescanned, so
/// placeholder-like content inside an original document or issue list keeps
/// its literal form.
fn render_single_pass(template: &str, tags: &[(&str, &str)], values: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(index) = rest.find(['<', '{']) {
        out.push_str(&rest[..index]);
        let tail = &rest[index..];
        if let Some((tag, value)) = tags.iter().find(|(tag, _)| tail.starts_with(*tag)).copied() {
            out.push_str(value);
            rest = &tail[tag.len()..];
        } else if let Some(after_open) = tail.strip_prefix('{') {
            let replacement = after_open.find('}').and_then(|close| {
                let key = &after_open[..close];
                values
                    .iter()
                    .find(|(name, _)| *name == key)
                    .copied()
                    .map(|(_, value)| (close, value))
            });
            if let Some((close, value)) = replacement {
                out.push_str(value);
                rest = &after_open[close + 1..];
                continue;
            }
            out.push('{');
            rest = after_open;
        } else {
            out.push('<');
            rest = &tail[1..];
        }
    }
    out.push_str(rest);
    out
}

/// Renders one feedback record as pretty JSON.
fn render_feedback(value: &Value) -> String {
    serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string())
}

/// Render a template by replacing `{name}` placeholders from `values` in one pass.
///
/// Inserted values are never rescanned for placeholders.
pub fn format_template(template: &str, values: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        let Some(relative_close) = rest[open + 1..].find('}') else {
            break;
        };
        let close = open + 1 + relative_close;
        let key = &rest[open + 1..close];
        if let Some((_, value)) = values.iter().find(|(name, _)| *name == key) {
            out.push_str(&rest[..open]);
            out.push_str(value);
            rest = &rest[close + 1..];
        } else {
            out.push_str(&rest[..=open]);
            rest = &rest[open + 1..];
        }
    }
    out.push_str(rest);
    out
}

/// Extract the revised skill body from raw model output.
///
/// Prefers the first `<skill>...</skill>` block and falls back to fenced block
/// extraction, or the trimmed output when neither form is present.
pub fn extract_skill(lm_out: &str) -> String {
    if let Some(pattern) = skill_tags()
        && let Some(found) = pattern
            .captures(lm_out)
            .and_then(|captures| captures.get(1))
    {
        return found.as_str().trim().to_owned();
    }
    output_extractor(lm_out)
}

/// Extract the revised instruction from a triple-backtick block.
///
/// Returns the trimmed input when fewer than two fences are present.
pub fn output_extractor(lm_out: &str) -> String {
    let mut fences = lm_out.match_indices("```");
    let Some((start, _)) = fences.next() else {
        return lm_out.trim().to_owned();
    };
    let Some((end, _)) = fences.last() else {
        return lm_out.trim().to_owned();
    };
    if end <= start {
        return lm_out.trim().to_owned();
    }
    strip_fence_language(&lm_out[start + 3..end])
        .trim()
        .to_owned()
}

/// Drops a leading language tag line from fenced block content.
fn strip_fence_language(inner: &str) -> &str {
    let Some(newline) = inner.find('\n') else {
        return inner;
    };
    let first = inner[..newline].trim();
    if first.is_empty() {
        return &inner[newline + 1..];
    }
    let starts_with_letter = first
        .chars()
        .next()
        .is_some_and(|character| character.is_ascii_alphabetic());
    let is_language_tag = first.len() < 20
        && starts_with_letter
        && first.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '_' | '-' | '+' | '.')
        });
    if is_language_tag {
        &inner[newline + 1..]
    } else {
        inner
    }
}

/// Returns the compiled skill-tag pattern.
fn skill_tags() -> Option<&'static Regex> {
    SKILL_TAGS
        .get_or_init(|| Regex::new(r"(?s)<skill>\s*(.*?)\s*</skill>").ok())
        .as_ref()
}
