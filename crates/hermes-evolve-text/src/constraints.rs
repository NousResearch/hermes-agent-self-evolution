//! Hard limits applied to candidate text before it can be accepted.
//!
//! Every check in this module is pure: it inspects strings and returns a
//! [`ConstraintResult`]. Size and growth budgets are measured in characters,
//! matching the reference implementation's length semantics.
//!
//! The checks mirror the reference validators one-for-one, including their
//! message text, so verdicts and reports stay comparable across both
//! implementations.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use crate::frontmatter::{
    collapse_whitespace, frontmatter_field_text, parse_frontmatter_strict, split_frontmatter,
    split_lines,
};

/// Identifier of the size budget check.
const SIZE_LIMIT: &str = "size_limit";
/// Identifier of the growth budget check.
const GROWTH_LIMIT: &str = "growth_limit";
/// Identifier of the content retention check.
const CONTENT_RETENTION: &str = "content_retention";
/// Identifier of the non-empty check.
const NON_EMPTY: &str = "non_empty";
/// Identifier of the structural skill check.
const SKILL_STRUCTURE: &str = "skill_structure";
/// Minimum length of a span that counts as concrete content.
const MIN_SPAN_CHARS: usize = 3;
/// Maximum number of lost spans reported in details.
const MAX_REPORTED_SPANS: usize = 20;

/// Limits applied when validating an artifact.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstraintLimits {
    /// Maximum size in characters of a skill document.
    pub max_skill_size: usize,
    /// Maximum size in characters of a tool description.
    pub max_tool_desc_size: usize,
    /// Maximum size in characters of a parameter description.
    pub max_param_desc_size: usize,
    /// Maximum growth over a baseline, as a fraction of its size.
    pub max_prompt_growth: f64,
    /// Minimum share of a baseline's code spans that must be retained.
    pub min_content_retention: f64,
}

impl Default for ConstraintLimits {
    fn default() -> Self {
        Self {
            max_skill_size: 15_000,
            max_tool_desc_size: 500,
            max_param_desc_size: 200,
            max_prompt_growth: 0.2,
            min_content_retention: 0.8,
        }
    }
}

/// Kind of artifact a constraint set applies to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArtifactType {
    /// A complete skill document: frontmatter plus a Markdown body.
    Skill,
    /// The description text of a tool.
    ToolDescription,
    /// The description text of a single tool parameter.
    ParamDescription,
    /// Any other text artifact; the skill budget applies.
    Other,
}

/// Outcome of a single constraint check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConstraintResult {
    /// Whether the artifact satisfied the constraint.
    pub passed: bool,
    /// Stable identifier of the constraint that ran.
    pub constraint_name: &'static str,
    /// Human-readable explanation of the outcome.
    pub message: String,
    /// Optional extra detail, such as the spans that went missing.
    pub details: Option<String>,
}

impl ConstraintResult {
    /// Records a passing verdict.
    pub fn pass(constraint_name: &'static str, message: impl Into<String>) -> Self {
        Self {
            passed: true,
            constraint_name,
            message: message.into(),
            details: None,
        }
    }

    /// Records a failing verdict.
    pub fn fail(constraint_name: &'static str, message: impl Into<String>) -> Self {
        Self {
            passed: false,
            constraint_name,
            message: message.into(),
            details: None,
        }
    }

    /// Attaches details to a verdict.
    pub fn with_details(mut self, details: impl Into<String>) -> Self {
        self.details = Some(details.into());
        self
    }
}

/// Applies every constraint that is relevant to a kind of artifact.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ConstraintValidator {
    /// Limits applied by this validator.
    pub limits: ConstraintLimits,
}

impl ConstraintValidator {
    /// Builds a validator with the given limits.
    pub fn new(limits: ConstraintLimits) -> Self {
        Self { limits }
    }

    /// Runs every constraint that applies to `artifact_type`, in reference
    /// order: size, growth and content retention (when a baseline is
    /// supplied), non-empty including invisible-Unicode rejection, then skill
    /// structure.
    ///
    /// A baseline is only considered when it is non-empty.
    pub fn validate_all(
        &self,
        artifact_text: &str,
        artifact_type: ArtifactType,
        baseline_text: Option<&str>,
    ) -> Vec<ConstraintResult> {
        let mut results = vec![check_size(artifact_text, artifact_type, &self.limits)];
        if let Some(baseline) = baseline_text.filter(|text| !text.is_empty()) {
            results.push(check_growth(artifact_text, baseline, &self.limits));
            if artifact_type == ArtifactType::Skill {
                results.push(check_content_retention(
                    artifact_text,
                    baseline,
                    &self.limits,
                ));
            }
        }
        let non_empty = check_non_empty(artifact_text);
        if non_empty.passed {
            results.push(check_invisible_unicode(artifact_text));
        } else {
            results.push(non_empty);
        }
        if artifact_type == ArtifactType::Skill {
            results.push(check_skill_structure(artifact_text));
        }
        results
    }

    /// Validates a tool description: its size budget plus the non-empty check.
    pub fn check_tool_description(&self, text: &str) -> Vec<ConstraintResult> {
        self.validate_all(text, ArtifactType::ToolDescription, None)
    }

    /// Validates a parameter description: its size budget plus the non-empty
    /// check.
    pub fn check_param_description(&self, text: &str) -> Vec<ConstraintResult> {
        self.validate_all(text, ArtifactType::ParamDescription, None)
    }
}

/// Runs the full skill constraint set for an artifact and its baseline.
pub fn check_skill_constraints(
    artifact_text: &str,
    baseline_text: &str,
    limits: &ConstraintLimits,
) -> Vec<ConstraintResult> {
    ConstraintValidator::new(*limits).validate_all(
        artifact_text,
        ArtifactType::Skill,
        Some(baseline_text),
    )
}

/// Counts characters (Unicode scalar values) the way the reference
/// implementation measures text length.
pub fn char_count(text: &str) -> usize {
    text.chars().count()
}

/// Checks that `text` fits the size budget of `artifact_type`.
pub fn check_size(
    text: &str,
    artifact_type: ArtifactType,
    limits: &ConstraintLimits,
) -> ConstraintResult {
    let size = char_count(text);
    let limit = match artifact_type {
        ArtifactType::Skill | ArtifactType::Other => limits.max_skill_size,
        ArtifactType::ToolDescription => limits.max_tool_desc_size,
        ArtifactType::ParamDescription => limits.max_param_desc_size,
    };
    if size <= limit {
        return ConstraintResult::pass(SIZE_LIMIT, format!("Size OK: {size}/{limit} chars"));
    }
    ConstraintResult::fail(
        SIZE_LIMIT,
        format!(
            "Size exceeded: {size}/{limit} chars ({} over)",
            size - limit
        ),
    )
}

/// Checks that `text` did not grow too far beyond `baseline`.
///
/// Growth is measured against the baseline's character count, with a floor of
/// one character so an empty baseline still yields a finite ratio.
pub fn check_growth(text: &str, baseline: &str, limits: &ConstraintLimits) -> ConstraintResult {
    let growth = growth_ratio(text, baseline);
    let maximum = limits.max_prompt_growth;
    if growth <= maximum {
        return ConstraintResult::pass(
            GROWTH_LIMIT,
            format!(
                "Growth OK: {} (max {})",
                percent_signed(growth),
                percent_signed(maximum)
            ),
        );
    }
    ConstraintResult::fail(
        GROWTH_LIMIT,
        format!(
            "Growth exceeded: {} (max {})",
            percent_signed(growth),
            percent_signed(maximum)
        ),
    )
}

/// Reports whether a character is YAML whitespace, including Python's
/// control-space characters.
fn is_yaml_ws(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{001C}'..='\u{001F}')
}

/// Trims whitespace matching Python's `str.strip()` (including U+001C..=U+001F).
fn trim_py(text: &str) -> &str {
    text.trim_matches(is_yaml_ws)
}

/// Returns true when a YAML frontmatter scalar is falsey in YAML 1.1 (PyYAML).
fn is_yaml11_false_scalar(raw: &str) -> bool {
    let trimmed = trim_py(raw);
    matches!(
        trimmed,
        "no" | "No" | "NO" | "off" | "Off" | "OFF" | "n" | "N" | "false" | "False" | "FALSE"
    )
}

/// Strips an unquoted YAML `# comment` from a scalar line tail.
fn strip_yaml_comment(raw: &str) -> &str {
    let mut prev_ws = true;
    for (idx, ch) in raw.char_indices() {
        if ch == '#' && prev_ws {
            return &raw[..idx];
        }
        prev_ws = ch.is_whitespace() || matches!(ch, '\u{001C}'..='\u{001F}');
    }
    raw
}

/// Reports whether a trimmed value starts with a quote character.
fn starts_with_quote(text: &str) -> bool {
    text.starts_with('\'') || text.starts_with('"')
}

/// Parses `key: rest` from the start of one block or flow mapping entry.
///
/// The returned key keeps any surrounding quotes so callers can decode
/// escaped characters before comparing it.
fn parse_mapping_entry(content: &str) -> Option<(&str, &str)> {
    let content = content.trim_start_matches(is_yaml_ws);
    if let Some(rest) = content.strip_prefix('"') {
        let (key, tail) = split_double_quoted(rest)?;
        return split_mapping_colon(&content[..key.len() + 2], tail);
    }
    if let Some(rest) = content.strip_prefix('\'') {
        let (key, tail) = split_single_quoted(rest)?;
        return split_mapping_colon(&content[..key.len() + 2], tail);
    }
    let (key, tail) = content.split_once(':')?;
    let key = key.trim_end_matches(is_yaml_ws);
    if key.is_empty() {
        return None;
    }
    Some((key, tail))
}

/// Splits the tail after a quoted key at its `:`, skipping separation spaces.
fn split_mapping_colon<'a>(key: &'a str, tail: &'a str) -> Option<(&'a str, &'a str)> {
    let tail = tail.trim_start_matches(is_yaml_ws);
    let rest = tail.strip_prefix(':')?;
    Some((key, rest))
}

/// Splits a double-quoted scalar body from its closing quote.
fn split_double_quoted(text: &str) -> Option<(&str, &str)> {
    let mut escaped = false;
    for (index, character) in text.char_indices() {
        if escaped {
            escaped = false;
        } else if character == '\\' {
            escaped = true;
        } else if character == '"' {
            return Some((&text[..index], &text[index + 1..]));
        }
    }
    None
}

/// Splits a single-quoted scalar body from its closing quote.
fn split_single_quoted(text: &str) -> Option<(&str, &str)> {
    let bytes = text.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'\'' {
            if bytes.get(index + 1) == Some(&b'\'') {
                index += 2;
                continue;
            }
            return Some((&text[..index], &text[index + 1..]));
        }
        index += 1;
    }
    None
}

/// Reports whether a raw mapping key matches `expected` after YAML decoding.
///
/// Plain keys compare directly, single-quoted keys unescape doubled quotes,
/// and double-quoted keys are decoded by the YAML parser, bounded in length
/// so a hostile key cannot exercise unbounded parsing work. Keys that cannot
/// be decoded fail closed to `false`.
fn raw_key_matches(raw_key: &str, expected: &str) -> bool {
    let raw_key = raw_key.trim();
    if raw_key == expected {
        return true;
    }
    if let Some(body) = raw_key
        .strip_prefix('\'')
        .and_then(|rest| rest.strip_suffix('\''))
    {
        return body.replace("''", "'") == expected;
    }
    if raw_key.len() <= 256
        && raw_key.len() >= 2
        && raw_key.starts_with('"')
        && raw_key.ends_with('"')
    {
        return serde_yaml_ng::from_str::<String>(raw_key).is_ok_and(|decoded| decoded == expected);
    }
    false
}

/// Reports whether a block mapping value starts on an indented continuation
/// line with a quote or block-scalar indicator.
fn continuation_value_is_explicit(lines: &[&str], key_index: usize, key_indent: usize) -> bool {
    for line in lines.iter().skip(key_index + 1) {
        let trimmed = trim_py(line);
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if leading_spaces(line) <= key_indent {
            return false;
        }
        let content = trim_py(strip_yaml_comment(trimmed));
        if content.is_empty() {
            continue;
        }
        return starts_with_quote(content) || content.starts_with('|') || content.starts_with('>');
    }
    false
}

/// Finds the first byte that is neither whitespace nor a full-line comment.
fn first_significant_offset(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'#' => {
                while index < bytes.len() && !matches!(bytes[index], b'\n' | b'\r') {
                    index += 1;
                }
            }
            byte if byte.is_ascii_whitespace() => index += 1,
            _ => return Some(index),
        }
    }
    None
}

/// Removes YAML comments outside quoted scalars while keeping line breaks.
fn strip_yaml_comments_outside_quotes(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut prev_ws = true;
    let mut in_comment = false;
    while let Some(character) = chars.next() {
        if in_comment {
            if character == '\n' || character == '\r' {
                in_comment = false;
                output.push(character);
                prev_ws = true;
            }
            continue;
        }
        if in_single {
            output.push(character);
            if character == '\'' {
                if chars.peek() == Some(&'\'') {
                    output.push('\'');
                    chars.next();
                } else {
                    in_single = false;
                }
            }
            prev_ws = false;
            continue;
        }
        if in_double {
            output.push(character);
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_double = false;
            }
            prev_ws = false;
            continue;
        }
        match character {
            '#' if prev_ws => {
                in_comment = true;
            }
            '\'' => {
                in_single = true;
                output.push(character);
                prev_ws = false;
            }
            '"' => {
                in_double = true;
                output.push(character);
                prev_ws = false;
            }
            _ => {
                output.push(character);
                prev_ws = is_yaml_ws(character);
            }
        }
    }
    output
}

/// Checks one top-level flow mapping entry for an explicitly quoted value.
///
/// Returns `false` when a matching entry has an unquoted value or cannot be
/// parsed; unrelated entries are skipped.
fn check_flow_entry(entry: &str, key: &str, matched: &mut bool) -> bool {
    let cleaned = strip_yaml_comments_outside_quotes(entry);
    if trim_py(&cleaned).is_empty() {
        return true;
    }
    let Some((parsed_key, rest)) = parse_mapping_entry(&cleaned) else {
        return false;
    };
    if !raw_key_matches(parsed_key, key) {
        return true;
    }
    *matched = true;
    let value = trim_py(rest);
    starts_with_quote(value) || value.starts_with('|') || value.starts_with('>')
}

/// Advances past a quoted scalar beginning at `start`.
fn skip_quoted_scalar(bytes: &[u8], start: usize, quote: u8) -> usize {
    let mut index = start + 1;
    while index < bytes.len() {
        if quote == b'"' && bytes[index] == b'\\' {
            index += 2;
        } else if bytes[index] == quote {
            if quote == b'\'' && bytes.get(index + 1) == Some(&b'\'') {
                index += 2;
            } else {
                return index + 1;
            }
        } else {
            index += 1;
        }
    }
    bytes.len()
}

/// Reports whether every top-level flow mapping entry for `key` has an
/// explicitly quoted value.
fn flow_mapping_value_is_explicit(frontmatter: &str, key: &str) -> bool {
    let Some(start) = first_significant_offset(frontmatter) else {
        return false;
    };
    let bytes = frontmatter.as_bytes();
    if bytes.get(start) != Some(&b'{') {
        return false;
    }
    let mut index = start + 1;
    let mut entry_start = index;
    let mut brace_depth = 1_usize;
    let mut bracket_depth = 0_usize;
    let mut prev_ws = true;
    let mut prev_delim = true;
    let mut matched = false;
    while index < bytes.len() {
        let byte = bytes[index];
        match byte {
            b'#' if prev_ws => {
                while index < bytes.len() && !matches!(bytes[index], b'\n' | b'\r') {
                    index += 1;
                }
                continue;
            }
            b'\'' | b'"' if prev_delim => {
                index = skip_quoted_scalar(bytes, index, byte);
                prev_delim = false;
                prev_ws = false;
                continue;
            }
            b'{' => {
                brace_depth += 1;
                prev_delim = true;
                prev_ws = false;
            }
            b'}' => {
                brace_depth = brace_depth.saturating_sub(1);
                if brace_depth == 0 {
                    if !check_flow_entry(&frontmatter[entry_start..index], key, &mut matched) {
                        return false;
                    }
                    return matched;
                }
                prev_delim = true;
                prev_ws = false;
            }
            b'[' => {
                bracket_depth += 1;
                prev_delim = true;
                prev_ws = false;
            }
            b']' => {
                bracket_depth = bracket_depth.saturating_sub(1);
                prev_delim = true;
                prev_ws = false;
            }
            b',' if brace_depth == 1 && bracket_depth == 0 => {
                if !check_flow_entry(&frontmatter[entry_start..index], key, &mut matched) {
                    return false;
                }
                entry_start = index + 1;
                prev_delim = true;
                prev_ws = true;
            }
            _ => {
                prev_ws = byte.is_ascii_whitespace();
                prev_delim = matches!(
                    byte,
                    b' ' | b'\t' | b'\r' | b'\n' | b':' | b',' | b'[' | b']' | b'{' | b'}'
                );
            }
        }
        index += 1;
    }
    false
}

/// Reports whether every raw top-level block mapping entry for `key` has an
/// explicitly quoted or block-scalar value.
fn block_mapping_value_is_explicit(frontmatter: &str, key: &str) -> bool {
    let lines = split_lines(frontmatter);
    let mut matched = false;
    for (index, line) in lines.iter().enumerate() {
        if leading_spaces(line) != 0 {
            continue;
        }
        let content = trim_py(line);
        if content.is_empty() || content.starts_with('#') {
            continue;
        }
        let Some((parsed_key, rest)) = parse_mapping_entry(content) else {
            continue;
        };
        if !raw_key_matches(parsed_key, key) {
            continue;
        }
        matched = true;
        let raw_value = trim_py(rest);
        if starts_with_quote(raw_value) || raw_value.starts_with('|') || raw_value.starts_with('>')
        {
            continue;
        }
        let value = if raw_value.starts_with('#') {
            ""
        } else {
            trim_py(strip_yaml_comment(raw_value))
        };
        if value.is_empty() && continuation_value_is_explicit(&lines, index, 0) {
            continue;
        }
        return false;
    }
    matched
}

/// Reports whether the raw top-level mapping entry for `key` unambiguously has
/// a single-quoted, double-quoted, or block-scalar value.
fn key_value_is_explicitly_quoted_or_block(frontmatter: &str, key: &str) -> bool {
    let Some(start) = first_significant_offset(frontmatter) else {
        return false;
    };
    if frontmatter.as_bytes().get(start) == Some(&b'{') {
        return flow_mapping_value_is_explicit(frontmatter, key);
    }
    block_mapping_value_is_explicit(frontmatter, key)
}

/// Reports whether `key` parsed to a YAML 1.1 falsey scalar that was not
/// written as an explicitly quoted or block-scalar value.
fn field_is_unquoted_yaml11_false(frontmatter: &str, meta: &Value, key: &str) -> bool {
    let Some(Value::String(value)) = meta.get(key) else {
        return false;
    };
    if !is_yaml11_false_scalar(value) {
        return false;
    }
    !key_value_is_explicitly_quoted_or_block(frontmatter, key)
}

/// Checks that a skill document is non-empty after trimming.
pub fn check_non_empty(text: &str) -> ConstraintResult {
    if trim_py(text).is_empty() {
        return ConstraintResult::fail(NON_EMPTY, "Artifact is empty");
    }
    ConstraintResult::pass(NON_EMPTY, "Artifact is non-empty")
}

/// Checks for invisible Unicode formatting controls in the non-empty result.
///
/// The text is scanned as written, and YAML frontmatter is parsed so its
/// decoded keys and string values are scanned too: a double-quoted escape is
/// printable in the source yet decodes to a control.
fn check_invisible_unicode(text: &str) -> ConstraintResult {
    if text.chars().any(is_invisible_unicode_control)
        || decoded_frontmatter_has_invisible_unicode(text)
    {
        return ConstraintResult::fail(
            NON_EMPTY,
            "Artifact contains invisible Unicode Tag or bidirectional formatting controls",
        );
    }
    ConstraintResult::pass(NON_EMPTY, "Artifact is non-empty")
}

/// Reports whether a character is an invisible Unicode formatting control.
///
/// Every character with the Unicode `Bidi_Control` property is rejected: the
/// Arabic letter mark, the left-to-right and right-to-left marks, the
/// directional embeddings, overrides, and pop, and the four directional
/// isolates. Every Unicode Tag character is rejected as well.
fn is_invisible_unicode_control(character: char) -> bool {
    matches!(
        character,
        '\u{061C}'
            | '\u{200E}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}'
            | '\u{E0000}'..='\u{E007F}'
    )
}

/// Reports whether the YAML frontmatter of `text` decodes to an invisible
/// Unicode formatting control in any mapping key or string value, at any
/// nesting depth.
///
/// Frontmatter that is absent or does not parse to a mapping has nothing to
/// scan; its text was already scanned as written.
fn decoded_frontmatter_has_invisible_unicode(text: &str) -> bool {
    let (frontmatter, _) = split_frontmatter(text);
    !frontmatter.is_empty()
        && parse_frontmatter_strict(&frontmatter)
            .is_ok_and(|value| decoded_value_has_invisible_unicode(&value))
}

/// Reports whether a decoded frontmatter value, or any key or string inside
/// it, carries an invisible Unicode formatting control.
fn decoded_value_has_invisible_unicode(value: &Value) -> bool {
    match value {
        Value::String(text) => text.chars().any(is_invisible_unicode_control),
        Value::Array(items) => items.iter().any(decoded_value_has_invisible_unicode),
        Value::Object(entries) => entries.iter().any(|(key, child)| {
            key.chars().any(is_invisible_unicode_control)
                || decoded_value_has_invisible_unicode(child)
        }),
        Value::Null | Value::Bool(_) | Value::Number(_) => false,
    }
}

fn rule_is_space(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{001c}'..='\u{001f}')
}

fn rule_trim_end(text: &str) -> &str {
    text.trim_end_matches(rule_is_space)
}

fn rule_char(text: &str, index: usize) -> Option<char> {
    text.get(index..)?.chars().next()
}

fn rule_skip_space(text: &str, start: usize) -> usize {
    let mut index = start;
    while let Some(character) = rule_char(text, index) {
        if !rule_is_space(character) {
            break;
        }
        index += character.len_utf8();
    }
    index
}

fn rule_is_decimal_digit(character: char) -> bool {
    matches!(
        character,
        '\u{0030}'..='\u{0039}'
            | '\u{0660}'..='\u{0669}'
            | '\u{06F0}'..='\u{06F9}'
            | '\u{07C0}'..='\u{07C9}'
            | '\u{0966}'..='\u{096F}'
            | '\u{09E6}'..='\u{09EF}'
            | '\u{0A66}'..='\u{0A6F}'
            | '\u{0AE6}'..='\u{0AEF}'
            | '\u{0B66}'..='\u{0B6F}'
            | '\u{0BE6}'..='\u{0BEF}'
            | '\u{0C66}'..='\u{0C6F}'
            | '\u{0CE6}'..='\u{0CEF}'
            | '\u{0D66}'..='\u{0D6F}'
            | '\u{0DE6}'..='\u{0DEF}'
            | '\u{0E50}'..='\u{0E59}'
            | '\u{0ED0}'..='\u{0ED9}'
            | '\u{0F20}'..='\u{0F29}'
            | '\u{1040}'..='\u{1049}'
            | '\u{1090}'..='\u{1099}'
            | '\u{17E0}'..='\u{17E9}'
            | '\u{1810}'..='\u{1819}'
            | '\u{1946}'..='\u{194F}'
            | '\u{19D0}'..='\u{19D9}'
            | '\u{1A80}'..='\u{1A89}'
            | '\u{1A90}'..='\u{1A99}'
            | '\u{1B50}'..='\u{1B59}'
            | '\u{1BB0}'..='\u{1BB9}'
            | '\u{1C40}'..='\u{1C49}'
            | '\u{1C50}'..='\u{1C59}'
            | '\u{A620}'..='\u{A629}'
            | '\u{A8D0}'..='\u{A8D9}'
            | '\u{A900}'..='\u{A909}'
            | '\u{A9D0}'..='\u{A9D9}'
            | '\u{A9F0}'..='\u{A9F9}'
            | '\u{AA50}'..='\u{AA59}'
            | '\u{ABF0}'..='\u{ABF9}'
            | '\u{FF10}'..='\u{FF19}'
            | '\u{104A0}'..='\u{104A9}'
            | '\u{10D30}'..='\u{10D39}'
            | '\u{10D40}'..='\u{10D49}'
            | '\u{11066}'..='\u{1106F}'
            | '\u{110F0}'..='\u{110F9}'
            | '\u{11136}'..='\u{1113F}'
            | '\u{111D0}'..='\u{111D9}'
            | '\u{112F0}'..='\u{112F9}'
            | '\u{11450}'..='\u{11459}'
            | '\u{114D0}'..='\u{114D9}'
            | '\u{11650}'..='\u{11659}'
            | '\u{116C0}'..='\u{116C9}'
            | '\u{116D0}'..='\u{116E3}'
            | '\u{11730}'..='\u{11739}'
            | '\u{118E0}'..='\u{118E9}'
            | '\u{11950}'..='\u{11959}'
            | '\u{11BF0}'..='\u{11BF9}'
            | '\u{11C50}'..='\u{11C59}'
            | '\u{11D50}'..='\u{11D59}'
            | '\u{11DA0}'..='\u{11DA9}'
            | '\u{11F50}'..='\u{11F59}'
            | '\u{16130}'..='\u{16139}'
            | '\u{16A60}'..='\u{16A69}'
            | '\u{16AC0}'..='\u{16AC9}'
            | '\u{16B50}'..='\u{16B59}'
            | '\u{16D70}'..='\u{16D79}'
            | '\u{1CCF0}'..='\u{1CCF9}'
            | '\u{1D7CE}'..='\u{1D7FF}'
            | '\u{1E140}'..='\u{1E149}'
            | '\u{1E2F0}'..='\u{1E2F9}'
            | '\u{1E4F0}'..='\u{1E4F9}'
            | '\u{1E5F1}'..='\u{1E5FA}'
            | '\u{1E950}'..='\u{1E959}'
            | '\u{1FBF0}'..='\u{1FBF9}'
    )
}

fn rule_block_mark(line: &str) -> Option<(usize, bool)> {
    let start = rule_skip_space(line, 0);
    let mut index = start;
    let mut hashes = 0_usize;
    while rule_char(line, index) == Some('#') {
        index += 1;
        hashes += 1;
    }
    if (1..=6).contains(&hashes) {
        let after = rule_skip_space(line, index);
        return (after > index).then_some((after, true));
    }
    if let Some(character) = rule_char(line, index)
        && matches!(character, '-' | '*' | '+')
    {
        let after = index + character.len_utf8();
        let end = rule_skip_space(line, after);
        return (end > after).then_some((end, false));
    }
    let mut cursor = index;
    while rule_char(line, cursor).is_some_and(rule_is_decimal_digit) {
        cursor += rule_char(line, cursor).map_or(1, char::len_utf8);
    }
    if cursor > index
        && let Some(punctuation) = rule_char(line, cursor)
        && matches!(punctuation, '.' | ')')
    {
        let after = cursor + punctuation.len_utf8();
        let end = rule_skip_space(line, after);
        return (end > after).then_some((end, false));
    }
    None
}

fn rule_match_fence(line: &str) -> Option<(String, &str, usize)> {
    let mut index = rule_skip_space(line, 0);
    loop {
        let character = rule_char(line, index)?;
        if matches!(character, '>' | '-' | '*' | '+') {
            let after = index + character.len_utf8();
            let end = rule_skip_space(line, after);
            if end == after {
                break;
            }
            index = end;
            continue;
        }
        if rule_is_decimal_digit(character) {
            let mut cursor = index;
            while rule_char(line, cursor).is_some_and(rule_is_decimal_digit) {
                cursor += rule_char(line, cursor).map_or(1, char::len_utf8);
            }
            let Some(punctuation) = rule_char(line, cursor) else {
                break;
            };
            if !matches!(punctuation, '.' | ')') {
                break;
            }
            let after = cursor + punctuation.len_utf8();
            let end = rule_skip_space(line, after);
            if end == after {
                break;
            }
            index = end;
            continue;
        }
        break;
    }
    let marker = rule_char(line, index)?;
    if !matches!(marker, '`' | '~') {
        return None;
    }
    let mut end = index;
    while rule_char(line, end) == Some(marker) {
        end += marker.len_utf8();
    }
    if end.saturating_sub(index) < 3 {
        return None;
    }
    if marker == '`' && line.get(end..)?.contains('`') {
        return None;
    }
    Some((line.get(index..end)?.to_owned(), line.get(end..)?, end))
}

fn rule_match_quote(line: &str) -> Option<(usize, usize)> {
    let mut index = rule_skip_space(line, 0);
    let mut depth = 0_usize;
    while rule_char(line, index) == Some('>') {
        index += 1;
        depth += 1;
        if rule_char(line, index).is_some_and(rule_is_space) {
            index += rule_char(line, index).map_or(0, char::len_utf8);
        }
    }
    (depth > 0).then_some((index, depth))
}

fn rule_numeric_comparison(line: &str) -> bool {
    let start = rule_skip_space(line, 0);
    if start == 0 {
        return false;
    }
    if line.get(start..).is_none_or(|rest| !rest.starts_with('>')) {
        return false;
    }
    let mut cursor = start.saturating_add(1);
    if rule_char(line, cursor) == Some('=') {
        cursor = cursor.saturating_add(1);
    }
    let after = rule_skip_space(line, cursor);
    rule_char(line, after).is_some_and(rule_is_decimal_digit)
}

fn rule_horizontal_rule(line: &str) -> bool {
    let trimmed = trim_py(line);
    let mut characters = trimmed.chars();
    let Some(marker) = characters.next() else {
        return false;
    };
    if !matches!(marker, '-' | '*' | '_') {
        return false;
    }
    let mut count = 1_usize;
    for character in characters {
        if character == marker {
            count += 1;
        } else if !rule_is_space(character) {
            return false;
        }
    }
    count >= 3
}

fn rule_sentence_span(text: &str, from: usize) -> Option<(usize, usize)> {
    let source = text.get(from..)?;
    for (offset, character) in source.char_indices() {
        if !matches!(character, '.' | '!' | '?') {
            continue;
        }
        let start = from + offset;
        let mut end = start + character.len_utf8();
        while let Some(closer) = rule_char(text, end) {
            if !matches!(closer, ')' | ']' | '"' | '\'' | '*' | '_' | '`') {
                break;
            }
            end += closer.len_utf8();
        }
        match rule_char(text, end) {
            None => return Some((start, end)),
            Some(next) if rule_is_space(next) => return Some((start, end)),
            Some(_) => {}
        }
    }
    None
}

fn rule_sentence_at_end(text: &str) -> bool {
    text.chars()
        .rev()
        .find(|character| !matches!(character, ')' | ']' | '"' | '\'' | '*' | '_' | '`'))
        .is_some_and(|character| matches!(character, '.' | '!' | '?'))
}

fn rule_sentence_at_start(text: &str) -> bool {
    rule_sentence_span(text, 0).is_some_and(|(start, _)| start == 0)
}

fn rule_warning_match(text: &str) -> bool {
    const KEYWORDS: [&str; 5] = ["warning", "important", "caution", "incident", "never"];
    let mut index = 0_usize;
    while let Some(character) = rule_char(text, index) {
        if !matches!(character, ' ' | '>' | '*' | '#' | '_' | '!' | '-') {
            break;
        }
        index += character.len_utf8();
    }
    let Some(rest) = text.get(index..) else {
        return false;
    };
    KEYWORDS.iter().any(|keyword| {
        rest.get(..keyword.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(keyword))
            && rest
                .get(keyword.len()..)
                .and_then(|tail| tail.chars().next())
                .is_none_or(|next| !is_word_char(next))
    })
}

fn rule_join_words(text: &str) -> String {
    text.split(rule_is_space)
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RuleBlock {
    kind: String,
    lines: Vec<String>,
}

fn rule_blocks(text: &str, split_warnings: bool) -> Vec<RuleBlock> {
    let mut blocks: Vec<RuleBlock> = Vec::new();
    let mut fenced = String::new();
    let mut joined = false;
    let mut last_depth = 0_usize;
    for raw in split_lines(text) {
        if let Some((marker, rest, _)) = rule_match_fence(raw) {
            let closes =
                !fenced.is_empty() && marker.starts_with(&fenced) && trim_py(rest).is_empty();
            if fenced.is_empty() || closes {
                fenced = if fenced.is_empty() {
                    marker
                } else {
                    String::new()
                };
                joined = false;
                continue;
            }
        }
        let nested = blocks
            .last()
            .is_some_and(|block| block.kind == "list" && rule_block_mark(raw).is_some());
        let code = !fenced.is_empty()
            || (!joined && (raw.starts_with("    ") || raw.starts_with('\t')) && !nested);
        let mut quote = if code { None } else { rule_match_quote(raw) };
        if quote.is_some()
            && joined
            && rule_numeric_comparison(raw)
            && blocks.last().is_some_and(|block| block.kind == "list")
        {
            quote = None;
        }
        let depth = quote.map_or(0, |(_, depth)| depth);
        let line = quote.map_or(raw, |(end, _)| raw.get(end..).unwrap_or_default());
        if !code && rule_horizontal_rule(line) {
            joined = false;
            continue;
        }
        let mark = if code { None } else { rule_block_mark(line) };
        let kind = if code {
            "code"
        } else if mark.is_some_and(|(_, heading)| heading) {
            "heading"
        } else if mark.is_some() {
            "list"
        } else {
            ""
        };
        let words =
            rule_join_words(mark.map_or(line, |(end, _)| line.get(end..).unwrap_or_default()));
        if words.is_empty() {
            joined = false;
            continue;
        }
        let append = joined
            && kind.is_empty()
            && !words.starts_with('|')
            && depth == last_depth
            && (!split_warnings || !rule_warning_match(&words));
        if append {
            if let Some(block) = blocks.last_mut() {
                block.lines.push(words);
            }
        } else {
            blocks.push(RuleBlock {
                kind: format!("{}{kind}", ">".repeat(depth)),
                lines: vec![words],
            });
        }
        last_depth = depth;
        joined =
            !matches!(kind, "heading" | "code") && !raw.ends_with("  ") && !raw.ends_with('\\');
    }
    blocks
}

fn rule_warnings(text: &str) -> Vec<(String, String)> {
    let mut warnings = Vec::new();
    for block in rule_blocks(text, true) {
        let Some(first) = block.lines.first() else {
            continue;
        };
        if !rule_warning_match(first) {
            continue;
        }
        let mut rule = first.clone();
        for following in block.lines.iter().skip(1) {
            if rule_sentence_at_end(&rule) {
                break;
            }
            if let Some((_, end)) = rule_sentence_span(following, 0) {
                rule.push(' ');
                rule.push_str(following.get(..end).unwrap_or_default());
                break;
            }
            rule.push(' ');
            rule.push_str(following);
        }
        warnings.push((block.kind, rule));
    }
    warnings
}

fn rule_sentence_starts(text: &str) -> Vec<usize> {
    let mut starts = Vec::new();
    let push_unique = |list: &mut Vec<usize>, pos: usize| {
        if pos < text.len() && list.last().copied() != Some(pos) {
            list.push(pos);
        }
    };
    push_unique(&mut starts, 0);
    for (index, character) in text.char_indices() {
        if !matches!(character, '.' | '!' | '?') {
            continue;
        }
        let mut cursor = index + character.len_utf8();
        loop {
            push_unique(&mut starts, cursor);
            let after_space = rule_skip_space(text, cursor);
            push_unique(&mut starts, after_space);
            let Some(next) = rule_char(text, cursor) else {
                break;
            };
            if !matches!(next, ')' | ']' | '"' | '\'' | '*' | '_' | '`') {
                break;
            }
            cursor += next.len_utf8();
        }
    }
    starts
}

/// Build a suffix array over `input` in strict `O(n log n)` worst-case time
/// using prefix-doubling radix sort over dense integer ranks (zero string comparisons).
fn build_suffix_array(input: &[u32]) -> Vec<usize> {
    let n = input.len();
    if n == 0 {
        return Vec::new();
    }
    let mut sa: Vec<usize> = (0..n).collect();
    let mut rank: Vec<usize> = input.iter().map(|&value| value as usize).collect();
    let mut next_rank = vec![0_usize; n];
    let mut tmp = vec![0_usize; n];
    let mut alphabet = rank.iter().copied().max().unwrap_or(0).saturating_add(1);
    let mut counts = vec![0_usize; alphabet.max(n).saturating_add(1)];

    for &key in &rank {
        if let Some(slot) = counts.get_mut(key) {
            *slot += 1;
        }
    }
    let mut total = 0_usize;
    for count in counts.iter_mut().take(alphabet) {
        let current = *count;
        *count = total;
        total += current;
    }
    for (idx, &key) in rank.iter().enumerate() {
        if let Some(pos) = counts.get_mut(key) {
            if let Some(slot) = sa.get_mut(*pos) {
                *slot = idx;
            }
            *pos += 1;
        }
    }

    let mut classes = 0_usize;
    let mut prev = usize::MAX;
    for &idx in &sa {
        let current = rank.get(idx).copied().unwrap_or(0);
        if current != prev {
            classes += 1;
            prev = current;
        }
        if let Some(slot) = next_rank.get_mut(idx) {
            *slot = classes;
        }
    }
    std::mem::swap(&mut rank, &mut next_rank);
    if classes == n {
        return sa;
    }
    alphabet = classes.saturating_add(1);

    let mut step = 1_usize;
    while step < n {
        let buckets = alphabet.max(classes.saturating_add(1));
        if counts.len() < buckets {
            counts.resize(buckets, 0);
        }
        for slot in counts.iter_mut().take(buckets) {
            *slot = 0;
        }
        for &idx in &sa {
            let key = idx
                .checked_add(step)
                .and_then(|pos| rank.get(pos).copied())
                .unwrap_or(0);
            if let Some(slot) = counts.get_mut(key) {
                *slot += 1;
            }
        }
        let mut offset = 0_usize;
        for count in counts.iter_mut().take(buckets) {
            let current = *count;
            *count = offset;
            offset += current;
        }
        for &idx in &sa {
            let key = idx
                .checked_add(step)
                .and_then(|pos| rank.get(pos).copied())
                .unwrap_or(0);
            if let Some(pos) = counts.get_mut(key) {
                if let Some(slot) = tmp.get_mut(*pos) {
                    *slot = idx;
                }
                *pos += 1;
            }
        }

        for slot in counts.iter_mut().take(buckets) {
            *slot = 0;
        }
        for &idx in &tmp {
            let key = rank.get(idx).copied().unwrap_or(0);
            if let Some(slot) = counts.get_mut(key) {
                *slot += 1;
            }
        }
        offset = 0;
        for count in counts.iter_mut().take(buckets) {
            let current = *count;
            *count = offset;
            offset += current;
        }
        for &idx in &tmp {
            let key = rank.get(idx).copied().unwrap_or(0);
            if let Some(pos) = counts.get_mut(key) {
                if let Some(slot) = sa.get_mut(*pos) {
                    *slot = idx;
                }
                *pos += 1;
            }
        }

        classes = 0;
        let mut prev_pair = (usize::MAX, usize::MAX);
        for &idx in &sa {
            let first = rank.get(idx).copied().unwrap_or(0);
            let second = idx
                .checked_add(step)
                .and_then(|pos| rank.get(pos).copied())
                .unwrap_or(0);
            let pair = (first, second);
            if pair != prev_pair {
                classes += 1;
                prev_pair = pair;
            }
            if let Some(slot) = next_rank.get_mut(idx) {
                *slot = classes;
            }
        }
        std::mem::swap(&mut rank, &mut next_rank);
        if classes == n {
            break;
        }
        alphabet = classes.saturating_add(1);
        let Some(next_step) = step.checked_mul(2) else {
            break;
        };
        step = next_step;
    }
    sa
}

struct WarningIndex<'a> {
    blocks: &'a [RuleBlock],
    joined: &'a [String],
    entries: Vec<(usize, usize)>,
    used: Vec<BTreeMap<usize, usize>>,
    cursors: BTreeMap<(&'a str, &'a str), usize>,
    matches_cache: BTreeMap<&'a str, Vec<(usize, usize)>>,
}

impl<'a> WarningIndex<'a> {
    fn new(blocks: &'a [RuleBlock], joined: &'a [String]) -> Self {
        let total_len: usize = joined.iter().map(|text| text.len().saturating_add(1)).sum();
        let mut symbols = Vec::with_capacity(total_len);
        let mut sentence_meta: Vec<Option<(usize, usize)>> = Vec::with_capacity(total_len);
        for (block_idx, text) in joined.iter().enumerate() {
            let base = symbols.len();
            symbols.extend(text.bytes().map(|byte| u32::from(byte) + 1));
            sentence_meta.resize(symbols.len(), None);
            for pos in rule_sentence_starts(text) {
                if let Some(slot) = sentence_meta.get_mut(base.saturating_add(pos)) {
                    *slot = Some((block_idx, pos));
                }
            }
            symbols.push(0);
            sentence_meta.push(None);
        }
        let sa = build_suffix_array(&symbols);
        let entries: Vec<(usize, usize)> = sa
            .into_iter()
            .filter_map(|offset| sentence_meta.get(offset).copied().flatten())
            .collect();
        Self {
            blocks,
            joined,
            entries,
            used: vec![BTreeMap::new(); blocks.len()],
            cursors: BTreeMap::new(),
            matches_cache: BTreeMap::new(),
        }
    }

    fn is_free(&self, block_idx: usize, start: usize, end: usize) -> bool {
        let Some(ranges) = self.used.get(block_idx) else {
            return false;
        };
        if let Some((_, &prev_end)) = ranges.range(..=start).next_back()
            && prev_end > start
        {
            return false;
        }
        if let Some((&next_start, _)) = ranges.range(start..).next()
            && next_start < end
        {
            return false;
        }
        true
    }

    fn matching_positions(&mut self, rule: &'a str) -> &[(usize, usize)] {
        if !self.matches_cache.contains_key(rule) {
            let rule_bytes = rule.as_bytes();
            let start = self.entries.partition_point(|&(block_idx, pos)| {
                let suffix = self
                    .joined
                    .get(block_idx)
                    .and_then(|text| text.as_bytes().get(pos..))
                    .unwrap_or_default();
                suffix < rule_bytes
            });
            let tail = self.entries.get(start..).unwrap_or_default();
            let match_len = tail.partition_point(|&(block_idx, pos)| {
                let suffix = self
                    .joined
                    .get(block_idx)
                    .and_then(|text| text.as_bytes().get(pos..))
                    .unwrap_or_default();
                suffix.starts_with(rule_bytes)
            });
            let mut hits: Vec<(usize, usize)> = tail.get(..match_len).unwrap_or_default().to_vec();
            hits.sort_unstable();
            self.matches_cache.insert(rule, hits);
        }
        self.matches_cache.get(rule).map_or(&[], Vec::as_slice)
    }

    fn keep_warning(&mut self, kind: &'a str, rule: &'a str) -> bool {
        if rule.is_empty() {
            return true;
        }
        let closed = rule_sentence_at_end(rule);
        let cursor_start = self.cursors.get(&(kind, rule)).copied().unwrap_or(0);
        let hit_count = self.matching_positions(rule).len();
        for offset in cursor_start..hit_count {
            let Some(&(block_idx, position)) = self
                .matches_cache
                .get(rule)
                .and_then(|hits| hits.get(offset))
            else {
                break;
            };
            let Some(block) = self.blocks.get(block_idx) else {
                continue;
            };
            if kind != block.kind && (!kind.is_empty() || block.kind.ends_with("code")) {
                continue;
            }
            if !kind.is_empty() && position != 0 {
                continue;
            }
            let Some(text) = self.joined.get(block_idx) else {
                continue;
            };
            let end = position.saturating_add(rule.len());
            let before = rule_trim_end(text.get(..position).unwrap_or_default());
            let after = text.get(end..).unwrap_or_default();
            let before_ok = before.is_empty() || rule_sentence_at_end(before);
            let after_ok = after.is_empty()
                || (closed && after.starts_with(' '))
                || (!closed && rule_sentence_at_start(after));
            if before_ok && after_ok && self.is_free(block_idx, position, end) {
                if let Some(ranges) = self.used.get_mut(block_idx) {
                    ranges.insert(position, end);
                }
                self.cursors.insert((kind, rule), offset.saturating_add(1));
                return true;
            }
        }
        self.cursors.insert((kind, rule), hit_count);
        false
    }
}

/// Check skill bodies, without frontmatter, at proposal and final validation.
pub fn prose_retention_failure(body: &str, original: &str) -> Option<ConstraintResult> {
    let blocks = rule_blocks(body, true);
    let joined: Vec<String> = blocks.iter().map(|block| block.lines.join(" ")).collect();
    let mut index = WarningIndex::new(&blocks, &joined);
    let mut warnings = rule_warnings(original);
    warnings.sort_by(|left, right| {
        left.0
            .is_empty()
            .cmp(&right.0.is_empty())
            .then_with(|| right.1.chars().count().cmp(&left.1.chars().count()))
    });
    let all_kept = warnings
        .iter()
        .all(|(kind, rule)| index.keep_warning(kind, rule));
    if !all_kept {
        let layout = |text: &str| {
            rule_blocks(text, false)
                .into_iter()
                .map(|block| (block.kind, block.lines.join(" ")))
                .collect::<Vec<_>>()
        };
        if layout(body) != layout(original) {
            return Some(ConstraintResult::fail(
                CONTENT_RETENTION,
                "Removed or modified warning line",
            ));
        }
    }
    if char_count(body).saturating_mul(2) < char_count(original) {
        let (_, lost) = code_span_retention(body, original);
        return Some(
            ConstraintResult::fail(CONTENT_RETENTION, "Removed over half of the original body")
                .with_details(
                    lost.into_iter()
                        .take(MAX_REPORTED_SPANS)
                        .collect::<Vec<_>>()
                        .join("\n"),
                ),
        );
    }
    None
}

/// Report whether a body contains nested skill `name` or `description` frontmatter.
///
/// Every `---` ... `---` block outside fenced code is considered, not only a
/// block at the very start of the body. Adjacent delimiter windows overlap so
/// an unrelated block before a nested skill block cannot hide it.
pub fn has_nested_frontmatter(body: &str) -> bool {
    let lines = split_lines(body);
    let mut candidate_start: Option<usize> = None;
    let mut code_fence: Option<usize> = None;
    for (index, line) in lines.iter().enumerate() {
        if let Some(fence_len) = code_fence {
            if closing_fence_len(line, fence_len).is_some() {
                code_fence = None;
            }
            continue;
        }
        if let Some(fence_len) = opening_fence_len(line) {
            code_fence = Some(fence_len);
            continue;
        }
        if line.trim() == "---" {
            if let Some(start) = candidate_start {
                let frontmatter = lines[start..index].join("\n");
                if nested_frontmatter_has_skill_fields(&frontmatter) {
                    return true;
                }
            }
            candidate_start = Some(index + 1);
        }
    }
    false
}

fn nested_frontmatter_has_skill_fields(frontmatter: &str) -> bool {
    match parse_frontmatter_strict(frontmatter) {
        Ok(metadata) => metadata.get("name").is_some() || metadata.get("description").is_some(),
        Err(_) => split_lines(frontmatter).iter().any(|line| {
            let line = line.trim_start();
            ["name", "description"]
                .iter()
                .any(|key| nested_field_key(line, key))
        }),
    }
}

fn nested_field_key(line: &str, key: &str) -> bool {
    let double_quoted = line
        .strip_prefix('"')
        .and_then(|rest| rest.strip_prefix(key))
        .and_then(|rest| rest.strip_prefix('"'));
    let single_quoted = line
        .strip_prefix('\'')
        .and_then(|rest| rest.strip_prefix(key))
        .and_then(|rest| rest.strip_prefix('\''));
    [line.strip_prefix(key), double_quoted, single_quoted]
        .into_iter()
        .flatten()
        .any(|rest| rest.trim_start().starts_with(':'))
}

/// Checks that a skill document keeps its concrete content.
///
/// Prominent warning lines must survive verbatim, the body may not shrink by
/// more than half, and the configured share of the baseline's code spans must
/// remain.
pub fn check_content_retention(
    text: &str,
    baseline: &str,
    limits: &ConstraintLimits,
) -> ConstraintResult {
    let original = split_frontmatter(baseline).1;
    let body = split_frontmatter(text).1;
    if let Some(failure) = prose_retention_failure(&body, &original) {
        return failure;
    }
    let baseline_spans = code_spans(&original);
    if baseline_spans.is_empty() {
        return ConstraintResult::pass(CONTENT_RETENTION, "No code spans in baseline to retain");
    }
    let (retained, lost) = code_span_retention(&body, &original);
    let message = format!(
        "Retained {} of {} code spans (min {})",
        percent_whole(retained),
        baseline_spans.len(),
        percent_whole(limits.min_content_retention)
    );
    let mut result = if retained >= limits.min_content_retention {
        ConstraintResult::pass(CONTENT_RETENTION, message)
    } else {
        ConstraintResult::fail(CONTENT_RETENTION, message)
    };
    if !lost.is_empty() {
        result.details = Some(
            lost.iter()
                .take(MAX_REPORTED_SPANS)
                .map(|span| format!("- {span}"))
                .collect::<Vec<_>>()
                .join("\n"),
        );
    }
    result
}

/// Checks that a skill document has YAML frontmatter with `name` and
/// `description`, a Markdown body, and no second frontmatter block.
pub fn check_skill_structure(text: &str) -> ConstraintResult {
    let (frontmatter, body) = split_frontmatter(text);
    let has_frontmatter = !frontmatter.is_empty();
    let mut meta = serde_json::json!({});
    let mut yaml_error: Option<String> = None;
    if has_frontmatter {
        match parse_frontmatter_strict(&frontmatter) {
            Ok(value) => meta = value,
            Err(error) => yaml_error = Some(error.to_string()),
        }
    }
    let has_name = !trim_py(&frontmatter_field_text(meta.get("name"))).is_empty()
        && !field_is_unquoted_yaml11_false(&frontmatter, &meta, "name");
    let has_description = !trim_py(&frontmatter_field_text(meta.get("description"))).is_empty()
        && !field_is_unquoted_yaml11_false(&frontmatter, &meta, "description");
    let has_body = !trim_py(&body).is_empty();
    if has_nested_frontmatter(&body) {
        yaml_error = Some("nested skill frontmatter".to_owned());
    }
    if has_frontmatter && has_name && has_description && has_body && yaml_error.is_none() {
        return ConstraintResult::pass(
            SKILL_STRUCTURE,
            "Skill has valid frontmatter (name + description) and a body",
        );
    }
    let mut missing: Vec<String> = Vec::new();
    if !has_frontmatter {
        missing.push("YAML frontmatter (---)".to_owned());
    }
    if let Some(error) = yaml_error {
        missing.push(error);
    }
    if !has_name {
        missing.push("name field".to_owned());
    }
    if !has_description {
        missing.push("description field".to_owned());
    }
    if !has_body {
        missing.push("markdown body".to_owned());
    }
    ConstraintResult::fail(
        SKILL_STRUCTURE,
        format!("Skill missing: {}", missing.join(", ")),
    )
}

/// Returns the code spans in `text`, whitespace-normalized and sorted.
pub fn extract_code_spans(text: &str) -> Vec<String> {
    code_spans(text).into_iter().collect()
}

/// Share of the baseline's code spans that `text` still keeps.
///
/// A span counts as kept when it is still a code span in `text` or still
/// appears verbatim there after whitespace normalization. Returns the
/// retention ratio in `[0, 1]` together with the sorted lost spans. A
/// baseline without code spans has retention `1.0`.
pub fn code_span_retention(text: &str, baseline: &str) -> (f64, Vec<String>) {
    let baseline_spans = code_spans(baseline);
    if baseline_spans.is_empty() {
        return (1.0, Vec::new());
    }
    let total = baseline_spans.len();
    let kept = code_spans(text);
    let flat = collapse_whitespace(text);
    let lost: Vec<String> = baseline_spans
        .into_iter()
        .filter(|span| !kept.contains(span.as_str()) && !flat.contains(span.as_str()))
        .collect();
    let retained = 1.0 - f64_from_usize(lost.len()) / f64_from_usize(total);
    (retained, lost)
}

/// Collects the code spans of `text` as a sorted set.
fn code_spans(text: &str) -> BTreeSet<String> {
    let mut spans = BTreeSet::new();
    let fenced = fenced_ranges(text);
    for &(start, end) in &fenced {
        let Some(opening) = next_line(text, start) else {
            continue;
        };
        let content_start = opening.next;
        let closing_line_start = text[..end].rfind(['\n', '\r']).map_or(0, |index| index + 1);
        if content_start < closing_line_start {
            for line in split_lines(&text[content_start..closing_line_start]) {
                insert_span(&mut spans, line);
            }
        }
    }
    let unfenced = without_ranges(text, &fenced);
    for span in inline_spans(&unfenced) {
        insert_span(&mut spans, span);
    }
    spans
}

/// Adds one whitespace-normalized span when it is long enough.
fn insert_span(spans: &mut BTreeSet<String>, raw: &str) {
    let normalized = collapse_whitespace(raw);
    if char_count(&normalized) >= MIN_SPAN_CHARS {
        spans.insert(normalized);
    }
}

/// Byte offsets of one line: content bounds plus the next line start.
#[derive(Clone, Copy)]
struct LineBounds {
    /// First byte of the line content.
    start: usize,
    /// One past the last byte of the line content, before the break.
    end: usize,
    /// First byte of the following line.
    next: usize,
}

/// Returns the bounds of the line starting at `start`.
fn next_line(text: &str, start: usize) -> Option<LineBounds> {
    if start >= text.len() {
        return None;
    }
    let bytes = text.as_bytes();
    let Some(offset) = bytes[start..]
        .iter()
        .position(|&byte| byte == b'\n' || byte == b'\r')
    else {
        return Some(LineBounds {
            start,
            end: text.len(),
            next: text.len(),
        });
    };
    let end = start + offset;
    let mut next = end + 1;
    if bytes[end] == b'\r' && bytes.get(next) == Some(&b'\n') {
        next += 1;
    }
    Some(LineBounds { start, end, next })
}

/// Counts leading ASCII spaces on one line.
fn leading_spaces(line: &str) -> usize {
    line.bytes().take_while(|&byte| byte == b' ').count()
}

/// Returns the length of a CommonMark opening backtick fence, if present.
fn opening_fence_len(line: &str) -> Option<usize> {
    let spaces = leading_spaces(line);
    if spaces > 3 {
        return None;
    }
    let rest = &line[spaces..];
    let fence_len = rest.bytes().take_while(|&byte| byte == b'`').count();
    if fence_len < 3 {
        return None;
    }
    if rest[fence_len..].bytes().any(|byte| byte == b'`') {
        return None;
    }
    Some(fence_len)
}

/// Returns the length of a closing backtick fence matching `min_len`.
fn closing_fence_len(line: &str, min_len: usize) -> Option<usize> {
    let spaces = leading_spaces(line);
    if spaces > 3 {
        return None;
    }
    let rest = &line[spaces..];
    let fence_len = rest.bytes().take_while(|&byte| byte == b'`').count();
    if fence_len < min_len {
        return None;
    }
    if rest[fence_len..]
        .bytes()
        .any(|byte| !matches!(byte, b' ' | b'\t'))
    {
        return None;
    }
    Some(fence_len)
}

/// Finds closed CommonMark backtick fence ranges, in document order.
///
/// Each range starts at the opening fence line start and ends immediately
/// after the closing backtick run, excluding the closing line's trailing
/// whitespace and line break.
fn fenced_ranges(text: &str) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut opening: Option<(usize, usize)> = None;
    let mut cursor = 0;
    while let Some(line) = next_line(text, cursor) {
        cursor = line.next;
        let content = &text[line.start..line.end];
        if let Some((open_start, fence_len)) = opening {
            if let Some(close_len) = closing_fence_len(content, fence_len) {
                let close_end = line.start + leading_spaces(content) + close_len;
                ranges.push((open_start, close_end));
                opening = None;
            }
        } else if let Some(fence_len) = opening_fence_len(content) {
            opening = Some((line.start, fence_len));
        }
    }
    ranges
}

/// Concatenates the parts of `text` that fall outside `ranges`.
fn without_ranges(text: &str, ranges: &[(usize, usize)]) -> String {
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    for &(start, end) in ranges {
        out.push_str(&text[cursor..start]);
        cursor = end;
    }
    out.push_str(&text[cursor..]);
    out
}

/// Extracts single-backtick spans that stay on one line.
fn inline_spans(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'`' {
            let mut end = index + 1;
            while end < bytes.len() && bytes[end] != b'`' && bytes[end] != b'\n' {
                end += 1;
            }
            if end > index + 1 && bytes.get(end) == Some(&b'`') {
                spans.push(&text[index + 1..end]);
                index = end + 1;
            } else {
                index = end.max(index + 1);
            }
        } else {
            index += 1;
        }
    }
    spans
}

/// Reports whether a character continues a word for boundary purposes.
fn is_word_char(character: char) -> bool {
    character.is_alphanumeric() || character == '_'
}

/// Growth of `text` over `baseline`, as a fraction of the baseline size.
fn growth_ratio(text: &str, baseline: &str) -> f64 {
    let text_chars = char_count(text);
    let baseline_chars = char_count(baseline);
    let delta = f64_from_usize(text_chars) - f64_from_usize(baseline_chars);
    delta / f64_from_usize(baseline_chars.max(1))
}

/// Converts a character count into a float without a lossy `as` cast.
fn f64_from_usize(value: usize) -> f64 {
    u32::try_from(value).map_or(f64::from(u32::MAX), f64::from)
}

/// Formats a fraction as a signed percentage with one decimal.
fn percent_signed(value: f64) -> String {
    if value.is_nan() {
        return "+nan%".to_owned();
    }
    if value.is_infinite() {
        return if value.is_sign_negative() {
            "-inf%".to_owned()
        } else {
            "+inf%".to_owned()
        };
    }
    format!("{:+.1}%", value * 100.0)
}

/// Formats a fraction as a whole percentage without a sign.
fn percent_whole(value: f64) -> String {
    if value.is_nan() {
        return "nan%".to_owned();
    }
    if value.is_infinite() {
        return if value.is_sign_negative() {
            "-inf%".to_owned()
        } else {
            "inf%".to_owned()
        };
    }
    format!("{:.0}%", value * 100.0)
}
