//! Hard limits applied to candidate text before it can be accepted.
//!
//! Every check in this module is pure: it inspects strings and returns a
//! [`ConstraintResult`]. Size and growth budgets are measured in characters,
//! matching the reference implementation's length semantics.
//!
//! The checks mirror the reference validators one-for-one, including their
//! message text, so verdicts and reports stay comparable across both
//! implementations.

use std::collections::BTreeSet;

use crate::frontmatter::{
    collapse_whitespace, frontmatter_field_text, parse_frontmatter, parse_frontmatter_strict,
    split_frontmatter, split_lines,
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
/// Marker that opens and closes a fenced code block.
const FENCE: &[u8] = b"```";
/// Length of [`FENCE`].
const FENCE_LEN: usize = 3;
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
    /// supplied), non-empty, then skill structure.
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
        results.push(check_non_empty(artifact_text));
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

/// Trims whitespace matching Python's `str.strip()` (including U+001C..=U+001F).
fn trim_py(text: &str) -> &str {
    text.trim_matches(|ch: char| ch.is_whitespace() || matches!(ch, '\u{001C}'..='\u{001F}'))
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

/// Checks whether an unquoted YAML 1.1 falsey value was assigned to `key`.
fn key_has_unquoted_yaml11_false(frontmatter: &str, key: &str) -> bool {
    for line in frontmatter.lines() {
        let trimmed = trim_py(line);
        if let Some(rest) = trimmed.strip_prefix(key)
            && let Some(val) = trim_py(rest).strip_prefix(':')
            && is_yaml11_false_scalar(strip_yaml_comment(val))
        {
            return true;
        }
    }
    false
}

/// Checks that a skill document is non-empty after trimming.
pub fn check_non_empty(text: &str) -> ConstraintResult {
    if trim_py(text).is_empty() {
        return ConstraintResult::fail(NON_EMPTY, "Artifact is empty");
    }
    ConstraintResult::pass(NON_EMPTY, "Artifact is non-empty")
}

/// Check skill bodies, without frontmatter, at proposal and final validation.
pub fn prose_retention_failure(body: &str, original: &str) -> Option<ConstraintResult> {
    let flat_body = collapse_whitespace(body);
    for line in split_lines(original) {
        if is_warning_line(line) && !flat_body.contains(collapse_whitespace(line).as_str()) {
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
pub fn has_nested_frontmatter(body: &str) -> bool {
    let (nested, _) = split_frontmatter(body);
    let metadata = parse_frontmatter(&nested);
    metadata.get("name").is_some() || metadata.get("description").is_some()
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
        && !key_has_unquoted_yaml11_false(&frontmatter, "name");
    let has_description = !trim_py(&frontmatter_field_text(meta.get("description"))).is_empty()
        && !key_has_unquoted_yaml11_false(&frontmatter, "description");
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
        let block = &text[start..end];
        for line in split_lines(block.trim_matches('`')).into_iter().skip(1) {
            insert_span(&mut spans, line);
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

/// Finds non-overlapping triple-backtick ranges, in document order.
fn fenced_ranges(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut ranges = Vec::new();
    let mut cursor = 0;
    while let Some(open) = find_from(bytes, cursor, FENCE) {
        let Some(close) = find_from(bytes, open + FENCE_LEN, FENCE) else {
            break;
        };
        ranges.push((open, close + FENCE_LEN));
        cursor = close + FENCE_LEN;
    }
    ranges
}

/// Finds `needle` in `haystack` at or after `start`.
fn find_from(haystack: &[u8], start: usize, needle: &[u8]) -> Option<usize> {
    let tail = haystack.get(start..)?;
    tail.windows(needle.len())
        .position(|window| window == needle)
        .map(|offset| start + offset)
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
