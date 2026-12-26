//! Safety, provenance and ranking helpers for session-history importers.
//!
//! Ports `evolution.core.session_import`: extra secret formats, redaction of
//! home-directory paths and e-mail addresses, opaque split groups, audit
//! provenance, corpus-weighted ranking, and the opt-in Claude Code project
//! transcript parser.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::SystemTime;

use hermes_evolve_core::digest::sha256_hex;
use hermes_evolve_text::frontmatter::split_lines;
use regex::Regex;
use serde_json::{Map, Value};

use crate::util::{
    SAVED_TASK_LIMIT, char_count, i64_to_f64, is_directory_no_symlink, json_f64, open_bounded_file,
    prefix_string, read_dir_entries_bounded, round_decimals, strip_control_characters, u64_like,
    within_depth,
};

// ── Message representation ────────────────────────────────────────────────

/// A single message or (prompt, reply) pair mined from an external source.
///
/// Optional fields mirror keys that the reference importers include only when
/// present. `lineage_root` is set for Hermes turns whose physical session is
/// linked to a parent conversation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SessionMessage {
    /// Source identifier (`claude-code`, `copilot`, or `hermes`).
    pub source: String,
    /// The user prompt.
    pub task_input: String,
    /// The reply, when the source provides one.
    pub assistant_response: Option<String>,
    /// Project path or working directory associated with the session.
    pub project: Option<String>,
    /// Physical session identifier (raw; never persisted directly).
    pub session_id: Option<String>,
    /// Original timestamp value when present.
    pub timestamp: Option<Value>,
    /// Transcript kind marker, such as `claude-projects`.
    pub transcript: Option<String>,
    /// Hermes lineage root session identifier.
    pub lineage_root: Option<String>,
}

impl SessionMessage {
    /// Creates a message with a source and prompt.
    pub fn new(source: impl Into<String>, task_input: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            task_input: task_input.into(),
            ..Self::default()
        }
    }

    /// Sets the reply.
    #[must_use]
    pub fn with_assistant_response(mut self, response: impl Into<String>) -> Self {
        self.assistant_response = Some(response.into());
        self
    }

    /// Sets the project field.
    #[must_use]
    pub fn with_project(mut self, project: impl Into<String>) -> Self {
        self.project = Some(project.into());
        self
    }

    /// Sets the session identifier.
    #[must_use]
    pub fn with_session_id(mut self, session_id: impl Into<String>) -> Self {
        self.session_id = Some(session_id.into());
        self
    }

    /// Sets the timestamp.
    #[must_use]
    pub fn with_timestamp(mut self, timestamp: Value) -> Self {
        self.timestamp = Some(timestamp);
        self
    }

    /// Sets the transcript kind.
    #[must_use]
    pub fn with_transcript(mut self, transcript: impl Into<String>) -> Self {
        self.transcript = Some(transcript.into());
        self
    }

    /// Sets the Hermes lineage root.
    #[must_use]
    pub fn with_lineage_root(mut self, root: impl Into<String>) -> Self {
        self.lineage_root = Some(root.into());
        self
    }

    /// Reports whether a non-empty reply is attached.
    pub fn has_response(&self) -> bool {
        self.assistant_response
            .as_deref()
            .is_some_and(|response| !response.is_empty())
    }

    /// Converts the message into a JSON object matching the importer dicts.
    pub fn to_dict(&self) -> Value {
        let mut map = Map::new();
        map.insert("source".to_owned(), Value::String(self.source.clone()));
        map.insert(
            "task_input".to_owned(),
            Value::String(self.task_input.clone()),
        );
        if let Some(response) = &self.assistant_response {
            map.insert(
                "assistant_response".to_owned(),
                Value::String(response.clone()),
            );
        }
        if let Some(project) = &self.project {
            map.insert("project".to_owned(), Value::String(project.clone()));
        }
        if let Some(session_id) = &self.session_id {
            map.insert("session_id".to_owned(), Value::String(session_id.clone()));
        }
        if let Some(timestamp) = &self.timestamp {
            map.insert("timestamp".to_owned(), timestamp.clone());
        }
        if let Some(transcript) = &self.transcript {
            map.insert("transcript".to_owned(), Value::String(transcript.clone()));
        }
        if let Some(root) = &self.lineage_root {
            map.insert("lineage_root".to_owned(), Value::String(root.clone()));
        }
        Value::Object(map)
    }

    /// Builds a message from a JSON object, accepting string or integer IDs.
    pub fn from_dict(value: &Value) -> Option<Self> {
        let map = value.as_object()?;
        let string_field = |key: &str| -> Option<String> {
            map.get(key).and_then(Value::as_str).map(str::to_owned)
        };
        let session_id = match map.get("session_id") {
            Some(Value::String(text)) => Some(text.clone()),
            Some(Value::Number(number)) if number.is_i64() || number.is_u64() => {
                Some(number.to_string())
            }
            Some(Value::Bool(flag)) => Some(if *flag { "True" } else { "False" }.to_owned()),
            _ => None,
        };
        Some(Self {
            source: string_field("source").unwrap_or_default(),
            task_input: string_field("task_input").unwrap_or_default(),
            assistant_response: string_field("assistant_response"),
            project: string_field("project"),
            session_id,
            timestamp: map.get("timestamp").cloned(),
            transcript: string_field("transcript"),
            lineage_root: string_field("lineage_root"),
        })
    }
}

// ── Secrets and redaction ─────────────────────────────────────────────────

const EXTRA_SECRET_SOURCE: &str = r#"(?i)(eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{6,}|\b[a-z][a-z0-9+.-]{1,15}://[^\s/:@]+:[^\s/@]+@|-----BEGIN\s+[A-Z ]*PRIVATE\s+KEY(?:\s+BLOCK)?-----|\bAIza[0-9A-Za-z_-]{30,}|(?-i:\bASIA[0-9A-Z]{16}\b)|(?-i:\bgh[sr]_[A-Za-z0-9]{20,})|\bglpat-[0-9A-Za-z_-]{16,}|\bhf_[A-Za-z0-9]{30,}|\b(?:sk|rk)_live_[0-9A-Za-z]{16,}|\bxox[aceprs]-[0-9A-Za-z-]{10,}|\bnpm_[A-Za-z0-9]{30,}|\bapi[_-]?key["']?\s*[=:]\s*["']?[A-Za-z0-9+/=_-]{12,})"#;

struct RedactionPatterns {
    extra_secret: Regex,
    home_path: Regex,
    email: Regex,
}

impl RedactionPatterns {
    fn compile() -> std::result::Result<Self, regex::Error> {
        Ok(Self {
            extra_secret: Regex::new(EXTRA_SECRET_SOURCE)?,
            home_path: Regex::new(
                r#"(?i)(?:/home/|/Users/|[A-Za-z]:[/\\]+Users[/\\]+)[^/\\\s'"`]+"#,
            )?,
            email: Regex::new(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")?,
        })
    }
}

/// Compiled redaction patterns, compiled once.
///
/// A compilation failure is returned rather than silently disabling
/// redaction, so callers can fail closed.
fn redaction_patterns() -> std::result::Result<&'static RedactionPatterns, &'static regex::Error> {
    static PATTERNS: OnceLock<std::result::Result<RedactionPatterns, regex::Error>> =
        OnceLock::new();
    PATTERNS.get_or_init(RedactionPatterns::compile).as_ref()
}

/// Reports whether `text` contains a secret format not covered by the primary
/// importer pattern set.
///
/// An unavailable pattern set is treated as a match (fail closed).
pub fn contains_extra_secret(text: &str) -> bool {
    match redaction_patterns() {
        Ok(patterns) => patterns.extra_secret.is_match(text),
        Err(_) => true,
    }
}

/// Redacts user home directories and e-mail addresses from persisted text.
///
/// If the pattern set cannot be compiled the whole text is redacted instead of
/// returned unchanged.
pub fn scrub_for_dataset(text: &str) -> String {
    let Ok(patterns) = redaction_patterns() else {
        return "<redacted>".to_owned();
    };
    let home_redacted = patterns.home_path.replace_all(text, "~");
    let email_redacted = patterns.email.replace_all(&home_redacted, "<email>");
    email_redacted.into_owned()
}

// ── Grouping and provenance ───────────────────────────────────────────────

fn digest(parts: &[&str]) -> String {
    let joined = parts.join("\0");
    let full = sha256_hex(joined.as_bytes());
    full.chars().take(16).collect()
}

/// Lowercases, splits on whitespace, and rejoins with single spaces.
pub fn normalize_prompt(text: &str) -> String {
    text.to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Opaque split group for a mined message.
///
/// Hermes database turns share a group across a parent-linked lineage. Other
/// sources use physical session IDs. Rows without an ID are grouped by source
/// and normalized prompt.
pub fn group_key(msg: &SessionMessage) -> String {
    let source = msg.source.as_str();
    let session = if source == "hermes" {
        msg.lineage_root.as_deref().or(msg.session_id.as_deref())
    } else {
        msg.session_id.as_deref()
    };
    if let Some(session) = session {
        let trimmed = session.trim();
        if !trimmed.is_empty() {
            return format!("s{}", digest(&[source, "session", trimmed]));
        }
    }
    prompt_group_key(source, &msg.task_input)
}

/// Prompt-only group key used when a message carries no usable session ID.
pub fn prompt_group_key(source: &str, task_input: &str) -> String {
    format!(
        "p{}",
        digest(&[source, "prompt", &normalize_prompt(task_input)])
    )
}

/// Builds audit metadata without raw IDs, paths, or message text.
pub fn provenance_record(msg: &SessionMessage, reason: &str, score: f64) -> Value {
    let mut record = Map::new();
    record.insert("source".to_owned(), Value::String(msg.source.clone()));
    record.insert("group".to_owned(), Value::String(group_key(msg)));
    record.insert(
        "extraction_reason".to_owned(),
        Value::String(reason.to_owned()),
    );
    record.insert(
        "heuristic_score".to_owned(),
        json_f64(round_decimals(score, 3)),
    );
    let short_hash: String = sha256_hex(msg.task_input.as_bytes())
        .chars()
        .take(16)
        .collect();
    record.insert("task_sha256".to_owned(), Value::String(short_hash));
    record.insert("has_response".to_owned(), Value::Bool(msg.has_response()));
    if let Some(project) = msg.project.as_deref().filter(|project| !project.is_empty()) {
        record.insert(
            "project".to_owned(),
            Value::String(format!("p{}", digest(&["project", project]))),
        );
    }
    if let Some(transcript) = msg
        .transcript
        .as_deref()
        .filter(|transcript| !transcript.is_empty())
    {
        record.insert(
            "transcript".to_owned(),
            Value::String(transcript.to_owned()),
        );
    }
    Value::Object(record)
}

/// Normalizes and redacts a raw prompt, then truncates to the saved 2,000-code-point window.
pub fn saved_task(text: &str) -> String {
    let cleaned = strip_control_characters(text);
    prefix_string(&scrub_for_dataset(cleaned.trim()), SAVED_TASK_LIMIT)
}

// ── Ranking ───────────────────────────────────────────────────────────────

const STOP_WORDS: &str = "about above after again against always another anything around because
before being below between both cannot could does doing during each either
every example first following found further having however include including
instead itself later least might never other otherwise ought ourselves please
rather really should since something still such than that their theirs them
then there these they thing things this those though through under until using
usually very want what when where whether which while whose will with within
without would your yours make makes made just like only also into over more
most much need needs used uses some same here been were have from file files
name description version author tags metadata license title";

fn stop_words() -> &'static HashSet<&'static str> {
    static STOP: OnceLock<HashSet<&'static str>> = OnceLock::new();
    STOP.get_or_init(|| STOP_WORDS.split_whitespace().collect())
}

struct TextPatterns {
    frontmatter: Regex,
    heading: Regex,
    word: Regex,
}

impl TextPatterns {
    fn compile() -> Result<Self, regex::Error> {
        Ok(Self {
            frontmatter: Regex::new(r"(?s)\A---\s*\n(.*?)\n---\s*\n")?,
            heading: Regex::new(r"(?m)^#{1,6}\s+(.+)$")?,
            word: Regex::new(r"[a-z][a-z0-9]+")?,
        })
    }
}

fn text_patterns() -> Option<&'static TextPatterns> {
    static PATTERNS: OnceLock<Option<TextPatterns>> = OnceLock::new();
    PATTERNS
        .get_or_init(|| TextPatterns::compile().ok())
        .as_ref()
}

fn stem(word: &str) -> String {
    for suffix in ["ings", "ing", "ers", "er", "ies", "es", "ed", "s"] {
        if word.len() > suffix.len() + 3 && word.ends_with(suffix) {
            let base = &word[..word.len() - suffix.len()];
            return if suffix == "ies" {
                format!("{base}y")
            } else {
                base.to_owned()
            };
        }
    }
    word.to_owned()
}

fn term_set(text: &str, patterns: &TextPatterns) -> BTreeSet<String> {
    let lower = text.to_lowercase();
    let stops = stop_words();
    let mut terms = BTreeSet::new();
    for matched in patterns.word.find_iter(&lower) {
        let word = matched.as_str();
        if word.len() > 3 && !stops.contains(word) {
            terms.insert(stem(word));
        }
    }
    terms
}

fn word_tokens(text: &str, patterns: &TextPatterns) -> Vec<String> {
    let lower = text.to_lowercase();
    patterns
        .word
        .find_iter(&lower)
        .map(|matched| matched.as_str().to_owned())
        .collect()
}

/// Returns `(body terms, high-signal phrases)` for a skill document.
pub fn skill_vocabulary(
    skill_name: &str,
    skill_text: &str,
) -> (BTreeSet<String>, BTreeSet<String>) {
    let Some(patterns) = text_patterns() else {
        return (BTreeSet::new(), BTreeSet::new());
    };
    let mut body = skill_text;
    let meta;
    if let Some(captures) = patterns.frontmatter.captures(skill_text) {
        meta = captures
            .get(1)
            .map_or("", |matched| matched.as_str())
            .to_owned();
        let end = captures.get(0).map_or(0, |matched| matched.end());
        body = &skill_text[end..];
    } else {
        meta = String::new();
    }
    let desc = split_lines(&meta)
        .into_iter()
        .filter(|line| line.trim().to_lowercase().starts_with("description:"))
        .filter_map(|line| line.split_once(':').map(|(_, rest)| rest))
        .collect::<Vec<_>>()
        .join(" ");
    let headings = patterns
        .heading
        .captures_iter(body)
        .filter_map(|captures| captures.get(1).map(|matched| matched.as_str()))
        .collect::<Vec<_>>()
        .join(" ");
    let name_spaced = skill_name.replace(['-', '_'], " ");
    let stops = stop_words();
    let mut phrases = BTreeSet::new();
    for source in [name_spaced.as_str(), desc.as_str(), headings.as_str()] {
        let words: Vec<String> = word_tokens(source, patterns)
            .into_iter()
            .filter(|word| word.len() > 2 && !stops.contains(word.as_str()))
            .collect();
        for pair in words.windows(2) {
            phrases.insert(format!("{} {}", pair[0], pair[1]));
        }
    }
    let name_dashed = skill_name.replace('-', " ");
    let mut terms = term_set(body, patterns);
    terms.extend(term_set(&desc, patterns));
    terms.extend(term_set(&name_dashed, patterns));
    (terms, phrases)
}

/// Scores messages against a skill; higher is stronger and zero means no signal.
pub struct SkillRanker {
    /// Skill body terms after stemming and stop-word removal.
    pub terms: BTreeSet<String>,
    /// High-signal phrases from the name, description, and headings.
    pub phrases: BTreeSet<String>,
    /// Inverse document frequency weight for each corpus term.
    pub idf: BTreeMap<String, f64>,
    legacy: Box<dyn Fn(&str) -> i64>,
}

impl SkillRanker {
    /// Builds a ranker from a skill and the candidate prompt corpus.
    pub fn new<I, S, F>(skill_name: &str, skill_text: &str, corpus: I, legacy: F) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
        F: Fn(&str) -> i64 + 'static,
    {
        let (terms, phrases) = skill_vocabulary(skill_name, skill_text);
        let Some(patterns) = text_patterns() else {
            return Self {
                terms,
                phrases,
                idf: BTreeMap::new(),
                legacy: Box::new(legacy),
            };
        };
        let mut documents = Vec::new();
        for text in corpus {
            let document = term_set(text.as_ref(), patterns)
                .into_iter()
                .filter(|term| terms.contains(term))
                .collect::<BTreeSet<_>>();
            documents.push(document);
        }
        let n = documents.len().max(1);
        let mut document_frequency: BTreeMap<String, usize> = BTreeMap::new();
        for document in &documents {
            for term in document {
                *document_frequency.entry(term.clone()).or_insert(0) += 1;
            }
        }
        let n_f = crate::util::count_to_f64(n);
        let mut idf = BTreeMap::new();
        for (term, count) in document_frequency {
            let value = ((n_f + 1.0) / (crate::util::count_to_f64(count) + 0.5)).ln();
            idf.insert(term, value);
        }
        Self {
            terms,
            phrases,
            idf,
            legacy: Box::new(legacy),
        }
    }

    /// Scores one message against the skill.
    pub fn score(&self, text: &str) -> f64 {
        let base = i64_to_f64((self.legacy)(text));
        let Some(patterns) = text_patterns() else {
            return base;
        };
        let lower = text.to_lowercase();
        let low = patterns
            .word
            .find_iter(&lower)
            .map(|matched| matched.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let hits = term_set(text, patterns)
            .into_iter()
            .filter(|term| self.terms.contains(term))
            .collect::<Vec<_>>();
        let mut extra = 0.0;
        if hits.len() >= 2 {
            for term in &hits {
                let weight = 0.0_f64.max(self.idf.get(term).copied().unwrap_or(0.0));
                extra += weight;
            }
        }
        let phrase_hits = self
            .phrases
            .iter()
            .filter(|phrase| low.contains(phrase.as_str()))
            .count();
        extra += 4.0 * crate::util::count_to_f64(phrase_hits);
        base + extra
    }
}

// ── Claude Code project transcripts (opt-in) ──────────────────────────────

/// Maximum number of raw bytes accepted for one JSONL transcript line.
pub const MAX_LINE_BYTES: usize = 4_000_000;

const SYNTHETIC_PREFIXES: [&str; 8] = [
    "<command-name>",
    "<command-message>",
    "<command-args>",
    "<local-command-stdout>",
    "<local-command-stderr>",
    "<system-reminder>",
    "caveat: the messages below were generated",
    "[request interrupted",
];

/// Lists top-level Claude project session files, newest first, never following
/// symlinks. Only `projects/<dir>/<session>.jsonl` is read.
pub fn iter_claude_project_files(projects_dir: &Path) -> Vec<PathBuf> {
    if !is_directory_no_symlink(projects_dir) {
        return Vec::new();
    }
    let mut files: Vec<(SystemTime, String, PathBuf)> = Vec::new();
    let mut inspected = 0usize;
    for project_entry in read_dir_entries_bounded(projects_dir) {
        if inspected >= crate::util::MAX_DIR_FILES {
            break;
        }
        inspected += 1;
        let project_path = project_entry.path();
        let Ok(file_type) = project_entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() || !file_type.is_dir() {
            continue;
        }
        if !within_depth(projects_dir, &project_path, crate::util::MAX_DIR_DEPTH) {
            continue;
        }
        for session_entry in read_dir_entries_bounded(&project_path) {
            if inspected >= crate::util::MAX_DIR_FILES {
                break;
            }
            inspected += 1;
            let session_path = session_entry.path();
            let Ok(session_type) = session_entry.file_type() else {
                continue;
            };
            if session_type.is_symlink() || !session_type.is_file() {
                continue;
            }
            if !session_path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("jsonl"))
            {
                continue;
            }
            if !within_depth(projects_dir, &session_path, crate::util::MAX_DIR_DEPTH) {
                continue;
            }
            let Ok(metadata) = fs::symlink_metadata(&session_path) else {
                continue;
            };
            if metadata.file_type().is_symlink() || !metadata.file_type().is_file() {
                continue;
            }
            let Ok(modified) = metadata.modified() else {
                continue;
            };
            files.push((
                modified,
                session_path.to_string_lossy().into_owned(),
                session_path,
            ));
        }
    }
    files.sort_by(|left, right| {
        right
            .0
            .cmp(&left.0)
            .then_with(|| right.1.cmp(&left.1))
            .then_with(|| right.2.cmp(&left.2))
    });
    files.into_iter().map(|(_, _, path)| path).collect()
}

fn user_prompt(message: &Map<String, Value>) -> Option<String> {
    match message.get("content")? {
        Value::String(text) => Some(text.clone()),
        Value::Array(blocks) => {
            let has_tool_result = blocks.iter().any(|block| {
                block
                    .as_object()
                    .and_then(|object| object.get("type"))
                    .and_then(Value::as_str)
                    == Some("tool_result")
            });
            if has_tool_result {
                return None;
            }
            let parts: Vec<&str> = blocks
                .iter()
                .filter_map(Value::as_object)
                .filter(|object| object.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|object| object.get("text").and_then(Value::as_str))
                .filter(|text| !text.is_empty())
                .collect();
            if parts.is_empty() {
                None
            } else {
                Some(parts.join("\n"))
            }
        }
        _ => None,
    }
}

struct ProjectState {
    user: Option<String>,
    parts: Vec<String>,
    sid: Option<String>,
    ts: Value,
}

fn flush_project_turn<F>(
    state: &mut ProjectState,
    path: &Path,
    project: &str,
    is_secret: &F,
    pairs: &mut Vec<SessionMessage>,
) where
    F: Fn(&str) -> bool + ?Sized,
{
    if let Some(user) = state.user.take()
        && !state.parts.is_empty()
    {
        let reply = state.parts.join("\n").trim().to_owned();
        if !reply.is_empty() && !is_secret(&user) && !is_secret(&reply) {
            let session_id = state
                .sid
                .clone()
                .filter(|session| !session.is_empty())
                .unwrap_or_else(|| {
                    path.file_stem()
                        .map_or_default(|stem| stem.to_string_lossy().into_owned())
                });
            pairs.push(SessionMessage {
                source: "claude-code".to_owned(),
                task_input: user,
                assistant_response: Some(reply),
                project: Some(project.to_owned()),
                session_id: Some(session_id),
                timestamp: Some(state.ts.clone()),
                transcript: Some("claude-projects".to_owned()),
                lineage_root: None,
            });
        }
    }
    state.user = None;
    state.parts.clear();
}

/// Reads one line into `buffer`, discarding lines longer than `cap` bytes.
///
/// Returns `Ok(None)` at end of input, `Ok(Some(true))` when a line within the
/// cap was kept, and `Ok(Some(false))` when an oversized line was skipped.
fn read_line_capped<R: BufRead>(
    reader: &mut R,
    buffer: &mut Vec<u8>,
    cap: usize,
) -> std::io::Result<Option<bool>> {
    buffer.clear();
    let mut saw_bytes = false;
    let mut too_long = false;
    loop {
        let chunk = reader.fill_buf()?;
        if chunk.is_empty() {
            if !saw_bytes {
                return Ok(None);
            }
            return Ok(Some(!too_long));
        }
        saw_bytes = true;
        let newline = chunk.iter().position(|&byte| byte == b'\n');
        let take = newline.map_or(chunk.len(), |position| position + 1);
        if !too_long {
            if buffer.len().saturating_add(take) > cap {
                too_long = true;
                buffer.clear();
            } else {
                buffer.extend_from_slice(&chunk[..take]);
            }
        }
        reader.consume(take);
        if newline.is_some() {
            return Ok(Some(!too_long));
        }
    }
}

/// Parses one Claude Code session JSONL into (user, assistant) pairs.
///
/// A new real prompt, a `sessionId` change, or a dropped (short / secret /
/// synthetic) prompt closes the current turn. Sidechain and meta records are
/// skipped; tool-result records continue the current turn. The transcript is
/// streamed line-by-line with [`MAX_LINE_BYTES`] line cap and never follows
/// symlinks.
#[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
pub fn parse_claude_project_session<F>(
    path: &Path,
    project: &str,
    is_secret: &F,
) -> Vec<SessionMessage>
where
    F: Fn(&str) -> bool + ?Sized,
{
    let Ok(metadata) = fs::symlink_metadata(path) else {
        return Vec::new();
    };
    if metadata.file_type().is_symlink() || !metadata.file_type().is_file() {
        return Vec::new();
    }
    let Ok(file) = open_bounded_file(path, crate::util::MAX_FILE_BYTES) else {
        return Vec::new();
    };
    let limited = file.take(u64_like(crate::util::MAX_FILE_BYTES).saturating_add(1));
    let mut reader = BufReader::new(limited);
    let mut pairs = Vec::new();
    let mut state = ProjectState {
        user: None,
        parts: Vec::new(),
        sid: None,
        ts: Value::String(String::new()),
    };
    let mut raw = Vec::new();
    while let Ok(Some(valid)) = read_line_capped(&mut reader, &mut raw, MAX_LINE_BYTES) {
        if !valid {
            // An oversized record hides a potential turn boundary; close the
            // open turn so a later reply cannot be attached across it.
            flush_project_turn(&mut state, path, project, is_secret, &mut pairs);
            continue;
        }
        if raw.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let Ok(line) = std::str::from_utf8(&raw) else {
            flush_project_turn(&mut state, path, project, is_secret, &mut pairs);
            continue;
        };
        let Ok(record_value) = serde_json::from_str::<Value>(line) else {
            flush_project_turn(&mut state, path, project, is_secret, &mut pairs);
            continue;
        };
        let Some(record) = record_value.as_object() else {
            flush_project_turn(&mut state, path, project, is_secret, &mut pairs);
            continue;
        };
        if record
            .get("isSidechain")
            .is_some_and(crate::util::is_truthy)
            || record.get("isMeta").is_some_and(crate::util::is_truthy)
        {
            continue;
        }
        let kind = match record.get("type") {
            Some(Value::String(value)) => value.as_str(),
            _ => continue,
        };
        if kind != "user" && kind != "assistant" {
            continue;
        }
        let sid = record
            .get("sessionId")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(str::to_owned);
        if sid.is_some() && state.sid.is_some() && sid != state.sid {
            flush_project_turn(&mut state, path, project, is_secret, &mut pairs);
        }
        let Some(message) = record.get("message").and_then(Value::as_object) else {
            continue;
        };
        if kind == "user" {
            let Some(text) = user_prompt(message) else {
                continue;
            };
            flush_project_turn(&mut state, path, project, is_secret, &mut pairs);
            if let Some(new_sid) = sid {
                state.sid = Some(new_sid);
            }
            let text = text.trim().to_owned();
            let lowered = text.to_lowercase();
            if char_count(&text) < 10
                || is_secret(&text)
                || SYNTHETIC_PREFIXES
                    .iter()
                    .any(|prefix| lowered.starts_with(*prefix))
            {
                continue;
            }
            let timestamp = match record.get("timestamp") {
                Some(Value::String(_) | Value::Number(_) | Value::Bool(_)) => record
                    .get("timestamp")
                    .cloned()
                    .unwrap_or(Value::String(String::new())),
                _ => Value::String(String::new()),
            };
            state.ts = timestamp;
            state.user = Some(text);
        } else if state.user.is_some() {
            let Some(content) = message.get("content") else {
                continue;
            };
            match content {
                Value::String(text) => {
                    let trimmed = text.trim();
                    if !trimmed.is_empty() {
                        state.parts.push(trimmed.to_owned());
                    }
                }
                Value::Array(blocks) => {
                    for block in blocks {
                        let Some(object) = block.as_object() else {
                            continue;
                        };
                        if object.get("type").and_then(Value::as_str) == Some("text")
                            && let Some(Value::String(text)) = object.get("text")
                        {
                            let trimmed = text.trim();
                            if !trimmed.is_empty() {
                                state.parts.push(trimmed.to_owned());
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    flush_project_turn(&mut state, path, project, is_secret, &mut pairs);
    pairs
}

// ── Secret pattern checks shared with external_importers ──────────────────

struct SecretPatterns {
    simple: Regex,
    assignment_prefix: Regex,
    quoted_key_prefix: Regex,
}

impl SecretPatterns {
    fn compile() -> Result<Self, regex::Error> {
        Ok(Self {
            simple: Regex::new(
                r#"(?i)(sk-ant-api\S+|sk-or-v1-\S+|sk-\S{20,}|authorization["']?\s*:\s*["']?(?:bearer|basic)\s+\S+|github_pat_\S+|gh[sr]_\S+|gho_\S+|ghp_\S+|ghu_\S+|xox[abceprs]-\S+|xapp-\S+|ntn_\S+|(?-i:ASIA[0-9A-Z]{16})|AKIA[0-9A-Z]{16}|Bearer\s+\S{20,}|-----BEGIN\s+[A-Z ]*PRIVATE\s+KEY(?:\s+BLOCK)?-----|ANTHROPIC_API_KEY|OPENAI_API_KEY|OPENROUTER_API_KEY|SLACK_BOT_TOKEN|GITHUB_TOKEN|AWS_SECRET_ACCESS_KEY|DATABASE_URL|\b(?:password|secret|client[_-]?secret|(?:access|refresh|auth|id)[_-]?token)\s*[=:]\s*\S+|\btoken\s*[=:]\s*\S{10,})"#,
            )?,
            assignment_prefix: Regex::new(
                r#"(?i)\b(?:password|secret|client[_-]?secret|(?:access|refresh|auth|id)[_-]?token)\\*["']\s*[=:]\s*"#,
            )?,
            quoted_key_prefix: Regex::new(r#"(?i)\b(?:token|api[_-]?key)\\*["']\s*[=:]\s*"#)?,
        })
    }
}

/// Compiled primary secret patterns.
///
/// A compilation failure is returned so callers can fail closed instead of
/// reporting that no secret exists.
fn secret_patterns() -> std::result::Result<&'static SecretPatterns, &'static regex::Error> {
    static PATTERNS: OnceLock<std::result::Result<SecretPatterns, regex::Error>> = OnceLock::new();
    PATTERNS.get_or_init(SecretPatterns::compile).as_ref()
}

fn assignment_lookahead_blocks(text: &str, pos: usize) -> bool {
    let Some(rest) = text.get(pos..) else {
        return false;
    };
    let bytes = rest.as_bytes();
    if bytes.len() >= 4 && bytes[..4].eq_ignore_ascii_case(b"null") {
        let after = &rest[4..];
        let trimmed = after.trim_start();
        if trimmed.is_empty() {
            return true;
        }
        if let Some(first) = trimmed.chars().next()
            && matches!(first, ',' | '}' | ']')
        {
            return true;
        }
    }
    let mut slash_count = 0usize;
    while bytes.get(slash_count) == Some(&b'\\') {
        slash_count += 1;
    }
    if let Some(&quote) = bytes.get(slash_count)
        && (quote == b'"' || quote == b'\'')
    {
        let capture_end = slash_count + 1;
        let capture = &rest[..capture_end];
        if rest[capture_end..].starts_with(capture) {
            return true;
        }
    }
    false
}

fn quoted_key_alternative_b(text: &str, pos: usize) -> bool {
    let mut count = 0usize;
    for character in text[pos..].chars() {
        if character.is_whitespace() || matches!(character, '"' | '\'' | '\\' | ',' | '}' | ']') {
            break;
        }
        count += 1;
        if count >= 10 {
            return true;
        }
    }
    false
}

fn quoted_unit_branch1(
    text: &str,
    cursor: usize,
    slash_count: usize,
    quote: char,
) -> Option<usize> {
    let bytes = text.as_bytes();
    for offset in 0..slash_count {
        if bytes.get(cursor + offset) != Some(&b'\\') {
            return None;
        }
    }
    let backslash_pos = cursor + slash_count;
    if bytes.get(backslash_pos) != Some(&b'\\') {
        return None;
    }
    let inner = backslash_pos + 1;
    let mut matches_slashes = true;
    for offset in 0..slash_count {
        if bytes.get(inner + offset) != Some(&b'\\') {
            matches_slashes = false;
            break;
        }
    }
    if matches_slashes
        && let Some(&next) = bytes.get(inner + slash_count)
        && (char::from(next) == quote || next == b'\\')
    {
        return Some(inner + slash_count + 1);
    }
    if let Some(&prefix) = bytes.get(inner)
        && (prefix == b'u' || prefix == b'U')
    {
        let hex_start = inner + 1;
        let mut valid = true;
        for offset in 0..4 {
            match bytes.get(hex_start + offset) {
                Some(byte) if byte.is_ascii_hexdigit() => {}
                _ => {
                    valid = false;
                    break;
                }
            }
        }
        if valid {
            return Some(hex_start + 4);
        }
    }
    if let Some(character) = text.get(inner..).and_then(|rest| rest.chars().next())
        && !matches!(character, 'u' | 'U' | '\\' | '"' | '\'')
    {
        return Some(inner + character.len_utf8());
    }
    None
}

fn quoted_unit_branch2(text: &str, cursor: usize, quote: char) -> Option<usize> {
    let character = text.get(cursor..)?.chars().next()?;
    if character == quote || character == '\\' {
        return None;
    }
    Some(cursor + character.len_utf8())
}

fn quoted_key_alternative_a(text: &str, pos: usize) -> bool {
    let bytes = text.as_bytes();
    let mut slash_count = 0usize;
    while bytes.get(pos + slash_count) == Some(&b'\\') {
        slash_count += 1;
    }
    let Some(&quote_byte) = bytes.get(pos + slash_count) else {
        return false;
    };
    if quote_byte != b'"' && quote_byte != b'\'' {
        return false;
    }
    let quote = char::from(quote_byte);
    let mut cursor = pos + slash_count + 1;
    for _ in 0..10 {
        if let Some(next) = quoted_unit_branch1(text, cursor, slash_count, quote) {
            cursor = next;
        } else if let Some(next) = quoted_unit_branch2(text, cursor, quote) {
            cursor = next;
        } else {
            return false;
        }
    }
    true
}

/// Reports whether text matches the primary secret pattern set, including
/// quoted and JSON-escaped credential assignments. Extra formats are checked by
/// [`contains_extra_secret`]. An unavailable pattern set is treated as a match
/// (fail closed).
pub fn contains_primary_secret(text: &str) -> bool {
    let Ok(patterns) = secret_patterns() else {
        return true;
    };
    if patterns.simple.is_match(text) {
        return true;
    }
    for matched in patterns.assignment_prefix.find_iter(text) {
        let pos = matched.end();
        if pos >= text.len() {
            continue;
        }
        let Some(first) = text[pos..].chars().next() else {
            continue;
        };
        if first.is_whitespace() {
            continue;
        }
        if !assignment_lookahead_blocks(text, pos) {
            return true;
        }
    }
    for matched in patterns.quoted_key_prefix.find_iter(text) {
        let pos = matched.end();
        if pos >= text.len() {
            continue;
        }
        if quoted_key_alternative_a(text, pos) || quoted_key_alternative_b(text, pos) {
            return true;
        }
    }
    false
}
