//! Import session data from external session logs into golden eval datasets.
//!
//! Ports `evolution.core.external_importers`: secret detection and filtering,
//! Claude Code history and project transcript importers, GitHub Copilot session
//! importers, Hermes Agent SQLite/JSON importers, relevance filtering and
//! ranking, provenance writing, and skill loading.

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use crate::session_import::SessionMessage;
use hermes_evolve_core::PyRandom;
use hermes_evolve_core::digest::sha256_hex;
use hermes_evolve_text::frontmatter::split_lines;
use regex::Regex;
use rusqlite::types::{Value as SqlValue, ValueRef};
use rusqlite::{Connection, OpenFlags, OptionalExtension};
use serde::Deserialize;
use serde_json::{Map, Value};

pub use crate::dataset_builder::{
    EvalDataset, EvalExample, MAX_JSON_RETRY_ATTEMPTS, MAX_JSON_SCAN_BYTES, task_vote_key,
};
use crate::error::{IngestError, Result};
use crate::pyjson;
use crate::session_import::contains_primary_secret;
use crate::util::{
    MAX_FILE_BYTES, MAX_SKILL_BYTES, byte_prefix, char_count, char_prefix, is_directory_no_symlink,
    is_regular_file_no_symlink, is_regular_file_no_untrusted_symlink,
    is_regular_file_no_untrusted_symlink_with, is_truthy, json_usize, prefix_string,
    python_str_value, read_bounded_bytes, read_bounded_string, read_dir_entries_bounded,
    strip_control_characters, within_depth,
};

pub use crate::session_import::{
    SkillRanker, contains_extra_secret, group_key, iter_claude_project_files, normalize_prompt,
    parse_claude_project_session, provenance_record, saved_task, scrub_for_dataset,
};

/// Valid difficulty labels accepted from judge output.
pub const VALID_DIFFICULTIES: [&str; 3] = ["easy", "medium", "hard"];

/// Minimum examples recommended for a meaningful train/val/holdout split.
pub const MIN_DATASET_SIZE: usize = 3;

/// Maximum bytes accepted from one SQLite text or blob cell (4 MiB).
pub const MAX_SQLITE_CELL_BYTES: usize = 4 * 1024 * 1024;

/// Maximum SQLite session or result rows examined in one import.
pub const MAX_SQLITE_ROWS: usize = 500_000;

// ── Secret Detection ──────────────────────────────────────────────────────

/// Reports whether `text` contains a potential API key, token, or credential.
pub fn contains_secret(text: &str) -> bool {
    contains_primary_secret(text) || contains_extra_secret(text)
}

/// Normalized fields ready to become an evaluation example.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedEvalExample {
    /// Prompt, capped at 2,000 code points.
    pub task_input: String,
    /// Stripped rubric text.
    pub expected_behavior: String,
    /// One of `easy`, `medium`, `hard`.
    pub difficulty: String,
    /// Non-empty category, defaulting to `general`.
    pub category: String,
}

/// Validates and normalizes fields before creating an [`EvalExample`].
pub fn validate_eval_example(
    task_input: Option<&str>,
    expected_behavior: Option<&str>,
    difficulty: Option<&str>,
    category: Option<&str>,
) -> Option<ValidatedEvalExample> {
    let task_input = strip_control_characters(task_input?);
    let task_trimmed = task_input.trim();
    if task_trimmed.is_empty() {
        return None;
    }
    let expected_behavior = strip_control_characters(expected_behavior?);
    let expected_trimmed = expected_behavior.trim();
    if expected_trimmed.is_empty() {
        return None;
    }
    if contains_secret(task_trimmed) || contains_secret(expected_trimmed) {
        return None;
    }
    let difficulty = match difficulty {
        Some(value) => {
            let normalized = strip_control_characters(value).trim().to_lowercase();
            if VALID_DIFFICULTIES.contains(&normalized.as_str()) {
                normalized
            } else {
                "medium".to_owned()
            }
        }
        None => "medium".to_owned(),
    };
    let category_trimmed = category.map_or_else(String::new, |value| {
        strip_control_characters(value).trim().to_owned()
    });
    if contains_secret(&category_trimmed) {
        return None;
    }
    let category = if category_trimmed.is_empty() {
        "general".to_owned()
    } else {
        category_trimmed
    };
    Some(ValidatedEvalExample {
        task_input: prefix_string(&scrub_for_dataset(task_trimmed), 2000),
        expected_behavior: scrub_for_dataset(expected_trimmed),
        difficulty,
        category: scrub_for_dataset(&category),
    })
}

/// Original heuristic relevance strength (0 = no signal).
pub fn relevance_score(text: &str, skill_name: &str, skill_text: &str) -> i64 {
    let text_lower = text.to_lowercase();
    let skill_lower = skill_name.to_lowercase().replace(['-', '_'], " ");
    let mut score = 0i64;
    if text_lower.contains(&skill_lower) {
        score += 10;
    }
    for word in skill_lower.split_whitespace() {
        if char_count(word) > 3 && text_lower.contains(word) {
            score += 3;
        }
    }
    let skill_prefix = char_prefix(skill_text, 500).to_lowercase();
    let mut skill_keywords: BTreeSet<String> = BTreeSet::new();
    for word in skill_prefix.split_whitespace() {
        let cleaned: String = word.chars().filter(char::is_ascii_lowercase).collect();
        if char_count(&cleaned) > 4 {
            skill_keywords.insert(cleaned);
        }
    }
    let cleaned_text: String = text_lower
        .chars()
        .filter(|character| character.is_ascii_lowercase() || character.is_whitespace())
        .collect();
    let message_words: BTreeSet<String> =
        cleaned_text.split_whitespace().map(str::to_owned).collect();
    let overlap = message_words.intersection(&skill_keywords).count();
    if overlap >= 2 {
        score += i64::try_from(overlap).unwrap_or(i64::MAX);
    }
    score
}

/// Cheap heuristic pre-filter reporting whether a message relates to a skill.
pub fn is_relevant_to_skill(text: &str, skill_name: &str, skill_text: &str) -> bool {
    relevance_score(text, skill_name, skill_text) > 0
}

// ── Importers ─────────────────────────────────────────────────────────────

fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .filter(|value| !value.is_empty())
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map_or_else(|| PathBuf::from("~"), PathBuf::from)
}

fn expand_user_path(value: &str) -> PathBuf {
    if value == "~" {
        return home_dir();
    }
    if let Some(rest) = value.strip_prefix("~/") {
        return home_dir().join(rest);
    }
    PathBuf::from(value)
}

/// Resolves `$HERMES_HOME` or `~/.hermes`.
pub fn hermes_home() -> PathBuf {
    match std::env::var("HERMES_HOME") {
        Ok(value) if !value.is_empty() => expand_user_path(&value),
        _ => home_dir().join(".hermes"),
    }
}

/// Imports user prompts from Claude Code history and optional project transcripts.
#[derive(Debug, Clone)]
pub struct ClaudeCodeImporter {
    /// Path to `~/.claude/history.jsonl`.
    pub history_path: PathBuf,
    /// Directory holding project transcript folders.
    pub projects_dir: PathBuf,
    /// Default opt-in state for project transcripts.
    pub include_projects: bool,
}

impl Default for ClaudeCodeImporter {
    fn default() -> Self {
        let home = home_dir();
        Self {
            history_path: home.join(".claude").join("history.jsonl"),
            projects_dir: home.join(".claude").join("projects"),
            include_projects: false,
        }
    }
}

impl ClaudeCodeImporter {
    /// Creates an importer with explicit history and projects paths.
    pub fn new(history_path: impl Into<PathBuf>, projects_dir: impl Into<PathBuf>) -> Self {
        Self {
            history_path: history_path.into(),
            projects_dir: projects_dir.into(),
            include_projects: false,
        }
    }

    /// Sets the default opt-in state for project transcripts.
    #[must_use]
    pub fn with_include_projects(mut self, include_projects: bool) -> Self {
        self.include_projects = include_projects;
        self
    }

    /// Reads user messages from Claude Code history.
    pub fn extract_messages(
        &self,
        limit: usize,
        include_projects: Option<bool>,
    ) -> Vec<SessionMessage> {
        let include_projects = include_projects.unwrap_or(self.include_projects);
        if !include_projects {
            return self.extract_history(limit);
        }
        let mut pairs = self.extract_project_pairs(limit);
        if limit != 0 && pairs.len() >= limit {
            pairs.truncate(limit);
            return pairs;
        }
        let seen: HashSet<(Option<String>, String)> = pairs
            .iter()
            .map(|pair| (pair.session_id.clone(), normalize_prompt(&pair.task_input)))
            .collect();
        for message in self.extract_history(0) {
            let key = (
                message.session_id.clone(),
                normalize_prompt(&message.task_input),
            );
            if seen.contains(&key) {
                continue;
            }
            pairs.push(message);
            if limit != 0 && pairs.len() >= limit {
                break;
            }
        }
        pairs
    }

    /// Returns (prompt, reply) pairs from project transcripts, newest first.
    pub fn extract_project_pairs(&self, limit: usize) -> Vec<SessionMessage> {
        let mut pairs = Vec::new();
        for path in iter_claude_project_files(&self.projects_dir) {
            let project = path
                .parent()
                .and_then(|parent| parent.file_name())
                .map_or_default(|name| name.to_string_lossy().into_owned());
            pairs.extend(parse_claude_project_session(
                &path,
                &project,
                &contains_secret,
            ));
            if limit != 0 && pairs.len() >= limit {
                pairs.truncate(limit);
                return pairs;
            }
        }
        pairs
    }

    /// Reads user prompts from the flat Claude Code history log.
    pub fn extract_history(&self, limit: usize) -> Vec<SessionMessage> {
        if !is_regular_file_no_symlink(&self.history_path) {
            return Vec::new();
        }
        let Ok(bytes) = read_bounded_bytes(&self.history_path, MAX_FILE_BYTES) else {
            return Vec::new();
        };
        let text = String::from_utf8_lossy(&bytes);
        let mut messages = Vec::new();
        for line in split_lines(&text) {
            if line.trim().is_empty() {
                continue;
            }
            let Ok(entry_value) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            let Some(entry) = entry_value.as_object() else {
                continue;
            };
            let display = match entry.get("display") {
                Some(Value::String(value)) => value.as_str(),
                _ => continue,
            };
            if char_count(display) < 10 {
                continue;
            }
            if contains_secret(display) {
                continue;
            }
            let project = match entry.get("project") {
                None => Some(String::new()),
                Some(Value::Null) => None,
                Some(Value::String(value)) => Some(value.clone()),
                Some(other) => Some(python_str_value(other)),
            };
            let session_id = match entry.get("sessionId") {
                None => Some(String::new()),
                Some(Value::String(value)) => Some(value.clone()),
                Some(Value::Number(number)) if number.is_i64() || number.is_u64() => {
                    Some(number.to_string())
                }
                Some(Value::Bool(flag)) => Some(if *flag {
                    "True".to_owned()
                } else {
                    "False".to_owned()
                }),
                _ => None,
            };
            let timestamp = Some(
                entry
                    .get("timestamp")
                    .cloned()
                    .unwrap_or(Value::from(0_i64)),
            );
            messages.push(SessionMessage {
                source: "claude-code".to_owned(),
                task_input: display.to_owned(),
                assistant_response: None,
                project,
                session_id,
                timestamp,
                transcript: None,
                lineage_root: None,
            });
            if limit != 0 && messages.len() >= limit {
                break;
            }
        }
        messages
    }
}

/// Imports conversations from GitHub Copilot session events.
#[derive(Debug, Clone)]
pub struct CopilotImporter {
    /// Path to `~/.copilot/session-state`.
    pub session_dir: PathBuf,
}

impl Default for CopilotImporter {
    fn default() -> Self {
        Self {
            session_dir: home_dir().join(".copilot").join("session-state"),
        }
    }
}

impl CopilotImporter {
    /// Creates an importer rooted at an explicit session-state directory.
    pub fn new(session_dir: impl Into<PathBuf>) -> Self {
        Self {
            session_dir: session_dir.into(),
        }
    }

    /// Reads user/assistant message pairs from Copilot sessions.
    pub fn extract_messages(&self, limit: usize) -> Vec<SessionMessage> {
        if !is_directory_no_symlink(&self.session_dir) {
            return Vec::new();
        }
        let mut event_files = Vec::new();
        for entry in read_dir_entries_bounded(&self.session_dir) {
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if file_type.is_symlink() || !file_type.is_dir() {
                continue;
            }
            let session_path = entry.path();
            let events_path = session_path.join("events.jsonl");
            if !is_regular_file_no_symlink(&events_path) {
                continue;
            }
            if !within_depth(&self.session_dir, &events_path, crate::util::MAX_DIR_DEPTH) {
                continue;
            }
            event_files.push(events_path);
        }
        event_files.sort();
        let mut messages = Vec::new();
        for events_path in event_files {
            let parent = events_path.parent().unwrap_or(Path::new(""));
            let session_id = parent
                .file_name()
                .map_or_default(|name| name.to_string_lossy().into_owned());
            let project = read_copilot_workspace(&parent.join("workspace.yaml"));
            messages.extend(parse_copilot_events(&events_path, &session_id, &project));
            if limit != 0 && messages.len() >= limit {
                messages.truncate(limit);
                break;
            }
        }
        messages
    }
}

/// Extracts `cwd` from a Copilot `workspace.yaml` file.
pub fn read_copilot_workspace(workspace_path: &Path) -> String {
    if !is_regular_file_no_symlink(workspace_path) {
        return String::new();
    }
    let Ok(text) = read_bounded_string(workspace_path, MAX_FILE_BYTES) else {
        return String::new();
    };
    for line in text.split('\n') {
        if line.starts_with("cwd:") {
            return line
                .split_once(':')
                .map_or_else(String::new, |(_, rest)| rest.trim().to_owned());
        }
    }
    String::new()
}

fn copilot_pair(session_id: &str, project: &str, user: &str, assistant: &str) -> SessionMessage {
    SessionMessage {
        source: "copilot".to_owned(),
        task_input: user.to_owned(),
        assistant_response: Some(assistant.to_owned()),
        project: Some(project.to_owned()),
        session_id: Some(session_id.to_owned()),
        timestamp: None,
        transcript: None,
        lineage_root: None,
    }
}

/// Parses a single Copilot `events.jsonl` into user/assistant pairs.
pub fn parse_copilot_events(
    events_path: &Path,
    session_id: &str,
    project: &str,
) -> Vec<SessionMessage> {
    if !is_regular_file_no_symlink(events_path) {
        return Vec::new();
    }
    let Ok(text) = read_bounded_string(events_path, MAX_FILE_BYTES) else {
        return Vec::new();
    };
    let mut pairs = Vec::new();
    let mut current_user = String::new();
    let mut current_assistant = String::new();
    let mut aborted = false;
    for line in split_lines(&text) {
        if line.trim().is_empty() {
            continue;
        }
        let Ok(event_value) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let Some(event) = event_value.as_object() else {
            aborted = true;
            break;
        };
        let event_type = event.get("type").and_then(Value::as_str).unwrap_or("");
        if event_type == "user.message" {
            if !current_user.is_empty()
                && !current_assistant.is_empty()
                && !contains_secret(&current_user)
                && !contains_secret(&current_assistant)
            {
                pairs.push(copilot_pair(
                    session_id,
                    project,
                    &current_user,
                    &current_assistant,
                ));
            }
            let content = match event.get("data") {
                None => String::new(),
                Some(Value::Object(data)) => match data.get("content") {
                    Some(Value::String(value)) => value.clone(),
                    _ => String::new(),
                },
                Some(_) => {
                    aborted = true;
                    break;
                }
            };
            current_user = content;
            current_assistant = String::new();
        } else if event_type == "assistant.message" {
            let content = match event.get("data") {
                None => String::new(),
                Some(Value::Object(data)) => match data.get("content") {
                    Some(Value::String(value)) => value.clone(),
                    _ => String::new(),
                },
                Some(_) => {
                    aborted = true;
                    break;
                }
            };
            if !content.is_empty() && !current_user.is_empty() {
                if current_assistant.is_empty() {
                    current_assistant = content;
                } else {
                    current_assistant.push('\n');
                    current_assistant.push_str(&content);
                }
            }
        }
    }
    if !aborted
        && !current_user.is_empty()
        && !current_assistant.is_empty()
        && !contains_secret(&current_user)
        && !contains_secret(&current_assistant)
    {
        pairs.push(copilot_pair(
            session_id,
            project,
            &current_user,
            &current_assistant,
        ));
    }
    pairs
}

/// Resolves a verified SQLite leaf beneath a canonical, symlink-free parent.
///
/// The original path must first be a regular non-symlink file whose existing
/// ancestors are trusted by the supplied predicate. The parent directory is
/// then canonicalized, which resolves the root-owned macOS `/var`, `/tmp`, and
/// `/etc` links, and the joined leaf is re-checked as a regular non-symlink
/// file before SQLite opens it with `SQLITE_OPEN_NOFOLLOW`.
fn resolve_sqlite_nofollow_path(path: &Path) -> Option<PathBuf> {
    resolve_sqlite_nofollow_path_with(path, hermes_evolve_core::fs::is_trusted_os_symlink)
}

/// Trust-injectable form of [`resolve_sqlite_nofollow_path`] for unit tests.
fn resolve_sqlite_nofollow_path_with(
    path: &Path,
    is_trusted: impl Fn(&Path, bool) -> bool,
) -> Option<PathBuf> {
    if !is_regular_file_no_untrusted_symlink_with(path, is_trusted) {
        return None;
    }
    let file_name = path.file_name()?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let canonical_parent = fs::canonicalize(parent).ok()?;
    if !is_directory_no_symlink(&canonical_parent) {
        return None;
    }
    let open_path = canonical_parent.join(file_name);
    let resolved = fs::symlink_metadata(&open_path).ok()?;
    let resolved_type = resolved.file_type();
    if resolved_type.is_symlink() || !resolved_type.is_file() {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let original = fs::symlink_metadata(path).ok()?;
        if original.dev() != resolved.dev() || original.ino() != resolved.ino() {
            return None;
        }
    }
    Some(open_path)
}

/// Imports conversations from Hermes Agent session history.
#[derive(Debug, Clone)]
pub struct HermesSessionImporter {
    /// Override for the legacy per-session JSON directory.
    pub session_dir: Option<PathBuf>,
    /// Override for the SQLite `state.db` path.
    pub state_db: Option<PathBuf>,
    /// Session sources excluded from import.
    pub excluded_sources: Vec<String>,
    /// Maximum newest sessions scanned in `state.db`.
    pub max_sessions: usize,
}

impl Default for HermesSessionImporter {
    fn default() -> Self {
        Self {
            session_dir: None,
            state_db: None,
            excluded_sources: vec!["subagent".to_owned(), "cron".to_owned()],
            max_sessions: 2000,
        }
    }
}

impl HermesSessionImporter {
    /// Creates an importer with default paths and exclusions.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets an explicit `state.db` path.
    #[must_use]
    pub fn with_state_db(mut self, path: impl Into<PathBuf>) -> Self {
        self.state_db = Some(path.into());
        self
    }

    /// Sets an explicit legacy JSON directory.
    #[must_use]
    pub fn with_session_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.session_dir = Some(path.into());
        self
    }

    /// Sets the excluded session sources.
    #[must_use]
    pub fn with_excluded_sources(mut self, sources: Vec<String>) -> Self {
        self.excluded_sources = sources;
        self
    }

    /// Sets the newest-session scan cap for `state.db`.
    #[must_use]
    pub fn with_max_sessions(mut self, max_sessions: usize) -> Self {
        self.max_sessions = max_sessions;
        self
    }

    /// Resolves the `state.db` path, preferring an explicit override.
    pub fn state_db_path(&self) -> PathBuf {
        self.state_db
            .clone()
            .unwrap_or_else(|| hermes_home().join("state.db"))
    }

    /// Resolves the legacy JSON directory.
    pub fn legacy_dir(&self) -> PathBuf {
        self.session_dir
            .clone()
            .unwrap_or_else(|| hermes_home().join("sessions"))
    }

    /// Reads user/assistant pairs, newest sessions first.
    pub fn extract_messages(&self, limit: usize) -> Vec<SessionMessage> {
        let db_path = self.state_db_path();
        if is_regular_file_no_untrusted_symlink(&db_path) {
            return self.extract_from_state_db(&db_path, limit);
        }
        if self.state_db.is_some() && self.session_dir.is_none() {
            return Vec::new();
        }
        if fs::symlink_metadata(&db_path).is_ok() {
            return Vec::new();
        }
        self.extract_from_json(limit)
    }

    /// Reads pairs from the SQLite store read-only; errors yield no messages.
    ///
    /// The leaf and every existing ancestor are verified before the open and
    /// again afterwards through the shared trusted-symlink walker, so only the
    /// root-owned macOS operating-system links `/var`, `/tmp`, and `/etc` may
    /// appear as strict ancestors. The verified parent is canonicalized after
    /// the walk, which resolves those trusted links, and the leaf is opened
    /// with `SQLITE_OPEN_NOFOLLOW`; SQLite therefore sees a symlink-free parent
    /// while the kernel still refuses a leaf swapped for a symlink.
    pub fn extract_from_state_db(&self, db_path: &Path, limit: usize) -> Vec<SessionMessage> {
        let Some(open_path) = resolve_sqlite_nofollow_path(db_path) else {
            return Vec::new();
        };
        let messages = self
            .extract_from_state_db_inner(&open_path, limit)
            .unwrap_or_default();
        if is_regular_file_no_untrusted_symlink(db_path) && is_regular_file_no_symlink(&open_path) {
            messages
        } else {
            Vec::new()
        }
    }

    #[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
    fn extract_from_state_db_inner(
        &self,
        open_path: &Path,
        limit: usize,
    ) -> rusqlite::Result<Vec<SessionMessage>> {
        let conn = Connection::open_with_flags(
            open_path,
            // The parent is canonical, so the no-follow flag still refuses a
            // leaf symlink swapped in after resolution without rejecting the
            // trusted macOS operating-system ancestor links.
            OpenFlags::SQLITE_OPEN_READ_ONLY
                | OpenFlags::SQLITE_OPEN_NO_MUTEX
                | OpenFlags::SQLITE_OPEN_NOFOLLOW,
        )?;
        conn.busy_timeout(Duration::from_secs(10))?;
        conn.execute_batch("BEGIN")?;
        let session_columns = table_columns(&conn, "sessions")?;
        let message_columns = table_columns(&conn, "messages")?;
        let mut where_clauses = Vec::new();
        let mut params: Vec<SqlValue> = Vec::new();
        let source_column = if session_columns.contains("source") {
            Some("source")
        } else if session_columns.contains("platform") {
            Some("platform")
        } else {
            None
        };
        if let Some(column) = source_column
            && !self.excluded_sources.is_empty()
        {
            let placeholders = vec!["?"; self.excluded_sources.len()].join(",");
            where_clauses.push(format!("COALESCE({column}, '') NOT IN ({placeholders})"));
            for source in &self.excluded_sources {
                params.push(SqlValue::Text(source.clone()));
            }
        }
        let order = if session_columns.contains("started_at") {
            "started_at DESC"
        } else if session_columns.contains("created_at") {
            "created_at DESC, rowid DESC"
        } else {
            "rowid DESC"
        };
        let mut sql = String::from("SELECT id FROM sessions");
        if !where_clauses.is_empty() {
            sql.push_str(" WHERE ");
            sql.push_str(&where_clauses.join(" AND "));
        }
        sql.push_str(" ORDER BY ");
        sql.push_str(order);
        sql.push_str(" LIMIT ?");
        let session_limit = self.max_sessions.min(MAX_SQLITE_ROWS);
        params.push(SqlValue::Integer(
            i64::try_from(session_limit).unwrap_or(i64::MAX),
        ));
        let session_ids: Vec<SqlValue> = {
            let mut statement = conn.prepare(&sql)?;
            let mapped = statement.query_map(rusqlite::params_from_iter(params), |row| {
                Ok(value_ref_to_sql_bounded(row.get_ref(0)?))
            })?;
            let mut ids = Vec::new();
            for id in mapped {
                let Some(id) = id? else {
                    continue;
                };
                ids.push(id);
                if ids.len() >= MAX_SQLITE_ROWS {
                    break;
                }
            }
            ids
        };
        let calls_column = if message_columns.contains("tool_calls") {
            "tool_calls"
        } else if message_columns.contains("tool_calls_json") {
            "tool_calls_json"
        } else {
            "NULL"
        };
        let mut message_sql = format!(
            "SELECT role, content, {calls_column} FROM messages WHERE session_id = ? AND role IN ('user', 'assistant')"
        );
        if message_columns.contains("active") {
            message_sql.push_str(" AND active = 1");
        }
        if message_columns.contains("seq") {
            message_sql.push_str(" ORDER BY seq ASC, id ASC");
        } else {
            message_sql.push_str(" ORDER BY id");
        }
        let has_parent = session_columns.contains("parent_session_id");
        let mut roots: HashMap<String, String> = HashMap::new();
        let mut messages: Vec<SessionMessage> = Vec::new();
        let mut message_statement = conn.prepare(&message_sql)?;
        for session_id in session_ids {
            if limit != 0 && messages.len() >= limit {
                break;
            }
            let session_key = sqlite_value_to_session_key(&session_id);
            let remaining = if limit != 0 {
                limit.saturating_sub(messages.len())
            } else {
                0
            };
            let mut pairer = TurnPairer::new(&session_key, remaining);
            {
                let mapped = message_statement.query_map(
                    rusqlite::params_from_iter(std::iter::once(session_id.clone())),
                    |row| {
                        let Some(role) = decode_role_ref(row.get_ref(0)?) else {
                            return Ok(None);
                        };
                        let Some(content) = decode_content_ref(row.get_ref(1)?) else {
                            return Ok(None);
                        };
                        let Some(calls) = decode_json_value_ref(row.get_ref(2)?) else {
                            return Ok(None);
                        };
                        Ok(Some(TurnRow {
                            role,
                            content,
                            tool_calls: Some(calls),
                        }))
                    },
                )?;
                let mut seen_message_rows = 0usize;
                for row in mapped {
                    seen_message_rows = seen_message_rows.saturating_add(1);
                    if seen_message_rows > MAX_SQLITE_ROWS {
                        break;
                    }
                    let Some(row) = row? else {
                        continue;
                    };
                    pairer.push_row(&row);
                    if pairer.is_full() {
                        break;
                    }
                }
            }
            let mut pairs = pairer.finish();
            if !pairs.is_empty() && has_parent {
                let root = lineage_root(&conn, &session_id, &mut roots)?;
                if root != session_key {
                    for pair in &mut pairs {
                        pair.lineage_root = Some(root.clone());
                    }
                }
            }
            messages.extend(pairs);
            if limit != 0 && messages.len() >= limit {
                break;
            }
        }
        Ok(messages)
    }

    /// Reads pairs from the legacy per-session JSON layout, newest first.
    pub fn extract_from_json(&self, limit: usize) -> Vec<SessionMessage> {
        let legacy = self.legacy_dir();
        if !is_directory_no_symlink(&legacy) {
            return Vec::new();
        }
        let mut files: Vec<(SystemTime, PathBuf)> = Vec::new();
        for entry in read_dir_entries_bounded(&legacy) {
            let path = entry.path();
            if !path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("json"))
            {
                continue;
            }
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if file_type.is_symlink() || !file_type.is_file() {
                continue;
            }
            let Ok(metadata) = fs::symlink_metadata(&path) else {
                continue;
            };
            if metadata.file_type().is_symlink() || !metadata.file_type().is_file() {
                continue;
            }
            let Ok(modified) = metadata.modified() else {
                continue;
            };
            files.push((modified, path));
        }
        files.sort_by(|left, right| right.0.cmp(&left.0).then_with(|| left.1.cmp(&right.1)));
        let mut messages = Vec::new();
        for (_, session_file) in files {
            if !is_regular_file_no_symlink(&session_file) {
                continue;
            }
            let Ok(text) = read_bounded_string(&session_file, MAX_FILE_BYTES) else {
                continue;
            };
            let Ok(data_value) = serde_json::from_str::<Value>(&text) else {
                continue;
            };
            let Some(data) = data_value.as_object() else {
                continue;
            };
            if let Some(Value::String(source)) = data.get("source")
                && self
                    .excluded_sources
                    .iter()
                    .any(|excluded| excluded == source)
            {
                continue;
            }
            let Some(Value::Array(message_list)) = data.get("messages") else {
                continue;
            };
            if message_list.is_empty() {
                continue;
            }
            let stem = session_file
                .file_stem()
                .map_or_default(|stem| stem.to_string_lossy().into_owned());
            let session_id = match data.get("session_id") {
                Some(value) if is_truthy(value) => python_str_value(value),
                _ => stem,
            };
            let mut rows = Vec::new();
            for message in message_list {
                let Some(object) = message.as_object() else {
                    continue;
                };
                let role = match object.get("role") {
                    Some(Value::String(role)) => role.clone(),
                    _ => String::new(),
                };
                let content = object
                    .get("content")
                    .cloned()
                    .unwrap_or(Value::String(String::new()));
                let tool_calls = Some(object.get("tool_calls").cloned().unwrap_or(Value::Null));
                rows.push(TurnRow {
                    role,
                    content,
                    tool_calls,
                });
            }
            let remaining = if limit != 0 {
                limit.saturating_sub(messages.len())
            } else {
                0
            };
            messages.extend(pair_turns(rows, &session_id, remaining));
            if limit != 0 && messages.len() >= limit {
                break;
            }
        }
        messages
    }
}

fn table_columns(conn: &Connection, table: &str) -> rusqlite::Result<HashSet<String>> {
    let sql = format!("PRAGMA table_info({table})");
    let mut statement = conn.prepare(&sql)?;
    let mapped = statement.query_map(
        rusqlite::params_from_iter(std::iter::empty::<SqlValue>()),
        |row| {
            let column: String = row.get(1)?;
            Ok(column)
        },
    )?;
    let mut columns = HashSet::new();
    for column in mapped {
        columns.insert(column?);
    }
    Ok(columns)
}

fn value_ref_within_cell_limit(value: ValueRef<'_>) -> bool {
    match value {
        ValueRef::Text(bytes) | ValueRef::Blob(bytes) => bytes.len() <= MAX_SQLITE_CELL_BYTES,
        ValueRef::Null | ValueRef::Integer(_) | ValueRef::Real(_) => true,
    }
}

fn value_ref_to_sql_bounded(value: ValueRef<'_>) -> Option<SqlValue> {
    if !value_ref_within_cell_limit(value) {
        return None;
    }
    Some(match value {
        ValueRef::Null => SqlValue::Null,
        ValueRef::Integer(number) => SqlValue::Integer(number),
        ValueRef::Real(number) => SqlValue::Real(number),
        ValueRef::Text(bytes) => SqlValue::Text(String::from_utf8_lossy(bytes).into_owned()),
        ValueRef::Blob(bytes) => SqlValue::Blob(bytes.to_vec()),
    })
}

fn decode_role_ref(value: ValueRef<'_>) -> Option<String> {
    if !value_ref_within_cell_limit(value) {
        return None;
    }
    Some(match value {
        ValueRef::Text(bytes) => String::from_utf8_lossy(bytes).into_owned(),
        _ => String::new(),
    })
}

fn decode_content_ref(value: ValueRef<'_>) -> Option<Value> {
    if !value_ref_within_cell_limit(value) {
        return None;
    }
    Some(match value {
        ValueRef::Text(bytes) => {
            let text = String::from_utf8_lossy(bytes);
            if text.starts_with(JSON_ENVELOPE_PREFIX) {
                let rest = text.get(JSON_ENVELOPE_PREFIX.len()..).unwrap_or("");
                serde_json::from_str(rest).unwrap_or(Value::Null)
            } else {
                Value::String(text.into_owned())
            }
        }
        ValueRef::Blob(bytes) => {
            if bytes.is_empty() {
                Value::Array(Vec::new())
            } else {
                Value::Array(vec![Value::Null])
            }
        }
        ValueRef::Null => Value::Null,
        ValueRef::Integer(number) => Value::from(number),
        ValueRef::Real(number) => {
            serde_json::Number::from_f64(number).map_or(Value::Null, Value::Number)
        }
    })
}

fn decode_json_value_ref(value: ValueRef<'_>) -> Option<Value> {
    if !value_ref_within_cell_limit(value) {
        return None;
    }
    Some(match value {
        ValueRef::Null => Value::Null,
        ValueRef::Integer(number) => Value::from(number),
        ValueRef::Real(number) => {
            serde_json::Number::from_f64(number).map_or(Value::Null, Value::Number)
        }
        ValueRef::Text(bytes) => Value::String(String::from_utf8_lossy(bytes).into_owned()),
        ValueRef::Blob(bytes) => {
            if bytes.is_empty() {
                Value::Array(Vec::new())
            } else {
                Value::Array(vec![Value::Null])
            }
        }
    })
}

fn python_float_str(value: f64) -> String {
    let text = value.to_string();
    if text.contains('.') || text.contains('e') || text.contains('E') {
        text
    } else {
        format!("{text}.0")
    }
}

fn sqlite_value_to_session_key(value: &SqlValue) -> String {
    match value {
        SqlValue::Text(text) => text.clone(),
        SqlValue::Integer(number) => number.to_string(),
        SqlValue::Real(number) => python_float_str(*number),
        SqlValue::Null | SqlValue::Blob(_) => String::new(),
    }
}

const JSON_ENVELOPE_PREFIX: &str = "\0json:";

/// Undoes Hermes' `\0json:` storage envelope once; malformed payloads become null.
pub fn decode_sqlite_content(value: &Value) -> Value {
    if let Value::String(text) = value
        && let Some(rest) = text.strip_prefix(JSON_ENVELOPE_PREFIX)
    {
        return serde_json::from_str(rest).unwrap_or(Value::Null);
    }
    value.clone()
}

/// Extracts text parts; a JSON-looking plain string remains literal text.
pub fn message_text(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Object(_) => message_text_parts(std::slice::from_ref(content)),
        Value::Array(items) => message_text_parts(items),
        _ => String::new(),
    }
}

fn message_text_parts(items: &[Value]) -> String {
    let mut parts = Vec::new();
    for item in items {
        let Some(object) = item.as_object() else {
            continue;
        };
        let type_allowed = match object.get("type") {
            None | Some(Value::Null) => true,
            Some(Value::String(kind)) => {
                matches!(kind.as_str(), "text" | "input_text" | "output_text")
            }
            _ => false,
        };
        if !type_allowed {
            continue;
        }
        if let Some(Value::String(text)) = object.get("text")
            && !text.is_empty()
        {
            parts.push(text.as_str());
        }
    }
    parts.join("\n")
}

/// Reports whether stored tool-call metadata indicates an action rather than a reply.
pub fn has_tool_calls(value: &Value) -> bool {
    match value {
        Value::String(text) => {
            if text.trim().is_empty() {
                return false;
            }
            match serde_json::from_str::<Value>(text) {
                Ok(parsed) => is_truthy(&parsed),
                Err(_) => true,
            }
        }
        other => is_truthy(other),
    }
}

/// One already-decoded message row fed to [`pair_turns`].
#[derive(Debug, Clone, PartialEq)]
pub struct TurnRow {
    /// Message role (`user`, `assistant`, or anything else to ignore).
    pub role: String,
    /// Decoded content value.
    pub content: Value,
    /// Tool-call metadata when a third tuple element was present.
    pub tool_calls: Option<Value>,
}

impl TurnRow {
    /// Creates a row without tool-call metadata.
    pub fn new(role: impl Into<String>, content: Value) -> Self {
        Self {
            role: role.into(),
            content,
            tool_calls: None,
        }
    }

    /// Attaches tool-call metadata (matching a 3-tuple row).
    #[must_use]
    pub fn with_tool_calls(mut self, tool_calls: Value) -> Self {
        self.tool_calls = Some(tool_calls);
        self
    }
}

struct TurnPairer<'a> {
    session_id: &'a str,
    limit_left: usize,
    pending: Option<String>,
    pairs: Vec<SessionMessage>,
}

impl<'a> TurnPairer<'a> {
    fn new(session_id: &'a str, limit_left: usize) -> Self {
        Self {
            session_id,
            limit_left,
            pending: None,
            pairs: Vec::new(),
        }
    }

    fn is_full(&self) -> bool {
        self.limit_left != 0 && self.pairs.len() >= self.limit_left
    }

    fn push_pair(&mut self, task_input: String, assistant_response: String) {
        self.pairs.push(SessionMessage {
            source: "hermes".to_owned(),
            task_input,
            assistant_response: Some(assistant_response),
            project: None,
            session_id: Some(self.session_id.to_owned()),
            timestamp: None,
            transcript: None,
            lineage_root: None,
        });
    }

    fn push_row(&mut self, row: &TurnRow) {
        if row.role == "user" {
            if let Some(task_input) = self.pending.take() {
                self.push_pair(task_input, String::new());
                if self.is_full() {
                    return;
                }
            }
            let text = message_text(&row.content);
            self.pending = if char_count(&text) >= 10 && !contains_secret(&text) {
                Some(text)
            } else {
                None
            };
        } else if row.role == "assistant" && self.pending.is_some() {
            let text = message_text(&row.content);
            if text.trim().is_empty() {
                return;
            }
            if !contains_secret(&text) {
                if row.tool_calls.as_ref().is_some_and(has_tool_calls) {
                    return;
                }
                let task_input = self.pending.take().unwrap_or_default();
                self.push_pair(task_input, text);
                if self.is_full() {
                    return;
                }
            }
            self.pending = None;
        }
    }

    fn finish(mut self) -> Vec<SessionMessage> {
        if let Some(task_input) = self.pending.take() {
            self.push_pair(task_input, String::new());
        }
        self.pairs
    }
}

/// Streams rows to the first nonblank answer without tool calls or the next user
/// boundary.
pub fn pair_turns<I>(rows: I, session_id: &str, limit_left: usize) -> Vec<SessionMessage>
where
    I: IntoIterator<Item = TurnRow>,
{
    let mut pairer = TurnPairer::new(session_id, limit_left);
    for row in rows {
        pairer.push_row(&row);
        if pairer.is_full() {
            break;
        }
    }
    pairer.finish()
}

const MAX_SQLITE_LINEAGE_STEPS: usize = 1_024;

fn lineage_root(
    conn: &Connection,
    sid: &SqlValue,
    roots: &mut HashMap<String, String>,
) -> rusqlite::Result<String> {
    let mut statement = conn.prepare("SELECT parent_session_id FROM sessions WHERE id = ?")?;
    let mut current = sid.clone();
    let mut current_key = sqlite_value_to_session_key(&current);
    let mut path: Vec<String> = Vec::new();
    let mut path_index: HashMap<String, usize> = HashMap::new();
    while !roots.contains_key(&current_key) {
        if path.len() >= MAX_SQLITE_LINEAGE_STEPS {
            break;
        }
        if let Some(&start_index) = path_index.get(&current_key) {
            if let Some(minimum) = path[start_index..].iter().min() {
                current_key.clone_from(minimum);
            }
            break;
        }
        path_index.insert(current_key.clone(), path.len());
        path.push(current_key.clone());
        let parent: Option<SqlValue> = statement
            .query_row(
                rusqlite::params_from_iter(std::iter::once(current.clone())),
                |row| {
                    let value = row.get_ref(0)?;
                    Ok(value_ref_to_sql_bounded(value).unwrap_or(SqlValue::Null))
                },
            )
            .optional()?;
        match parent {
            None | Some(SqlValue::Null) => break,
            Some(SqlValue::Text(text)) if text.is_empty() => break,
            Some(other) => {
                current = other;
                current_key = sqlite_value_to_session_key(&current);
            }
        }
    }
    let root = roots.get(&current_key).cloned().unwrap_or(current_key);
    for key in path {
        roots.insert(key, root.clone());
    }
    Ok(root)
}

// ── Relevance Filtering ───────────────────────────────────────────────────

/// Deterministic split assignment from a conversation group key.
pub fn family_split(group: &str) -> &'static str {
    let digest = sha256_hex(group.as_bytes());
    let last_byte = digest
        .get(digest.len().saturating_sub(2)..)
        .and_then(|suffix| u8::from_str_radix(suffix, 16).ok())
        .unwrap_or(0);
    match last_byte % 4 {
        0 | 1 => "train",
        2 => "val",
        _ => "holdout",
    }
}

/// Identity used to deduplicate prompts before judging.
pub fn task_key(msg: &SessionMessage) -> String {
    let saved = saved_task(&msg.task_input);
    normalize_prompt(&task_vote_key(&saved))
}

/// Candidate messages partitioned by fixed family split.
#[derive(Debug, Clone, Default)]
pub struct Partitions {
    /// Messages assigned to train.
    pub train: Vec<SessionMessage>,
    /// Messages assigned to validation.
    pub val: Vec<SessionMessage>,
    /// Messages assigned to holdout.
    pub holdout: Vec<SessionMessage>,
}

/// Excludes collisions across partitions before any corpus statistics are fit.
pub fn partition_candidates(messages: &[SessionMessage]) -> Partitions {
    let mut owners: HashMap<String, &'static str> = HashMap::new();
    let mut collisions: HashSet<String> = HashSet::new();
    let mut keyed: Vec<(String, &SessionMessage)> = Vec::with_capacity(messages.len());
    for message in messages {
        let split = family_split(&group_key(message));
        let key = task_key(message);
        match owners.entry(key.clone()) {
            Entry::Occupied(entry) => {
                if *entry.get() != split {
                    collisions.insert(key.clone());
                }
            }
            Entry::Vacant(entry) => {
                entry.insert(split);
            }
        }
        keyed.push((key, message));
    }
    let mut partitions = Partitions::default();
    for (key, message) in keyed {
        if collisions.contains(&key) {
            continue;
        }
        let Some(split) = owners.get(&key) else {
            continue;
        };
        match *split {
            "train" => partitions.train.push(message.clone()),
            "val" => partitions.val.push(message.clone()),
            _ => partitions.holdout.push(message.clone()),
        }
    }
    partitions
}

/// Inputs passed to a relevance scorer.
pub struct ScoringRequest<'a> {
    /// Name of the skill.
    pub skill_name: &'a str,
    /// First 800 characters of the skill file.
    pub skill_description: &'a str,
    /// User message shown to the judge.
    pub user_message: &'a str,
    /// Scrubbed reply text, capped at 1,000 characters.
    pub assistant_response: &'a str,
}

/// Raw scoring output provider.
pub trait RelevanceJudge {
    /// Returns the raw scoring text emitted by the judge.
    fn score(&self, request: &ScoringRequest<'_>) -> std::result::Result<String, String>;

    /// Whether relevance-judge request and parse failures should be recorded
    /// against the caller's call budget.
    ///
    /// Both error kinds always fail closed with [`IngestError::RelevanceScore`]
    /// regardless of this flag.
    #[allow(clippy::unused_self)]
    fn records_budget_failures(&self) -> bool {
        false
    }

    /// Record one relevance-judge request or unparseable-score budget failure.
    ///
    /// Stateless judges keep the default no-op; budgeted judges forward the
    /// stable failure kind and scrubbed message to their call budget.
    #[allow(clippy::unused_self)]
    fn record_budget_failure(&self, _kind: &str, _message: &str) {}
}

impl<F> RelevanceJudge for F
where
    F: for<'a> Fn(&ScoringRequest<'a>) -> std::result::Result<String, String>,
{
    fn score(&self, request: &ScoringRequest<'_>) -> std::result::Result<String, String> {
        self(request)
    }
}

/// Options controlling relevance filtering and partitioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FilterOptions {
    /// Maximum eval examples to produce.
    pub max_examples: usize,
    /// Rank and cap separately within fixed family partitions.
    pub partitioned: bool,
    /// Show the judge the saved task instead of a 1,000-character preview.
    pub score_saved_task: bool,
}

impl Default for FilterOptions {
    fn default() -> Self {
        Self {
            max_examples: 50,
            partitioned: false,
            score_saved_task: false,
        }
    }
}

impl FilterOptions {
    /// Creates options with the supplied example cap.
    pub fn new(max_examples: usize) -> Self {
        Self {
            max_examples,
            ..Self::default()
        }
    }

    /// Enables or disables fixed family partitioning.
    #[must_use]
    pub fn with_partitioned(mut self, partitioned: bool) -> Self {
        self.partitioned = partitioned;
        self
    }

    /// Enables or disables showing the saved task to the judge.
    #[must_use]
    pub fn with_score_saved_task(mut self, score_saved_task: bool) -> Self {
        self.score_saved_task = score_saved_task;
        self
    }
}

struct Candidate {
    message: SessionMessage,
    reason: &'static str,
    score: f64,
}

struct PartitionResult {
    examples: Vec<EvalExample>,
    provenance: BTreeMap<String, Value>,
    candidates: Vec<SessionMessage>,
}

/// Uses an LLM judge to determine which messages are relevant to a skill.
#[derive(Debug, Clone, Default)]
pub struct RelevanceFilter {
    /// Model identifier retained for caller bookkeeping.
    pub model: String,
    /// Messages that reached the judge in the last call.
    pub last_candidates: Vec<SessionMessage>,
    /// Provenance records keyed by [`EvalExample::provenance_key`].
    pub last_provenance: BTreeMap<String, Value>,
}

impl RelevanceFilter {
    /// Creates a filter with an empty result cache.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            last_candidates: Vec::new(),
            last_provenance: BTreeMap::new(),
        }
    }

    /// Filters messages by relevance and generates eval examples.
    pub fn filter_and_score<J>(
        &mut self,
        judge: &J,
        messages: &[SessionMessage],
        skill_name: &str,
        skill_text: &str,
        options: &FilterOptions,
    ) -> Result<Vec<EvalExample>>
    where
        J: RelevanceJudge + ?Sized,
    {
        if options.max_examples < 1 {
            return Err(IngestError::Validation(
                "max_examples must be positive".to_owned(),
            ));
        }
        let filtered: Vec<SessionMessage> = messages
            .iter()
            .filter(|message| {
                !message.task_input.trim().is_empty()
                    && !message.source.is_empty()
                    && !contains_secret(&message.task_input)
                    && !contains_secret(message.assistant_response.as_deref().unwrap_or(""))
            })
            .cloned()
            .collect();
        if !options.partitioned {
            let result = Self::score_partition(
                judge,
                &filtered,
                skill_name,
                skill_text,
                options.max_examples,
                options.score_saved_task,
            )?;
            self.last_candidates = result.candidates;
            self.last_provenance = result.provenance;
            return Ok(result.examples);
        }
        let partitions = partition_candidates(&filtered);
        let quarter = options.max_examples / 4;
        let extra = options.max_examples % 4;
        let extra_train = usize::from(extra > 0);
        let extra_val = usize::from(extra > 1);
        let extra_holdout = usize::from(extra > 2);
        let quotas = [
            2 * quarter + extra_train,
            quarter + extra_val,
            quarter + extra_holdout,
        ];
        let subsets = [&partitions.train, &partitions.val, &partitions.holdout];
        let mut selected = Vec::new();
        let mut provenance = BTreeMap::new();
        let mut candidates = Vec::new();
        for (subset, quota) in subsets.into_iter().zip(quotas) {
            if subset.is_empty() || quota == 0 {
                continue;
            }
            let result = Self::score_partition(
                judge,
                subset,
                skill_name,
                skill_text,
                quota,
                options.score_saved_task,
            )?;
            selected.extend(result.examples);
            provenance.extend(result.provenance);
            candidates.extend(result.candidates);
        }
        self.last_provenance = provenance;
        self.last_candidates = candidates;
        Ok(selected)
    }

    #[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
    fn score_partition<J>(
        judge: &J,
        messages: &[SessionMessage],
        skill_name: &str,
        skill_text: &str,
        max_examples: usize,
        score_saved_task: bool,
    ) -> Result<PartitionResult>
    where
        J: RelevanceJudge + ?Sized,
    {
        let skill_description = prefix_string(skill_text, 800);
        let skill_name_owned = skill_name.to_owned();
        let skill_text_owned = skill_text.to_owned();
        let legacy = move |text: &str| relevance_score(text, &skill_name_owned, &skill_text_owned);
        let ranker = SkillRanker::new(
            skill_name,
            skill_text,
            messages.iter().map(|message| message.task_input.as_str()),
            legacy,
        );
        let mut scored: Vec<(f64, usize, &SessionMessage)> = messages
            .iter()
            .enumerate()
            .map(|(index, message)| (ranker.score(&message.task_input), index, message))
            .collect();
        scored.sort_by(|left, right| {
            right
                .0
                .total_cmp(&left.0)
                .then_with(|| left.1.cmp(&right.1))
        });
        let mut seen_prompts: HashSet<String> = HashSet::new();
        let mut candidates: Vec<Candidate> = Vec::new();
        let mut rest: Vec<SessionMessage> = Vec::new();
        for (score, _, message) in scored {
            let norm = task_key(message);
            if !seen_prompts.insert(norm) {
                continue;
            }
            if score > 0.0 {
                candidates.push(Candidate {
                    message: message.clone(),
                    reason: "heuristic",
                    score,
                });
            } else {
                rest.push(message.clone());
            }
        }
        if candidates.len() < max_examples {
            let mut rng = PyRandom::from_seed_i64(0);
            rng.shuffle(&mut rest);
            for message in rest.into_iter().take(max_examples.saturating_mul(2)) {
                candidates.push(Candidate {
                    message,
                    reason: "sampled",
                    score: 0.0,
                });
            }
        }
        candidates.truncate(max_examples.saturating_mul(3));
        let last_candidates: Vec<SessionMessage> = candidates
            .iter()
            .map(|candidate| candidate.message.clone())
            .collect();
        let mut examples = Vec::new();
        let mut provenance: BTreeMap<String, Value> = BTreeMap::new();
        for candidate in &candidates {
            let message = &candidate.message;
            let cleaned_input = strip_control_characters(&message.task_input);
            let scrubbed = scrub_for_dataset(cleaned_input.trim());
            let view = if score_saved_task {
                saved_task(&message.task_input)
            } else {
                prefix_string(&scrubbed, 1000)
            };
            if !scrubbed.starts_with(&view) {
                continue;
            }
            let scrubbed_response =
                scrub_for_dataset(message.assistant_response.as_deref().unwrap_or(""));
            let assistant_view = prefix_string(&scrubbed_response, 1000);
            let request = ScoringRequest {
                skill_name,
                skill_description: &skill_description,
                user_message: &view,
                assistant_response: &assistant_view,
            };
            let raw_scoring = match judge.score(&request) {
                Ok(raw) => raw,
                Err(message) => {
                    if judge.records_budget_failures() {
                        judge.record_budget_failure("relevance", &message);
                    }
                    return Err(IngestError::RelevanceScore(format!(
                        "relevance judge request failed: {message}"
                    )));
                }
            };
            let Some(scoring) = parse_scoring_json(&raw_scoring) else {
                let message = "Could not parse relevance scoring JSON";
                if judge.records_budget_failures() {
                    judge.record_budget_failure("relevance", message);
                }
                return Err(IngestError::RelevanceScore(message.to_owned()));
            };
            let relevant = scoring.get("relevant").is_some_and(is_relevant_flag);
            if relevant {
                let expected = scoring.get("expected_behavior").and_then(Value::as_str);
                let difficulty = scoring.get("difficulty").and_then(Value::as_str);
                let category = scoring.get("category").and_then(Value::as_str);
                let mut validated = validate_eval_example(
                    Some(&message.task_input),
                    expected,
                    difficulty,
                    category,
                );
                let echoed_secret = validated.as_ref().is_some_and(|value| {
                    [
                        value.task_input.as_str(),
                        value.expected_behavior.as_str(),
                        value.difficulty.as_str(),
                        value.category.as_str(),
                    ]
                    .iter()
                    .any(|text| contains_secret(text))
                });
                if echoed_secret {
                    validated = None;
                }
                if let Some(value) = validated {
                    let example = EvalExample {
                        task_input: scrub_for_dataset(&value.task_input),
                        expected_behavior: scrub_for_dataset(&value.expected_behavior),
                        difficulty: value.difficulty,
                        category: scrub_for_dataset(&value.category),
                        source: message.source.clone(),
                        group: group_key(message),
                        case_id: String::new(),
                        skill: String::new(),
                    };
                    let mut record = provenance_record(message, candidate.reason, candidate.score);
                    if let Value::Object(map) = &mut record {
                        map.insert(
                            "rubric_source".to_owned(),
                            Value::String("model_generated".to_owned()),
                        );
                        map.insert(
                            "judge_input_matches_saved_task".to_owned(),
                            Value::Bool(view == example.task_input),
                        );
                        map.insert("judge_task_chars".to_owned(), json_usize(char_count(&view)));
                        map.insert(
                            "saved_task_sha256".to_owned(),
                            Value::String(sha256_hex(example.task_input.as_bytes())),
                        );
                        map.insert(
                            "rubric_sha256".to_owned(),
                            Value::String(sha256_hex(example.expected_behavior.as_bytes())),
                        );
                    }
                    provenance.insert(example.provenance_key(), record);
                    examples.push(example);
                }
            }
            if examples.len() >= max_examples {
                break;
            }
        }
        Ok(PartitionResult {
            examples,
            provenance,
            candidates: last_candidates,
        })
    }
}

/// Coerces an LLM `relevant` field without treating `"false"` as true.
pub fn is_relevant_flag(value: &Value) -> bool {
    match value {
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|value| value != 0.0),
        Value::String(text) => matches!(
            text.trim().to_lowercase().as_str(),
            "true" | "yes" | "1" | "relevant"
        ),
        _ => false,
    }
}

/// Extracts the first JSON object from LLM scoring output.
pub fn parse_scoring_json(text: &str) -> Option<Map<String, Value>> {
    let scan = byte_prefix(text, MAX_JSON_SCAN_BYTES);
    if scan.is_empty() {
        return None;
    }
    let mut attempts = 0usize;
    for (index, character) in scan.char_indices() {
        if character != '{' {
            continue;
        }
        if attempts >= MAX_JSON_RETRY_ATTEMPTS {
            break;
        }
        attempts += 1;
        let mut deserializer = serde_json::Deserializer::from_str(&scan[index..]);
        let Ok(value) = Value::deserialize(&mut deserializer) else {
            continue;
        };
        if let Value::Object(map) = value {
            return Some(map);
        }
    }
    None
}

// ── Orchestration ─────────────────────────────────────────────────────────

/// Collection of source importers used by dataset building and dry runs.
#[derive(Debug, Clone, Default)]
pub struct Importers {
    /// Claude Code importer.
    pub claude_code: ClaudeCodeImporter,
    /// Copilot importer.
    pub copilot: CopilotImporter,
    /// Hermes Agent importer.
    pub hermes: HermesSessionImporter,
}

/// Options for [`build_dataset_from_external`].
#[derive(Debug, Clone, Copy)]
pub struct BuildOptions<'a> {
    /// Target skill name.
    pub skill_name: &'a str,
    /// Full text of the target `SKILL.md`.
    pub skill_text: &'a str,
    /// Ordered source names (`claude-code`, `copilot`, `hermes`).
    pub sources: &'a [String],
    /// Directory receiving split JSONL files.
    pub output_path: &'a Path,
    /// Model identifier stored on the filter.
    pub model: &'a str,
    /// Maximum eval examples to produce.
    pub max_examples: usize,
    /// Opt in to Claude Code project transcripts.
    pub claude_projects: bool,
    /// Write `provenance.jsonl` beside the splits.
    pub write_provenance: bool,
    /// Show the saved task to the judge.
    pub score_saved_task: bool,
}

/// Extracts messages from external tools, filters for relevance, and saves.
pub fn build_dataset_from_external<J>(
    importers: &Importers,
    options: &BuildOptions<'_>,
    judge: &J,
) -> Result<EvalDataset>
where
    J: RelevanceJudge + ?Sized,
{
    let mut all_messages = Vec::new();
    for source in options.sources {
        match source.as_str() {
            "claude-code" => {
                let include = options.claude_projects.then_some(true);
                all_messages.extend(importers.claude_code.extract_messages(0, include));
            }
            "copilot" => all_messages.extend(importers.copilot.extract_messages(0)),
            "hermes" => all_messages.extend(importers.hermes.extract_messages(0)),
            _ => {}
        }
    }
    if all_messages.is_empty() {
        return Ok(EvalDataset::default());
    }
    let mut filter = RelevanceFilter::new(options.model);
    let filter_options = FilterOptions {
        max_examples: options.max_examples,
        partitioned: true,
        score_saved_task: options.score_saved_task,
    };
    let mut examples = filter.filter_and_score(
        judge,
        &all_messages,
        options.skill_name,
        options.skill_text,
        &filter_options,
    )?;
    if examples.is_empty() {
        return Ok(EvalDataset::default());
    }
    let mut dataset = EvalDataset::default();
    for example in &mut examples {
        if example.group.is_empty() {
            let msg = SessionMessage {
                source: example.source.clone(),
                task_input: example.task_input.clone(),
                ..SessionMessage::default()
            };
            example.group = group_key(&msg);
        }
        match family_split(&example.group) {
            "train" => dataset.train.push(example.clone()),
            "val" => dataset.val.push(example.clone()),
            _ => dataset.holdout.push(example.clone()),
        }
    }
    let findings = crate::dataset_builder::audit_leakage(
        &dataset,
        Some(crate::dataset_builder::NEAR_DUPLICATE),
    )?;
    let errors = crate::dataset_builder::leakage_errors(&findings);
    if !errors.is_empty() {
        let preview: Vec<String> = errors
            .iter()
            .take(3)
            .map(|finding| format!("{} {}", finding.kind, finding.key))
            .collect();
        return Err(IngestError::Validation(format!(
            "external dataset leaks across splits: [{}]",
            preview.join(", ")
        )));
    }
    dataset.save(options.output_path)?;
    if options.write_provenance {
        write_provenance(options.output_path, &dataset, Some(&filter.last_provenance))?;
    }
    Ok(dataset)
}

/// Writes per-example audit metadata aligned with the split JSONL lines.
pub fn write_provenance(
    output_path: &Path,
    dataset: &EvalDataset,
    provenance: Option<&BTreeMap<String, Value>>,
) -> Result<()> {
    let mut buffer = String::new();
    for split_name in ["train", "val", "holdout"] {
        let split = dataset.split(split_name).unwrap_or(&[]);
        for (index, example) in split.iter().enumerate() {
            let mut record = provenance
                .and_then(|map| map.get(&example.provenance_key()))
                .filter(|value| value.as_object().is_some_and(|object| !object.is_empty()))
                .cloned()
                .unwrap_or_else(|| fallback_provenance(example));
            if let Value::Object(map) = &mut record {
                map.insert("split".to_owned(), Value::String(split_name.to_owned()));
                map.insert("index".to_owned(), json_usize(index));
            } else {
                let mut map = Map::new();
                map.insert("source".to_owned(), Value::String(example.source.clone()));
                map.insert("group".to_owned(), Value::String(example.group.clone()));
                map.insert("split".to_owned(), Value::String(split_name.to_owned()));
                map.insert("index".to_owned(), json_usize(index));
                record = Value::Object(map);
            }
            buffer.push_str(&pyjson::dumps(&record, true, true));
            buffer.push('\n');
        }
    }
    write_atomic_output(&output_path.join("provenance.jsonl"), buffer.as_bytes())
}

/// Map the shared atomic-write error contract into ingestion errors.
fn write_atomic_output(path: &Path, bytes: &[u8]) -> Result<()> {
    hermes_evolve_core::fs::write_atomic(path, bytes).map_err(|error| match error {
        hermes_evolve_core::EvolutionError::Value(message)
        | hermes_evolve_core::EvolutionError::InvalidSeed(message)
        | hermes_evolve_core::EvolutionError::InvalidRange(message) => {
            IngestError::Validation(message)
        }
        hermes_evolve_core::EvolutionError::FileNotFound(message) => {
            IngestError::FileNotFound(message)
        }
        hermes_evolve_core::EvolutionError::Io(error) => IngestError::Io(error),
        hermes_evolve_core::EvolutionError::Json(error) => IngestError::Json(error),
    })
}

fn fallback_provenance(example: &EvalExample) -> Value {
    let mut map = Map::new();
    map.insert("source".to_owned(), Value::String(example.source.clone()));
    map.insert("group".to_owned(), Value::String(example.group.clone()));
    Value::Object(map)
}

/// Per-source availability and candidate counts, without any model call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceReportRow {
    /// Source name.
    pub source: String,
    /// Whether the source path exists.
    pub available: bool,
    /// Number of extracted messages.
    pub messages: usize,
    /// Number of messages with a non-empty reply.
    pub paired: usize,
    /// Number passing the heuristic relevance pre-filter.
    pub candidates: usize,
    /// Number of distinct opaque conversation groups.
    pub sessions: usize,
    /// Claude projects mode description for the Claude Code row.
    pub claude_projects: Option<String>,
}

impl SourceReportRow {
    /// Serializes the row into the reference dictionary shape.
    pub fn to_dict(&self) -> Value {
        let mut map = Map::new();
        map.insert("source".to_owned(), Value::String(self.source.clone()));
        map.insert("available".to_owned(), Value::Bool(self.available));
        map.insert("messages".to_owned(), json_usize(self.messages));
        map.insert("paired".to_owned(), json_usize(self.paired));
        map.insert("candidates".to_owned(), json_usize(self.candidates));
        map.insert("sessions".to_owned(), json_usize(self.sessions));
        if let Some(claude_projects) = &self.claude_projects {
            map.insert(
                "claude_projects".to_owned(),
                Value::String(claude_projects.clone()),
            );
        }
        Value::Object(map)
    }
}

fn build_source_row(
    source: &str,
    available: bool,
    messages: &[SessionMessage],
    skill_name: &str,
    skill_text: &str,
    claude_projects: Option<&str>,
) -> SourceReportRow {
    let paired = messages
        .iter()
        .filter(|message| message.has_response())
        .count();
    let candidates = messages
        .iter()
        .filter(|message| is_relevant_to_skill(&message.task_input, skill_name, skill_text))
        .count();
    let sessions = messages.iter().map(group_key).collect::<HashSet<_>>().len();
    SourceReportRow {
        source: source.to_owned(),
        available,
        messages: messages.len(),
        paired,
        candidates,
        sessions,
        claude_projects: claude_projects.map(str::to_owned),
    }
}

/// Per-source availability and candidate counts, without any model call.
pub fn source_report(
    importers: &Importers,
    sources: &[String],
    skill_name: &str,
    skill_text: &str,
    claude_projects: bool,
) -> Vec<SourceReportRow> {
    let mut rows = Vec::new();
    for source in sources {
        match source.as_str() {
            "claude-code" => {
                let available = is_regular_file_no_symlink(&importers.claude_code.history_path)
                    || (claude_projects
                        && is_directory_no_symlink(&importers.claude_code.projects_dir));
                let messages = importers
                    .claude_code
                    .extract_messages(0, Some(claude_projects));
                let mode = if claude_projects {
                    "enabled"
                } else {
                    "disabled (pass --claude-projects)"
                };
                rows.push(build_source_row(
                    "claude-code",
                    available,
                    &messages,
                    skill_name,
                    skill_text,
                    Some(mode),
                ));
            }
            "copilot" => {
                let available = is_directory_no_symlink(&importers.copilot.session_dir);
                let messages = importers.copilot.extract_messages(0);
                rows.push(build_source_row(
                    "copilot", available, &messages, skill_name, skill_text, None,
                ));
            }
            "hermes" => {
                let available =
                    is_regular_file_no_untrusted_symlink(&importers.hermes.state_db_path())
                        || is_directory_no_symlink(&importers.hermes.legacy_dir());
                let messages = importers.hermes.extract_messages(0);
                rows.push(build_source_row(
                    "hermes", available, &messages, skill_name, skill_text, None,
                ));
            }
            _ => {}
        }
    }
    rows
}

/// Loads skill text from the installed Hermes skills directory.
pub fn load_skill_text(skill_name: &str, skills_dir: Option<&Path>) -> Result<(String, String)> {
    let skills_dir = skills_dir.map_or_else(
        || hermes_home().join("skills"),
        std::path::Path::to_path_buf,
    );
    let valid = Regex::new(r"\A[A-Za-z0-9_][A-Za-z0-9_.-]*\z")
        .is_ok_and(|regex| regex.is_match(skill_name));
    if !valid {
        return Err(IngestError::FileNotFound(
            "Expected a skill directory name".to_owned(),
        ));
    }
    if !is_directory_no_symlink(&skills_dir) {
        return Err(IngestError::FileNotFound(format!(
            "Skill '{skill_name}' not found in {}",
            skills_dir.display()
        )));
    }
    let direct_dir = skills_dir.join(skill_name);
    let direct = direct_dir.join("SKILL.md");
    if is_directory_no_symlink(&direct_dir)
        && is_regular_file_no_symlink(&direct)
        && within_depth(&skills_dir, &direct, crate::util::MAX_DIR_DEPTH)
    {
        let text = read_bounded_string(&direct, MAX_SKILL_BYTES)?;
        return Ok((skill_name.to_owned(), text));
    }
    for entry in read_dir_entries_bounded(&skills_dir) {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() || !file_type.is_dir() {
            continue;
        }
        let category_dir = entry.path().join(skill_name);
        let skill_file = category_dir.join("SKILL.md");
        if !is_directory_no_symlink(&category_dir)
            || !is_regular_file_no_symlink(&skill_file)
            || !within_depth(&skills_dir, &skill_file, crate::util::MAX_DIR_DEPTH)
        {
            continue;
        }
        let text = read_bounded_string(&skill_file, MAX_SKILL_BYTES)?;
        return Ok((skill_name.to_owned(), text));
    }
    Err(IngestError::FileNotFound(format!(
        "Skill '{skill_name}' not found in {}",
        skills_dir.display()
    )))
}

#[cfg(all(test, unix))]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::fs;
    use std::os::unix::fs::symlink;
    use std::path::Path;

    use super::{resolve_sqlite_nofollow_path, resolve_sqlite_nofollow_path_with};

    #[test]
    fn sqlite_nofollow_resolution_requires_trusted_ancestors_and_a_regular_leaf() {
        let temporary = tempfile::tempdir().unwrap();
        let root = fs::canonicalize(temporary.path()).unwrap();
        let actual = root.join("actual");
        fs::create_dir(&actual).unwrap();
        let db_path = actual.join("state.db");
        fs::write(&db_path, b"sqlite placeholder").unwrap();
        let linked = root.join("linked");
        symlink("actual", &linked).unwrap();
        let linked_db = linked.join("state.db");
        let trusted = |path: &Path, is_leaf: bool| {
            (path == linked.as_path() && !is_leaf)
                || hermes_evolve_core::fs::is_trusted_os_symlink(path, is_leaf)
        };

        assert_eq!(
            resolve_sqlite_nofollow_path(&db_path),
            Some(fs::canonicalize(&db_path).unwrap())
        );
        assert_eq!(
            resolve_sqlite_nofollow_path_with(&linked_db, trusted),
            Some(fs::canonicalize(&db_path).unwrap())
        );
        assert_eq!(resolve_sqlite_nofollow_path(&linked_db), None);

        let leaf_dir = root.join("leaf");
        fs::create_dir(&leaf_dir).unwrap();
        let symlinked_state_db = leaf_dir.join("state.db");
        symlink(&db_path, &symlinked_state_db).unwrap();
        assert_eq!(
            resolve_sqlite_nofollow_path_with(&symlinked_state_db, |_, _| true),
            None
        );
    }
}
