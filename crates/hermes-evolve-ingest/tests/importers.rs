//! Integration tests for secret detection, redaction, and local importers.

#![allow(
    clippy::unwrap_used,
    clippy::assert_is_empty,
    clippy::expect_used,
    clippy::unreadable_literal,
    clippy::format_collect,
    clippy::needless_pass_by_value,
    clippy::too_many_lines
)]

use std::fs;
use std::path::Path;

use hermes_evolve_ingest::external_importers::{
    ClaudeCodeImporter, CopilotImporter, HermesSessionImporter, MAX_SQLITE_CELL_BYTES,
    MAX_SQLITE_ROWS, TurnRow, contains_secret, decode_sqlite_content, group_key, has_tool_calls,
    load_skill_text, message_text, pair_turns, parse_copilot_events, provenance_record,
    read_copilot_workspace,
};
use hermes_evolve_ingest::session_import::{MAX_LINE_BYTES, SessionMessage};
use rusqlite::Connection;
use serde_json::{Value, json};
use tempfile::tempdir;

fn write_jsonl(path: &Path, values: &[Value]) {
    let body: String = values.iter().map(|value| format!("{value}\n")).collect();
    fs::write(path, body).unwrap();
}

fn copilot_session(root: &Path, id: &str, cwd: &str, events: &[Value]) {
    let directory = root.join(id);
    fs::create_dir_all(&directory).unwrap();
    fs::write(
        directory.join("workspace.yaml"),
        format!("id: {id}\ncwd: {cwd}\n"),
    )
    .unwrap();
    write_jsonl(&directory.join("events.jsonl"), events);
}

fn claude_rec(kind: &str, content: Value, sid: &str) -> Value {
    json!({
        "type": kind,
        "sessionId": sid,
        "message": {"role": kind, "content": content}
    })
}

// ── Secret detection and redaction ────────────────────────────────────────

#[test]
fn primary_and_extra_secret_formats_are_detected() {
    let positives = [
        concat!("here is sk-", "ant-api03-abc123def456 my key"),
        concat!("sk-", "or-v1-abcdef1234567890abcdef"),
        concat!("use gh", "p_abcdefghijklmnopqrstuvwxyz12"),
        concat!("gh", "u_abcdef123456"),
        concat!("SLACK_", "TO", "KEN is xox", "b-123-456-abcdef"),
        concat!("xap", "p-1-ABC-123456-xyz"),
        concat!("ntn_", "37257299567bdiGRuYDIjhNH8uFribb461"),
        concat!("Author", "ization: Bea", "rer dsm_bYxe4QUvPsDjRThUu2Qb3z"),
        concat!("export ANTHROPIC_API_", "KEY=", "something"),
        concat!("OPENAI_API_", "KEY=", "sk-blah"),
        concat!("sk-", "proj-1234567890abcdefghij"),
        concat!("pass", "word=my_super_secret_123"),
        concat!("pass", "word: hunter2abc"),
        concat!("sec", "ret=abc123def456"),
        concat!("sec", "ret: my_api_secret_key"),
        concat!("to", "ken=abcdef1234567890"),
        concat!("to", "ken: eyJhbGci", "OiJIUzI1NiJ9"),
        concat!("export OPENROUTER_API_", "KEY=", "sk-or-", "xyz"),
        concat!("SLACK_BOT_", "TO", "KEN=xoxb-", "abc"),
        concat!("GITHUB_", "TO", "KEN=gh", "p_abc123"),
        concat!("AK", "IAIOSFODNN7EXAMPLE"),
        concat!("-----BEGIN RSA ", "PRIVATE ", "KEY-----\nMIIEow..."),
        concat!("-----BEGIN ", "PRIVATE ", "KEY-----\nMIIEvQ..."),
        concat!(
            "export AWS_SECRET_",
            "ACCESS_",
            "KEY=",
            "wJalrXUtnFEMI/K7MDENG"
        ),
        concat!("DATA", "BASE_", "URL=postgres://user:", "pass@host/db"),
        concat!("{\"Author", "ization\":\"Basic xyz\"}"),
        concat!(
            "to",
            "ken eyJhbGci",
            "OiJIUzI1NiJ9.",
            "eyJzdWIi",
            "OiIxMjM0NTY3ODkwIn0.",
            "dozjgNryP4J3jVmNHl0w5N"
        ),
        concat!("connect postgres://", "admin:", "hunter22@db.internal/app"),
        concat!("-----BEGIN OPENSSH ", "PRIVATE ", "KEY-----"),
        concat!("api_", "k", "ey = ", "'abcd1234efgh5678ijkl'"),
        concat!("gl", "pat-abcdefghijklmnopqrst"),
        concat!("AS", "IAABCDEFGHIJKLMNOP"),
        concat!("gh", "s_abcdefghijklmnopqrstuvwx"),
        concat!("xox", "c-1234567890-abcdef"),
        concat!("xox", "e-1234567890-abcdef"),
        concat!("-----BEGIN ", "PGP PRIVATE KEY BLOCK-----"),
        concat!("api_key=", "YWJjZGVmZ2hpamtsbW5vcA=="),
    ];
    for text in positives {
        assert!(contains_secret(text), "expected secret in: {text}");
    }
    let negatives = [
        "sort these messages by topic",
        "I asked about sk",
        "the key insight is that we need to refactor",
        "the bearer of bad news",
        "parse the JWT token from the header",
        "ask the user for their preferences",
        "token=abc",
        "the password field should be validated",
        "reset your password using the link",
        "the secret to success is consistency",
        "it's no secret that we need to refactor",
        "see https://example.com/a@b",
        "the api key is in the vault",
        "jwt tokens start with eyJ",
        "code review my PR",
    ];
    for text in negatives {
        assert!(!contains_secret(text), "unexpected secret in: {text}");
    }
}

#[test]
fn quoted_and_escaped_credential_boundaries_match_reference() {
    for key in ["token", "api_key"] {
        for value in [
            "abc,defghijklmn",
            "abc defghijklmn",
            "abc]defghijklmn",
            "abc'defghijklmn",
            "abc\"defghijklmn",
            "abc\\defghi",
            "abc\ndefghi",
        ] {
            let encoded = serde_json::to_string(value).unwrap();
            let field = format!("{{\"{key}\": {encoded}}}");
            assert!(contains_secret(&field), "field should leak: {field}");
            let double = serde_json::to_string(&field).unwrap();
            assert!(contains_secret(&double), "double should leak: {double}");
        }
    }
    let negative_values = [
        ("password", json!("")),
        ("access_token", Value::Null),
        ("token", json!("CPU")),
        ("token", json!("abc\"defgh")),
    ];
    for (key, value) in negative_values {
        let encoded = serde_json::to_string(&value).unwrap();
        let field =
            format!("{{\"{key}\": {encoded}, \"description\": \"a long harmless description\"}}");
        assert!(!contains_secret(&field), "field should be clean: {field}");
        let double = serde_json::to_string(&field).unwrap();
        assert!(
            !contains_secret(&double),
            "double should be clean: {double}"
        );
    }
    assert!(contains_secret(concat!("{\"pass", "word\": \"null\"}")));
}

#[test]
fn scrub_redacts_home_paths_and_emails() {
    let sample = concat!(
        "github code review of /ho",
        "me/alice/repo/x.py for bob@",
        "corp.com"
    );
    assert_eq!(
        hermes_evolve_ingest::session_import::scrub_for_dataset(sample),
        "github code review of ~/repo/x.py for <email>"
    );
    assert_eq!(
        hermes_evolve_ingest::session_import::scrub_for_dataset(concat!(r"C:\Us", r"ers\Bob\x")),
        r"~\x"
    );
    assert_eq!(
        hermes_evolve_ingest::session_import::scrub_for_dataset(concat!(
            "/Us",
            "ers/dev/project/file"
        )),
        "~/project/file"
    );
    assert_eq!(
        hermes_evolve_ingest::session_import::scrub_for_dataset(concat!(
            "C:/Us",
            "ers/dev/project/file"
        )),
        "~/project/file"
    );
    assert_eq!(
        hermes_evolve_ingest::session_import::scrub_for_dataset(concat!("C:/Us", "ers/dev")),
        "~"
    );
    assert!(!contains_secret(sample));
}

// ── Claude Code importer ──────────────────────────────────────────────────

#[test]
fn claude_history_filters_short_secret_and_malformed_lines() {
    let temporary = tempdir().unwrap();
    let history = temporary.path().join("history.jsonl");
    let secret_display = concat!(
        "here is sk-",
        "ant-api03-SECRETKEY123456789012345678 the key"
    );
    write_jsonl(
        &history,
        &[
            json!({"display": "sort my slack messages by topic", "timestamp": 1700000000000_i64, "project": "/test", "sessionId": "abc"}),
            json!({"display": "yes go", "timestamp": 1700000001000_i64, "project": "/test", "sessionId": "abc"}),
            json!({"display": secret_display, "timestamp": 3, "project": "/test", "sessionId": "abc"}),
            json!(5),
            json!({"display": ["x"]}),
        ],
    );
    let importer = ClaudeCodeImporter::new(&history, temporary.path().join("projects"));
    let messages = importer.extract_messages(0, None);
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].source, "claude-code");
    assert_eq!(messages[0].task_input, "sort my slack messages by topic");
    assert_eq!(messages[0].project.as_deref(), Some("/test"));
    assert_eq!(messages[0].session_id.as_deref(), Some("abc"));
    assert_eq!(
        messages[0].timestamp.as_ref().and_then(Value::as_i64),
        Some(1_700_000_000_000)
    );
    assert_eq!(messages[0].assistant_response, None);
}

#[test]
fn claude_history_missing_file_limit_and_malformed_json() {
    let temporary = tempdir().unwrap();
    let missing = ClaudeCodeImporter::new(
        temporary.path().join("nonexistent.jsonl"),
        temporary.path().join("projects"),
    );
    assert_eq!(
        missing.extract_messages(0, None),
        [] as [hermes_evolve_ingest::session_import::SessionMessage; 0]
    );

    let history = temporary.path().join("history.jsonl");
    let mut lines = String::from("this is not json\n");
    for index in 0..100 {
        lines.push_str(
            &json!({"display": format!("message number {index} with enough length to pass"), "timestamp": index})
                .to_string(),
        );
        lines.push('\n');
    }
    lines.push_str("{broken\n");
    fs::write(&history, lines).unwrap();
    let importer = ClaudeCodeImporter::new(&history, temporary.path().join("projects"));
    assert_eq!(importer.extract_messages(5, None).len(), 5);
    assert_eq!(importer.extract_messages(0, None).len(), 100);
}

#[test]
fn claude_projects_are_opt_in_and_deduplicate_history_prompts() {
    let temporary = tempdir().unwrap();
    let projects = temporary.path().join("projects");
    let project_dir = projects.join("-home-a-repo");
    fs::create_dir_all(&project_dir).unwrap();
    write_jsonl(
        &project_dir.join("S1.jsonl"),
        &[
            claude_rec("user", json!("Please review my pull request diff"), "S1"),
            claude_rec(
                "assistant",
                json!([
                    {"type": "text", "text": "Looking."},
                    {"type": "tool_use", "name": "Read"}
                ]),
                "S1",
            ),
            claude_rec(
                "user",
                json!([{"type": "tool_result", "content": "file"}]),
                "S1",
            ),
            claude_rec(
                "assistant",
                json!([{"type": "text", "text": "Found a bug."}]),
                "S1",
            ),
        ],
    );
    let history = temporary.path().join("history.jsonl");
    write_jsonl(
        &history,
        &[
            json!({"display": "Please review my pull request diff", "sessionId": "S1"}),
            json!({"display": "history only prompt here", "sessionId": "S9"}),
        ],
    );
    let importer = ClaudeCodeImporter::new(&history, &projects);
    let default = importer.extract_messages(0, None);
    assert_eq!(default.len(), 2);
    assert!(
        default
            .iter()
            .all(|message| message.assistant_response.is_none())
    );
    let opted = importer.extract_messages(0, Some(true));
    assert_eq!(opted.len(), 2);
    assert_eq!(
        opted[0].assistant_response.as_deref(),
        Some("Looking.\nFound a bug.")
    );
    assert_eq!(opted[0].timestamp, Some(json!("")));
    assert_eq!(opted[0].transcript.as_deref(), Some("claude-projects"));
    assert_eq!(opted[0].project.as_deref(), Some("-home-a-repo"));
    assert_eq!(
        opted
            .iter()
            .map(|message| message.task_input.as_str())
            .collect::<Vec<_>>(),
        vec![
            "Please review my pull request diff",
            "history only prompt here"
        ]
    );
}

#[test]
fn claude_project_session_boundaries_do_not_inherit_previous_replies() {
    let temporary = tempdir().unwrap();
    let session = temporary.path().join("S1.jsonl");
    write_jsonl(
        &session,
        &[
            claude_rec("user", json!("First real question here"), "S1"),
            claude_rec("user", json!("ok"), "S1"),
            claude_rec(
                "assistant",
                json!([{"type": "text", "text": "reply to ok"}]),
                "S1",
            ),
            claude_rec(
                "user",
                json!(concat!(
                    "Second real question, key sk-",
                    "ant-api03-xxxxxxxxxxxx"
                )),
                "S1",
            ),
            claude_rec(
                "assistant",
                json!([{"type": "text", "text": "reply to secret"}]),
                "S1",
            ),
            claude_rec("user", json!("Third real question here"), "S1"),
            claude_rec(
                "assistant",
                json!([{"type": "text", "text": "reply three"}]),
                "S1",
            ),
        ],
    );
    let is_secret = |text: &str| contains_secret(text);
    let pairs = hermes_evolve_ingest::external_importers::parse_claude_project_session(
        &session, "proj", &is_secret,
    );
    let summary: Vec<(&str, &str)> = pairs
        .iter()
        .map(|pair| {
            (
                pair.task_input.as_str(),
                pair.assistant_response.as_deref().unwrap_or(""),
            )
        })
        .collect();
    assert_eq!(summary, vec![("Third real question here", "reply three")]);
}

#[test]
fn claude_project_session_handles_session_changes_sidechains_meta_and_garbage() {
    let temporary = tempdir().unwrap();
    let session = temporary.path().join("file.jsonl");
    let mut records = vec![
        json!("not json"),
        json!(5),
        json!({"type": "user", "message": "str"}),
        claude_rec("user", json!("Question in session one"), "S1"),
        {
            let mut value = claude_rec(
                "assistant",
                json!([{"type": "text", "text": "subagent text"}]),
                "S1",
            );
            value["isSidechain"] = json!(true);
            value
        },
        {
            let mut value = claude_rec(
                "user",
                json!("<command-name>/clear</command-name> stuff"),
                "S1",
            );
            value["isMeta"] = json!(false);
            value
        },
        claude_rec(
            "assistant",
            json!([{"type": "text", "text": "after command"}]),
            "S1",
        ),
        claude_rec("user", json!("Question two in session one"), "S1"),
        claude_rec(
            "assistant",
            json!([{"type": "text", "text": "leaked across"}]),
            "S2",
        ),
        claude_rec(
            "user",
            json!([{"type": "text", "text": "Block prompt in session two"}]),
            "S2",
        ),
        claude_rec("assistant", json!("plain string reply"), "S2"),
    ];
    records.push(json!("garbage trailing line"));
    write_jsonl(&session, &records);
    let is_secret = |text: &str| contains_secret(text);
    let pairs = hermes_evolve_ingest::external_importers::parse_claude_project_session(
        &session, "proj", &is_secret,
    );
    let summary: Vec<(&str, &str, &str)> = pairs
        .iter()
        .map(|pair| {
            (
                pair.task_input.as_str(),
                pair.assistant_response.as_deref().unwrap_or(""),
                pair.session_id.as_deref().unwrap_or(""),
            )
        })
        .collect();
    assert_eq!(
        summary,
        vec![("Block prompt in session two", "plain string reply", "S2")]
    );
}

#[cfg(unix)]
#[test]
fn claude_project_files_ignore_symlinks_and_nested_subagents() {
    let temporary = tempdir().unwrap();
    let projects = temporary.path().join("projects");
    let good = [
        claude_rec("user", json!("Top level question here"), "S1"),
        claude_rec("assistant", json!([{"type": "text", "text": "ok"}]), "S1"),
    ];
    let project_dir = projects.join("p");
    fs::create_dir_all(&project_dir).unwrap();
    write_jsonl(&project_dir.join("S1.jsonl"), &good);
    let nested = project_dir.join("S1").join("subagents");
    fs::create_dir_all(&nested).unwrap();
    write_jsonl(&nested.join("agent-1.jsonl"), &good);
    let outside_dir = temporary.path().join("outside");
    fs::create_dir_all(&outside_dir).unwrap();
    let outside_file = outside_dir.join("S9.jsonl");
    write_jsonl(&outside_file, &good);
    std::os::unix::fs::symlink(&outside_file, project_dir.join("link.jsonl")).unwrap();
    std::os::unix::fs::symlink(&outside_dir, projects.join("linkdir")).unwrap();

    let importer = ClaudeCodeImporter::new(temporary.path().join("history.jsonl"), &projects);
    assert_eq!(importer.extract_project_pairs(0).len(), 1);
    let missing = ClaudeCodeImporter::new(
        temporary.path().join("history.jsonl"),
        temporary.path().join("missing"),
    );
    assert_eq!(
        missing.extract_project_pairs(0),
        [] as [hermes_evolve_ingest::session_import::SessionMessage; 0]
    );
}

// ── Copilot importer ──────────────────────────────────────────────────────

#[test]
fn copilot_events_parse_pairs_and_multiline_replies() {
    let temporary = tempdir().unwrap();
    let root = temporary.path().join("session-state");
    copilot_session(
        &root,
        "test-session-1",
        concat!("/Us", "ers/test/project"),
        &[
            json!({"type": "session.start", "data": {"sessionId": "test-session-1"}}),
            json!({"type": "user.message", "data": {"content": "sort these emails into categories for the team"}}),
            json!({"type": "assistant.message", "data": {"content": "I'll categorize your emails into the following topics..."}}),
            json!({"type": "user.message", "data": {"content": "now do the second batch"}}),
            json!({"type": "assistant.message", "data": {"content": "First, the function validates input."}}),
            json!({"type": "assistant.message", "data": {"content": "Then it processes the data in chunks."}}),
        ],
    );
    let importer = CopilotImporter::new(&root);
    let messages = importer.extract_messages(0);
    assert_eq!(messages.len(), 2);
    assert_eq!(
        messages[0].task_input,
        "sort these emails into categories for the team"
    );
    assert_eq!(
        messages[0].assistant_response.as_deref(),
        Some("I'll categorize your emails into the following topics...")
    );
    assert_eq!(messages[0].source, "copilot");
    assert_eq!(
        messages[0].project.as_deref(),
        Some(concat!("/Us", "ers/test/project"))
    );
    assert_eq!(
        messages[1].assistant_response.as_deref(),
        Some("First, the function validates input.\nThen it processes the data in chunks.")
    );
}

#[test]
fn copilot_filters_secrets_unpaired_and_missing_sessions() {
    let temporary = tempdir().unwrap();
    let root = temporary.path().join("session-state");
    copilot_session(
        &root,
        "secret-session",
        "/test",
        &[
            json!({"type": "user.message", "data": {"content": concat!("here is my key sk-", "ant-api03-SECRET123456789012345678901234")}}),
            json!({"type": "assistant.message", "data": {"content": "I see your API key"}}),
        ],
    );
    copilot_session(
        &root,
        "unpaired",
        "/test",
        &[
            json!({"type": "user.message", "data": {"content": "hello this is a long enough message"}}),
        ],
    );
    let importer = CopilotImporter::new(&root);
    assert_eq!(
        importer.extract_messages(0),
        [] as [hermes_evolve_ingest::session_import::SessionMessage; 0]
    );

    let missing = CopilotImporter::new(temporary.path().join("nonexistent"));
    assert_eq!(
        missing.extract_messages(0),
        [] as [hermes_evolve_ingest::session_import::SessionMessage; 0]
    );
}

#[test]
fn copilot_helpers_handle_workspace_and_malformed_lines() {
    let temporary = tempdir().unwrap();
    let workspace = temporary.path().join("workspace.yaml");
    fs::write(
        &workspace,
        concat!("id: s1\ncwd: /Us", "ers/dev/myproject\nother: stuff\n"),
    )
    .unwrap();
    assert_eq!(
        read_copilot_workspace(&workspace),
        concat!("/Us", "ers/dev/myproject")
    );
    assert_eq!(
        read_copilot_workspace(&temporary.path().join("nope.yaml")),
        ""
    );
    fs::write(&workspace, "id: s1\nother: stuff\n").unwrap();
    assert_eq!(read_copilot_workspace(&workspace), "");

    let events_path = temporary.path().join("events.jsonl");
    let content = format!(
        "not json\n{}\n{}\n{}\n",
        json!({"type": "user.message", "data": {"content": "hello this is a message"}}),
        json!({"type": "assistant.message", "data": {"content": "hi there"}}),
        json!({"type": "assistant.message", "data": {"content": "second line"}})
    );
    fs::write(&events_path, content).unwrap();
    let pairs = parse_copilot_events(&events_path, "s1", "/test");
    assert_eq!(pairs.len(), 1);
    assert_eq!(
        pairs[0].assistant_response.as_deref(),
        Some("hi there\nsecond line")
    );
    assert_eq!(
        parse_copilot_events(&temporary.path().join("nope.jsonl"), "s1", "/test"),
        [] as [hermes_evolve_ingest::session_import::SessionMessage; 0]
    );
}

// ── Hermes importer ───────────────────────────────────────────────────────

#[test]
fn hermes_state_db_reads_pairs_and_skips_generated_sessions() {
    let temporary = tempdir().unwrap();
    let db_path = temporary.path().join("state.db");
    let conn = Connection::open(&db_path).unwrap();
    conn.execute_batch(
        "
        CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, started_at REAL);
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            role TEXT,
            content TEXT,
            active INTEGER NOT NULL DEFAULT 1
        );
        INSERT INTO sessions VALUES ('s-cli', 'cli', 2), ('s-sub', 'subagent', 3);
        INSERT INTO messages (session_id, role, content, active) VALUES
            ('s-cli', 'user', 'Please summarize the release notes', 1),
            ('s-cli', 'tool', '{\"ok\": true}', 1),
            ('s-cli', 'assistant', 'Here is the summary.', 1),
            ('s-cli', 'user', 'A rewound message nobody sees now', 0),
            ('s-sub', 'user', 'Generated delegation goal text', 1),
            ('s-sub', 'assistant', 'done', 1);
        ",
    )
    .unwrap();
    drop(conn);

    let importer = HermesSessionImporter::new().with_state_db(&db_path);
    let messages = importer.extract_messages(0);
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].source, "hermes");
    assert_eq!(messages[0].task_input, "Please summarize the release notes");
    assert_eq!(
        messages[0].assistant_response.as_deref(),
        Some("Here is the summary.")
    );
    assert_eq!(messages[0].session_id.as_deref(), Some("s-cli"));
    assert_eq!(messages[0].to_dict()["source"], json!("hermes"));
}

#[test]
fn hermes_legacy_json_parses_limits_secrets_and_malformed_files() {
    let temporary = tempdir().unwrap();
    let sessions = temporary.path().join("sessions");
    fs::create_dir_all(&sessions).unwrap();
    let session = json!({
        "session_id": "test-session",
        "messages": [
            {"role": "user", "content": "Fix the bug in auth.py"},
            {"role": "assistant", "content": null, "tool_calls": [{"name": "read_file"}]},
            {"role": "tool", "content": "file contents here"},
            {"role": "assistant", "content": "I found the issue and fixed it."},
            {"role": "user", "content": "Now run the tests"},
            {"role": "assistant", "content": "All 42 tests passed."}
        ]
    });
    fs::write(
        sessions.join("session_001.json"),
        serde_json::to_string(&session).unwrap(),
    )
    .unwrap();
    fs::write(sessions.join("bad.json"), "{not valid json").unwrap();

    let importer = HermesSessionImporter::new()
        .with_state_db(temporary.path().join("missing-state.db"))
        .with_session_dir(&sessions);
    let messages = importer.extract_messages(0);
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].task_input, "Fix the bug in auth.py");
    assert_eq!(
        messages[0].assistant_response.as_deref(),
        Some("I found the issue and fixed it.")
    );
    assert_eq!(messages[0].session_id.as_deref(), Some("test-session"));
    assert_eq!(
        messages[1].assistant_response.as_deref(),
        Some("All 42 tests passed.")
    );
    assert_eq!(importer.extract_messages(1).len(), 1);

    let short_dir = temporary.path().join("short");
    fs::create_dir_all(&short_dir).unwrap();
    write_jsonl(
        &short_dir.join("s.json"),
        &[
            json!({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello!"}]}),
        ],
    );
    let short = HermesSessionImporter::new()
        .with_state_db(temporary.path().join("missing-state.db"))
        .with_session_dir(&short_dir);
    assert_eq!(
        short.extract_messages(0),
        [] as [hermes_evolve_ingest::session_import::SessionMessage; 0]
    );

    let secret_dir = temporary.path().join("secret");
    fs::create_dir_all(&secret_dir).unwrap();
    write_jsonl(
        &secret_dir.join("s.json"),
        &[
            json!({"messages": [{"role": "user", "content": concat!("Set ANTHROPIC_API_", "KEY=sk-ant-", "api03-xyz in the env")}, {"role": "assistant", "content": "Done."}]}),
        ],
    );
    let secret = HermesSessionImporter::new()
        .with_state_db(temporary.path().join("missing-state.db"))
        .with_session_dir(&secret_dir);
    assert_eq!(
        secret.extract_messages(0),
        [] as [hermes_evolve_ingest::session_import::SessionMessage; 0]
    );

    let unanswered_dir = temporary.path().join("unanswered");
    fs::create_dir_all(&unanswered_dir).unwrap();
    write_jsonl(
        &unanswered_dir.join("s.json"),
        &[json!({"messages": [{"role": "user", "content": "Do something interesting please"}]})],
    );
    let unanswered = HermesSessionImporter::new()
        .with_state_db(temporary.path().join("missing-state.db"))
        .with_session_dir(&unanswered_dir);
    let unanswered_messages = unanswered.extract_messages(0);
    assert_eq!(unanswered_messages.len(), 1);
    assert_eq!(
        unanswered_messages[0].assistant_response.as_deref(),
        Some("")
    );

    let missing = HermesSessionImporter::new()
        .with_state_db(temporary.path().join("missing-state.db"))
        .with_session_dir(temporary.path().join("nonexistent"));
    assert_eq!(
        missing.extract_messages(0),
        [] as [hermes_evolve_ingest::session_import::SessionMessage; 0]
    );
}

#[test]
fn pair_turns_streams_boundedly_and_keeps_user_boundaries() {
    let mut index = 0usize;
    let stream = std::iter::from_fn(move || {
        index += 1;
        match index {
            1 => Some(TurnRow::new(
                "user",
                json!("Please summarize the quarterly notes."),
            )),
            2 => Some(TurnRow::new("assistant", Value::Null)),
            3 => Some(TurnRow::new("assistant", json!("   "))),
            4 => Some(TurnRow::new("assistant", json!("First useful response"))),
            _ => panic!("read past requested pair"),
        }
    });
    let pairs = pair_turns(stream, "s", 1);
    assert_eq!(pairs.len(), 1);
    assert_eq!(pairs[0].task_input, "Please summarize the quarterly notes.");
    assert_eq!(
        pairs[0].assistant_response.as_deref(),
        Some("First useful response")
    );

    let rows = vec![
        TurnRow::new("user", json!("First unanswered question")),
        TurnRow::new("user", json!("short")),
        TurnRow::new("assistant", json!("unrelated")),
        TurnRow::new("user", json!("Do not keep this answer")),
        TurnRow::new(
            "assistant",
            json!(format!(concat!("s", "k-{}"), "x".repeat(48))),
        ),
        TurnRow::new("assistant", json!("not a substitute")),
        TurnRow::new("user", json!("Last unanswered question")),
    ];
    let pairs = pair_turns(rows, "s", 0);
    let summary: Vec<(&str, &str)> = pairs
        .iter()
        .map(|pair| {
            (
                pair.task_input.as_str(),
                pair.assistant_response.as_deref().unwrap_or(""),
            )
        })
        .collect();
    assert_eq!(
        summary,
        vec![
            ("First unanswered question", ""),
            ("Last unanswered question", "")
        ]
    );
}

#[test]
fn sqlite_content_is_decoded_once_and_only_at_storage_boundary() {
    let temporary = tempdir().unwrap();
    let db_path = temporary.path().join("state.db");
    let tag = "\0json:";
    let literal = "[{\"type\":\"text\",\"text\":\"Keep the full JSON\"}]";
    let parts = json!([
        {"type": "text", "text": "Check the attached plot"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    ]);
    let rows = [
        ("user", format!("{tag}{parts}")),
        (
            "assistant",
            format!("{tag}{}", json!([{"type": "output_text", "text": "OK"}])),
        ),
        ("user", literal.to_owned()),
        (
            "assistant",
            format!("{tag}{}", json!(format!("{tag}{literal}"))),
        ),
        ("user", format!("{tag}{{malformed content")),
        ("assistant", "not paired".to_owned()),
        ("user", format!("{tag}{}", json!([parts[1].clone()]))),
    ];
    let conn = Connection::open(&db_path).unwrap();
    conn.execute_batch(
        "CREATE TABLE sessions(id TEXT PRIMARY KEY);
         INSERT INTO sessions VALUES ('s');
         CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT);",
    )
    .unwrap();
    for (role, content) in &rows {
        conn.execute(
            "INSERT INTO messages(session_id, role, content) VALUES ('s', ?1, ?2)",
            rusqlite::params![*role, content.as_str()],
        )
        .unwrap();
    }
    drop(conn);

    let importer = HermesSessionImporter::new().with_state_db(&db_path);
    let pairs = importer.extract_from_state_db(&db_path, 0);
    let summary: Vec<(&str, &str)> = pairs
        .iter()
        .map(|pair| {
            (
                pair.task_input.as_str(),
                pair.assistant_response.as_deref().unwrap_or(""),
            )
        })
        .collect();
    let expected_response = format!("{tag}{literal}");
    assert_eq!(
        summary,
        vec![
            ("Check the attached plot", "OK"),
            (literal, expected_response.as_str())
        ]
    );
    let raw = json!(format!("{tag}{literal}"));
    let decoded: Value = serde_json::from_str(literal).unwrap();
    assert_eq!(decode_sqlite_content(&raw), decoded);
    let raw_pairs = pair_turns(vec![TurnRow::new("user", raw)], "s", 0);
    assert_eq!(raw_pairs.len(), 1);
    assert_eq!(raw_pairs[0].task_input, format!("{tag}{literal}"));
    assert_eq!(message_text(&json!([{"text": "no type"}])), "no type");
    assert_eq!(message_text(&json!({"type": "text", "text": "one"})), "one");
    assert!(has_tool_calls(&json!("[{\"name\":\"x\"}]")));
    assert!(!has_tool_calls(&json!("[]")));
}

#[test]
fn hermes_pairs_answers_not_tool_progress_in_both_layouts() {
    let temporary = tempdir().unwrap();
    let action = json!([{"id": "c", "function": {"name": "read_file"}}]);
    let rows = [
        ("user", json!("Check the report totals"), Value::Null),
        ("assistant", json!("I'll inspect the file."), action.clone()),
        ("assistant", json!("The totals match."), json!([])),
        ("user", json!("Now validate the records"), Value::Null),
        ("assistant", json!("Reading records..."), action.clone()),
        ("user", json!("Which report is final?"), Value::Null),
        ("assistant", json!("The June report."), Value::Null),
        ("user", json!("Never reuse a filtered answer"), Value::Null),
        (
            "assistant",
            json!(format!(concat!("s", "k-{}"), "x".repeat(48))),
            action,
        ),
        ("assistant", json!("Not a substitute"), Value::Null),
    ];
    let legacy_dir = temporary.path().join("sessions");
    fs::create_dir_all(&legacy_dir).unwrap();
    let legacy_payload = json!({
        "messages": rows
            .iter()
            .map(|(role, content, calls)| {
                json!({"role": *role, "content": content, "tool_calls": calls})
            })
            .collect::<Vec<_>>()
    });
    fs::write(
        legacy_dir.join("s.json"),
        serde_json::to_string(&legacy_payload).unwrap(),
    )
    .unwrap();
    let legacy = HermesSessionImporter::new()
        .with_state_db(temporary.path().join("missing.db"))
        .with_session_dir(&legacy_dir)
        .extract_messages(0);

    let db_path = temporary.path().join("state.db");
    let conn = Connection::open(&db_path).unwrap();
    conn.execute_batch(
        "CREATE TABLE sessions (id TEXT);
         INSERT INTO sessions VALUES ('s');
         CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, tool_calls TEXT);",
    )
    .unwrap();
    for (role, content, calls) in &rows {
        let content_value = match content {
            Value::String(text) => rusqlite::types::Value::Text(text.clone()),
            Value::Null => rusqlite::types::Value::Null,
            other => rusqlite::types::Value::Text(other.to_string()),
        };
        conn.execute(
            "INSERT INTO messages(session_id, role, content, tool_calls) VALUES ('s', ?1, ?2, ?3)",
            rusqlite::params![*role, content_value, calls.to_string()],
        )
        .unwrap();
    }
    drop(conn);
    let importer = HermesSessionImporter::new().with_state_db(&db_path);
    let stored = importer.extract_messages(0);
    assert_eq!(
        stored
            .iter()
            .map(|message| message.assistant_response.as_deref().unwrap_or(""))
            .collect::<Vec<_>>(),
        vec!["The totals match.", "", "The June report."]
    );
    assert_eq!(legacy, stored);
    assert_eq!(importer.extract_messages(1), stored[..1].to_vec());
}

#[test]
fn hermes_legacy_double_encoded_tool_calls_are_decoded_once() {
    let temporary = tempdir().unwrap();
    let db_path = temporary.path().join("state.db");
    let conn = Connection::open(&db_path).unwrap();
    conn.execute_batch(
        "CREATE TABLE sessions (id TEXT PRIMARY KEY);
         INSERT INTO sessions VALUES ('s');
         CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, tool_calls TEXT);",
    )
    .unwrap();
    conn.execute(
        "INSERT INTO messages(session_id, role, content, tool_calls) VALUES ('s', 'user', 'Please review the double encoded calls', NULL)",
        (),
    )
    .unwrap();
    conn.execute(
        "INSERT INTO messages(session_id, role, content, tool_calls) VALUES ('s', 'assistant', 'This tool progress must be skipped', ?1)",
        rusqlite::params![r#""[]""#],
    )
    .unwrap();
    conn.execute(
        "INSERT INTO messages(session_id, role, content, tool_calls) VALUES ('s', 'assistant', 'The real final answer', '[]')",
        (),
    )
    .unwrap();
    drop(conn);

    let importer = HermesSessionImporter::new().with_state_db(&db_path);
    let messages = importer.extract_from_state_db(&db_path, 0);
    assert_eq!(messages.len(), 1);
    assert_eq!(
        messages[0].task_input,
        "Please review the double encoded calls"
    );
    assert_eq!(
        messages[0].assistant_response.as_deref(),
        Some("The real final answer")
    );

    assert!(has_tool_calls(&json!(r#""[]""#)));
    assert!(!has_tool_calls(&json!("[]")));
}

fn rust_hermes_schema(path: &Path) -> Connection {
    let conn = Connection::open(path).unwrap();
    conn.execute_batch(
        "CREATE TABLE sessions (
             id TEXT PRIMARY KEY,
             title TEXT,
             platform TEXT,
             provider TEXT,
             model TEXT,
             cwd TEXT,
             parent_session_id TEXT,
             created_at TEXT NOT NULL,
             updated_at TEXT NOT NULL
         );
         CREATE TABLE messages (
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             session_id TEXT,
             seq INTEGER,
             role TEXT,
             content TEXT,
             reasoning TEXT,
             tool_calls_json TEXT,
             tool_call_id TEXT,
             tool_name TEXT,
             created_at REAL,
             message_uid TEXT,
             display_kind TEXT
         );",
    )
    .unwrap();
    conn
}

fn insert_rust_session(
    conn: &Connection,
    id: &str,
    platform: &str,
    parent: Option<&str>,
    created_at: &str,
) {
    conn.execute(
        "INSERT INTO sessions(id, title, platform, provider, model, cwd, parent_session_id, created_at, updated_at)
         VALUES (?1, ?2, ?3, 'provider', 'snapshot', 'work', ?4, ?5, ?5)",
        rusqlite::params![id, format!("session {id}"), platform, parent, created_at],
    )
    .unwrap();
}

fn insert_rust_message(
    conn: &Connection,
    session_id: &str,
    seq: i64,
    role: &str,
    content: &str,
    tool_calls_json: Option<&str>,
) {
    conn.execute(
        "INSERT INTO messages(session_id, seq, role, content, reasoning, tool_calls_json, tool_call_id, tool_name, created_at, message_uid, display_kind)
         VALUES (?1, ?2, ?3, ?4, NULL, ?5, NULL, NULL, ?2, ?6, 'message')",
        rusqlite::params![
            session_id,
            seq,
            role,
            content,
            tool_calls_json,
            format!("{session_id}-{seq}")
        ],
    )
    .unwrap();
}

#[test]
fn hermes_rust_schema_excludes_platform_and_orders_sessions_newest_first() {
    let temporary = tempdir().unwrap();
    let db_path = temporary.path().join("state.db");
    let conn = rust_hermes_schema(&db_path);
    for (id, platform, created_at) in [
        ("s-cron", "cron", "2026-12-21T13:00:00Z"),
        ("s-sub", "subagent", "2026-12-21T12:00:00Z"),
        ("s-newest", "cli", "2026-12-21T11:00:00Z"),
        ("s-telegram", "telegram", "2026-12-21T10:00:00Z"),
        ("s-cli", "cli", "2026-12-21T10:00:00Z"),
    ] {
        insert_rust_session(&conn, id, platform, None, created_at);
        insert_rust_message(
            &conn,
            id,
            0,
            "user",
            &format!("Please review session {id} notes"),
            None,
        );
        insert_rust_message(&conn, id, 1, "assistant", &format!("Reviewed {id}."), None);
    }
    drop(conn);

    let importer = HermesSessionImporter::new().with_state_db(&db_path);
    let messages = importer.extract_messages(0);
    let summary: Vec<(&str, Option<&str>)> = messages
        .iter()
        .map(|message| (message.task_input.as_str(), message.session_id.as_deref()))
        .collect();
    assert_eq!(
        summary,
        vec![
            ("Please review session s-newest notes", Some("s-newest")),
            ("Please review session s-cli notes", Some("s-cli")),
            ("Please review session s-telegram notes", Some("s-telegram")),
        ]
    );
}

#[test]
fn hermes_rust_schema_orders_by_seq_and_parses_tool_calls_json() {
    let temporary = tempdir().unwrap();
    let db_path = temporary.path().join("state.db");
    let conn = rust_hermes_schema(&db_path);
    insert_rust_session(&conn, "s", "cli", None, "2026-12-21T10:00:00Z");
    insert_rust_message(&conn, "s", 2, "assistant", "The final answer.", None);
    insert_rust_message(
        &conn,
        "s",
        0,
        "user",
        "Please summarize the release notes",
        None,
    );
    insert_rust_message(
        &conn,
        "s",
        1,
        "assistant",
        "Working on it.",
        Some(r#"[{"id":"call_1","name":"read_file","arguments":{}}]"#),
    );
    insert_rust_message(&conn, "s", 3, "user", "Now verify the final totals", None);
    insert_rust_message(&conn, "s", 4, "assistant", "Verified.", Some("[]"));
    insert_rust_message(&conn, "s", 5, "user", "And check the empty payload", None);
    insert_rust_message(
        &conn,
        "s",
        6,
        "assistant",
        "Empty payload checked.",
        Some(""),
    );
    insert_rust_message(&conn, "s", 7, "user", "And the null payload", None);
    insert_rust_message(&conn, "s", 8, "assistant", "Null payload checked.", None);
    drop(conn);

    let importer = HermesSessionImporter::new().with_state_db(&db_path);
    let messages = importer.extract_from_state_db(&db_path, 0);
    let summary: Vec<(&str, &str)> = messages
        .iter()
        .map(|message| {
            (
                message.task_input.as_str(),
                message.assistant_response.as_deref().unwrap_or(""),
            )
        })
        .collect();
    assert_eq!(
        summary,
        vec![
            ("Please summarize the release notes", "The final answer."),
            ("Now verify the final totals", "Verified."),
            ("And check the empty payload", "Empty payload checked."),
            ("And the null payload", "Null payload checked."),
        ]
    );
    assert!(has_tool_calls(&json!(
        r#"[{"id":"call_1","name":"read_file","arguments":{}}]"#
    )));
    assert!(!has_tool_calls(&json!("[]")));
    assert!(!has_tool_calls(&json!("")));
    assert!(!has_tool_calls(&Value::Null));
}

#[test]
fn hermes_rust_schema_preserves_parent_session_lineage() {
    let temporary = tempdir().unwrap();
    let db_path = temporary.path().join("state.db");
    let conn = rust_hermes_schema(&db_path);
    insert_rust_session(&conn, "root", "cli", None, "2026-12-21T10:00:00Z");
    insert_rust_session(&conn, "child", "cli", Some("root"), "2026-12-21T11:00:00Z");
    for id in ["root", "child"] {
        insert_rust_message(
            &conn,
            id,
            0,
            "user",
            &format!("Please inspect {id} report details"),
            None,
        );
        insert_rust_message(
            &conn,
            id,
            1,
            "assistant",
            &format!("Inspected {id} report."),
            None,
        );
    }
    drop(conn);

    let importer = HermesSessionImporter::new().with_state_db(&db_path);
    let messages = importer.extract_from_state_db(&db_path, 0);
    assert_eq!(messages.len(), 2);
    let child = messages
        .iter()
        .find(|message| message.session_id.as_deref() == Some("child"))
        .unwrap();
    let root = messages
        .iter()
        .find(|message| message.session_id.as_deref() == Some("root"))
        .unwrap();
    assert_eq!(
        child.assistant_response.as_deref(),
        Some("Inspected child report.")
    );
    assert_eq!(child.lineage_root.as_deref(), Some("root"));
    assert_eq!(group_key(child), group_key(root));
}

#[test]
fn hermes_lineage_crosses_import_cap_and_handles_cycles() {
    let temporary = tempdir().unwrap();
    let db_path = temporary.path().join("state.db");
    let links = [
        ("private-root", None),
        ("old", Some("private-root")),
        ("left", Some("old")),
        ("right", Some("private-root")),
        ("next", Some("left")),
        ("other", None),
        ("cycle-a", Some("cycle-b")),
        ("cycle-b", Some("cycle-a")),
        ("leaf", Some("cycle-a")),
    ];
    let conn = Connection::open(&db_path).unwrap();
    conn.execute_batch(
        "CREATE TABLE sessions(id TEXT PRIMARY KEY, parent_session_id TEXT);
         CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT);",
    )
    .unwrap();
    for (index, (session_id, parent)) in links.iter().enumerate() {
        conn.execute(
            "INSERT INTO sessions VALUES (?1, ?2)",
            rusqlite::params![*session_id, *parent],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO messages(session_id, role, content) VALUES (?1, 'user', ?2)",
            rusqlite::params![*session_id, format!("Please review example {index}")],
        )
        .unwrap();
    }
    drop(conn);
    let importer = HermesSessionImporter::new()
        .with_state_db(&db_path)
        .with_max_sessions(7);
    let rows = importer.extract_from_state_db(&db_path, 0);
    assert_eq!(rows.len(), 7);
    let groups: std::collections::HashMap<String, String> = rows
        .iter()
        .map(|row| (row.session_id.clone().unwrap_or_default(), group_key(row)))
        .collect();
    assert_eq!(groups.len(), 7);
    assert_eq!(groups["left"], groups["right"]);
    assert_eq!(groups["left"], groups["next"]);
    assert_ne!(groups["left"], groups["other"]);
    assert_eq!(groups["cycle-a"], groups["cycle-b"]);
    assert_eq!(groups["cycle-a"], groups["leaf"]);
    assert_ne!(groups["cycle-a"], groups["left"]);
    let root_key = group_key(&SessionMessage::new("hermes", "").with_session_id("private-root"));
    assert_eq!(groups["left"], root_key);
    for row in &rows {
        let rendered = provenance_record(row, "test", 1.0).to_string();
        assert!(!rendered.contains("private-root"));
    }
}

#[test]
fn hermes_missing_or_broken_state_db_returns_no_messages() {
    let temporary = tempdir().unwrap();
    let empty_db = temporary.path().join("empty.db");
    let conn = Connection::open(&empty_db).unwrap();
    conn.execute_batch(
        "CREATE TABLE sessions(id TEXT);
         CREATE TABLE messages(id INTEGER, session_id TEXT, role TEXT, content TEXT);",
    )
    .unwrap();
    drop(conn);
    let importer = HermesSessionImporter::new()
        .with_state_db(&empty_db)
        .with_session_dir(temporary.path().join("missing-sessions"));
    assert_eq!(
        importer.extract_messages(0),
        [] as [hermes_evolve_ingest::session_import::SessionMessage; 0]
    );

    let no_tables = temporary.path().join("not-a-db.db");
    fs::write(&no_tables, "not sqlite").unwrap();
    let broken = HermesSessionImporter::new()
        .with_state_db(&no_tables)
        .with_session_dir(temporary.path().join("missing-sessions"));
    assert_eq!(
        broken.extract_messages(0),
        [] as [hermes_evolve_ingest::session_import::SessionMessage; 0]
    );
}

#[test]
fn hermes_sqlite_bounds_oversized_cells_and_limit() {
    assert_eq!(MAX_SQLITE_CELL_BYTES, 4 * 1024 * 1024);
    assert_eq!(MAX_SQLITE_ROWS, 500_000);
    let temporary = tempdir().unwrap();
    let db_path = temporary.path().join("state.db");
    let conn = Connection::open(&db_path).unwrap();
    conn.execute_batch(
        "CREATE TABLE sessions (id TEXT PRIMARY KEY);
         CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT);
         INSERT INTO sessions VALUES ('s');",
    )
    .unwrap();
    let oversized = "X".repeat(MAX_SQLITE_CELL_BYTES + 1);
    conn.execute(
        "INSERT INTO messages(session_id, role, content) VALUES ('s', 'user', ?1)",
        rusqlite::params![oversized],
    )
    .unwrap();
    for (role, content) in [
        ("assistant", "orphan reply"),
        ("user", "Please summarize the release notes"),
        ("assistant", "Here is the summary."),
        ("user", "Please review the second change"),
        ("assistant", "Second answer."),
    ] {
        conn.execute(
            "INSERT INTO messages(session_id, role, content) VALUES ('s', ?1, ?2)",
            rusqlite::params![role, content],
        )
        .unwrap();
    }
    drop(conn);

    let importer = HermesSessionImporter::new()
        .with_state_db(&db_path)
        .with_max_sessions(usize::MAX);
    let one = importer.extract_from_state_db(&db_path, 1);
    assert_eq!(one.len(), 1);
    assert_eq!(one[0].task_input, "Please summarize the release notes");
    assert_eq!(
        one[0].assistant_response.as_deref(),
        Some("Here is the summary.")
    );
    let all = importer.extract_from_state_db(&db_path, 0);
    assert_eq!(all.len(), 2);
}

#[test]
fn bounded_readers_reject_oversized_files_and_stream_transcripts() {
    let temporary = tempdir().unwrap();

    let history = temporary.path().join("history.jsonl");
    let file = fs::File::create(&history).unwrap();
    file.set_len(64 * 1024 * 1024 + 1).unwrap();
    drop(file);
    let importer = ClaudeCodeImporter::new(&history, temporary.path().join("projects"));
    assert!(importer.extract_messages(0, None).is_empty());

    let workspace = temporary.path().join("workspace.yaml");
    let file = fs::File::create(&workspace).unwrap();
    file.set_len(64 * 1024 * 1024 + 1).unwrap();
    drop(file);
    assert_eq!(read_copilot_workspace(&workspace), "");

    let events = temporary.path().join("events.jsonl");
    let file = fs::File::create(&events).unwrap();
    file.set_len(64 * 1024 * 1024 + 1).unwrap();
    drop(file);
    assert!(parse_copilot_events(&events, "s", "p").is_empty());

    let skills = temporary.path().join("skills");
    let big_skill = skills.join("big");
    fs::create_dir_all(&big_skill).unwrap();
    let skill_file = big_skill.join("SKILL.md");
    let file = fs::File::create(&skill_file).unwrap();
    file.set_len(16 * 1024 * 1024 + 1).unwrap();
    drop(file);
    assert!(load_skill_text("big", Some(&skills)).is_err());

    let dataset_dir = temporary.path().join("dataset");
    fs::create_dir_all(&dataset_dir).unwrap();
    let split = dataset_dir.join("train.jsonl");
    let file = fs::File::create(&split).unwrap();
    file.set_len(64 * 1024 * 1024 + 1).unwrap();
    drop(file);
    assert!(hermes_evolve_ingest::dataset_builder::EvalDataset::load(&dataset_dir).is_err());
    assert!(
        hermes_evolve_ingest::dataset_builder::GoldenDatasetLoader::read_examples(
            &split, None, false
        )
        .is_err()
    );

    let session = temporary.path().join("S-big.jsonl");
    let mut body = String::new();
    body.push_str(&"x".repeat(hermes_evolve_ingest::session_import::MAX_LINE_BYTES + 1));
    body.push('\n');
    body.push_str(
        &claude_rec("user", json!("Please review the streamed transcript"), "S1").to_string(),
    );
    body.push('\n');
    body.push_str(
        &claude_rec(
            "assistant",
            json!([{"type": "text", "text": "Streamed reply"}]),
            "S1",
        )
        .to_string(),
    );
    body.push('\n');
    fs::write(&session, body).unwrap();
    let is_secret = |text: &str| contains_secret(text);
    let pairs = hermes_evolve_ingest::external_importers::parse_claude_project_session(
        &session, "p", &is_secret,
    );
    assert_eq!(pairs.len(), 1);
    assert_eq!(pairs[0].task_input, "Please review the streamed transcript");
}

#[cfg(unix)]
#[test]
fn copilot_legacy_skills_and_transcripts_refuse_symlinks() {
    use std::os::unix::fs::symlink;

    let temporary = tempdir().unwrap();

    let copilot = temporary.path().join("copilot");
    copilot_session(
        &copilot,
        "real",
        "/real",
        &[
            json!({"type": "user.message", "data": {"content": "sort these emails into categories"}}),
            json!({"type": "assistant.message", "data": {"content": "done sorting emails"}}),
        ],
    );
    let outside_session = temporary.path().join("outside-session");
    fs::create_dir_all(&outside_session).unwrap();
    let outside_workspace = temporary.path().join("outside-workspace.yaml");
    fs::write(&outside_workspace, "cwd: /outside\n").unwrap();
    let outside_events = temporary.path().join("outside-events.jsonl");
    write_jsonl(
        &outside_events,
        &[
            json!({"type": "user.message", "data": {"content": "link prompt is long enough"}}),
            json!({"type": "assistant.message", "data": {"content": "link reply"}}),
        ],
    );
    symlink(&outside_workspace, outside_session.join("workspace.yaml")).unwrap();
    symlink(&outside_events, outside_session.join("events.jsonl")).unwrap();
    symlink(&outside_session, copilot.join("linked")).unwrap();
    let fake_session = copilot.join("fake");
    fs::create_dir_all(&fake_session).unwrap();
    fs::write(fake_session.join("workspace.yaml"), "cwd: /fake\n").unwrap();
    symlink(&outside_events, fake_session.join("events.jsonl")).unwrap();
    let copilot_messages = CopilotImporter::new(&copilot).extract_messages(0);
    assert_eq!(copilot_messages.len(), 1);
    assert_eq!(copilot_messages[0].session_id.as_deref(), Some("real"));
    assert_eq!(
        read_copilot_workspace(&outside_session.join("workspace.yaml")),
        ""
    );
    assert_eq!(read_copilot_workspace(&outside_events), "");

    let legacy = temporary.path().join("sessions");
    fs::create_dir_all(&legacy).unwrap();
    let payload = json!({"messages": [
        {"role": "user", "content": "Please summarize the legacy session"},
        {"role": "assistant", "content": "Legacy reply."}
    ]});
    fs::write(legacy.join("real.json"), payload.to_string()).unwrap();
    let outside_json = temporary.path().join("outside.json");
    fs::write(&outside_json, payload.to_string()).unwrap();
    symlink(&outside_json, legacy.join("link.json")).unwrap();
    let importer = HermesSessionImporter::new()
        .with_state_db(temporary.path().join("missing.db"))
        .with_session_dir(&legacy);
    let legacy_messages = importer.extract_messages(0);
    assert_eq!(legacy_messages.len(), 1);
    let link_root = temporary.path().join("legacy-link");
    symlink(&legacy, &link_root).unwrap();
    let linked_importer = HermesSessionImporter::new()
        .with_state_db(temporary.path().join("missing.db"))
        .with_session_dir(&link_root);
    assert!(linked_importer.extract_messages(0).is_empty());

    let skills = temporary.path().join("skills");
    let good = skills.join("good");
    fs::create_dir_all(&good).unwrap();
    fs::write(good.join("SKILL.md"), "Good skill body.").unwrap();
    let outside_skill = temporary.path().join("outside-skill");
    fs::create_dir_all(&outside_skill).unwrap();
    fs::write(outside_skill.join("SKILL.md"), "Outside skill body.").unwrap();
    symlink(&outside_skill, skills.join("linked-skill")).unwrap();
    let file_link = skills.join("file-link");
    fs::create_dir_all(&file_link).unwrap();
    symlink(outside_skill.join("SKILL.md"), file_link.join("SKILL.md")).unwrap();
    let vendor = temporary.path().join("vendor");
    let nested = vendor.join("nested");
    fs::create_dir_all(&nested).unwrap();
    fs::write(nested.join("SKILL.md"), "Nested outside skill.").unwrap();
    symlink(&vendor, skills.join("vendor-link")).unwrap();
    assert_eq!(
        load_skill_text("good", Some(&skills)).unwrap().1,
        "Good skill body."
    );
    assert!(load_skill_text("linked-skill", Some(&skills)).is_err());
    assert!(load_skill_text("file-link", Some(&skills)).is_err());
    assert!(load_skill_text("nested", Some(&skills)).is_err());
    let linked_skills = temporary.path().join("skills-link");
    symlink(&skills, &linked_skills).unwrap();
    assert!(load_skill_text("good", Some(&linked_skills)).is_err());

    let record_file = temporary.path().join("S1.jsonl");
    write_jsonl(
        &record_file,
        &[
            claude_rec("user", json!("Please review the direct transcript"), "S1"),
            claude_rec(
                "assistant",
                json!([{"type": "text", "text": "Transcript reply"}]),
                "S1",
            ),
        ],
    );
    let linked_transcript = temporary.path().join("linked.jsonl");
    symlink(&record_file, &linked_transcript).unwrap();
    let is_secret = |text: &str| contains_secret(text);
    assert!(
        hermes_evolve_ingest::external_importers::parse_claude_project_session(
            &linked_transcript,
            "p",
            &is_secret
        )
        .is_empty()
    );
}

#[test]
fn skill_category_discovery_is_lexicographically_deterministic() {
    let temporary = tempdir().unwrap();
    let skills = temporary.path().join("skills");
    fs::create_dir_all(skills.join("z-category").join("shared-skill")).unwrap();
    fs::write(
        skills
            .join("z-category")
            .join("shared-skill")
            .join("SKILL.md"),
        "z body",
    )
    .unwrap();
    fs::create_dir_all(skills.join("a-category").join("shared-skill")).unwrap();
    fs::write(
        skills
            .join("a-category")
            .join("shared-skill")
            .join("SKILL.md"),
        "a body",
    )
    .unwrap();

    let (name, text) = load_skill_text("shared-skill", Some(&skills)).unwrap();
    assert_eq!(name, "shared-skill");
    assert_eq!(text, "a body");
}

#[test]
fn oversized_transcript_line_closes_the_open_turn() {
    let temporary = tempdir().unwrap();
    let session = temporary.path().join("session.jsonl");
    let mut body = String::new();
    for value in [
        claude_rec("user", json!("Please inspect the report"), "S1"),
        claude_rec(
            "assistant",
            json!([{"type": "text", "text": "first reply"}]),
            "S1",
        ),
    ] {
        body.push_str(&value.to_string());
        body.push('\n');
    }
    body.push_str(&"x".repeat(MAX_LINE_BYTES + 1));
    body.push('\n');
    body.push_str(
        &claude_rec(
            "assistant",
            json!([{"type": "text", "text": "second reply"}]),
            "S1",
        )
        .to_string(),
    );
    body.push('\n');
    fs::write(&session, body).unwrap();

    let is_secret = |text: &str| contains_secret(text);
    let pairs = hermes_evolve_ingest::external_importers::parse_claude_project_session(
        &session, "p", &is_secret,
    );
    assert_eq!(pairs.len(), 1);
    assert_eq!(pairs[0].task_input, "Please inspect the report");
    assert_eq!(pairs[0].assistant_response.as_deref(), Some("first reply"));
}

#[cfg(unix)]
#[test]
fn state_db_symlink_is_refused() {
    use std::os::unix::fs::symlink;

    let temporary = tempdir().unwrap();
    let real = temporary.path().join("state.db");
    fs::write(&real, "not a database").unwrap();
    let linked = temporary.path().join("linked.db");
    symlink(&real, &linked).unwrap();
    let importer = HermesSessionImporter::new().with_state_db(&linked);
    assert!(importer.extract_messages(0).is_empty());
    assert!(importer.extract_from_state_db(&linked, 0).is_empty());
}

#[test]
fn integer_session_ids_resolve_lineage_roots() {
    let temporary = tempdir().unwrap();
    let db_path = temporary.path().join("state.db");
    let conn = Connection::open(&db_path).unwrap();
    conn.execute_batch(
        "CREATE TABLE sessions (id INTEGER PRIMARY KEY, parent_session_id INTEGER);
         CREATE TABLE messages (
             id INTEGER PRIMARY KEY,
             session_id INTEGER,
             role TEXT,
             content TEXT,
             tool_calls TEXT
         );",
    )
    .unwrap();
    conn.execute_batch(
        "INSERT INTO sessions(id, parent_session_id) VALUES (1, NULL);
         INSERT INTO sessions(id, parent_session_id) VALUES (2, 1);",
    )
    .unwrap();
    for (session, prompt, reply) in [
        (1_i64, "Please inspect the root report", "Root reply"),
        (2_i64, "Please inspect the child report", "Child reply"),
    ] {
        conn.execute(
            "INSERT INTO messages(session_id, role, content, tool_calls) VALUES (?1, 'user', ?2, '[]')",
            rusqlite::params![session, prompt],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO messages(session_id, role, content, tool_calls) VALUES (?1, 'assistant', ?2, '[]')",
            rusqlite::params![session, reply],
        )
        .unwrap();
    }
    drop(conn);

    let importer = HermesSessionImporter::new().with_state_db(&db_path);
    let messages = importer.extract_from_state_db(&db_path, 0);
    assert_eq!(messages.len(), 2);
    let child = messages
        .iter()
        .find(|message| message.session_id.as_deref() == Some("2"))
        .unwrap();
    let root = messages
        .iter()
        .find(|message| message.session_id.as_deref() == Some("1"))
        .unwrap();
    assert_eq!(child.lineage_root.as_deref(), Some("1"));
    assert_eq!(group_key(child), group_key(root));
}
