import json
import sqlite3
from pathlib import Path

import pytest

from evolution.routing.catalog import SkillCatalog, SkillEntry
from evolution.routing.cli import main
from evolution.routing.dataset import RoutingDataset, RoutingExample
from evolution.routing.sessiondb import (
    check_training_leakage,
    extract_sessiondb,
)


CATALOG = SkillCatalog((
    SkillEntry("skill-a", "Handle unique alpha workflows."),
    SkillEntry("skill-b", "Handle unique beta workflows."),
))


def _db(path: Path, sessions: tuple[str, ...] = ("session-private-1",)) -> None:
    with sqlite3.connect(path) as conn:
        conn.executescript("""
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                started_at REAL NOT NULL
            );
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(id),
                role TEXT NOT NULL,
                content TEXT,
                tool_call_id TEXT,
                tool_calls TEXT,
                tool_name TEXT,
                timestamp REAL NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                _compressed_summary INTEGER NOT NULL DEFAULT 0,
                compacted INTEGER NOT NULL DEFAULT 0
            );
        """)
        for i, session_id in enumerate(sessions):
            conn.execute(
                "INSERT INTO sessions(id, source, started_at) VALUES (?, 'cli', ?)",
                (session_id, float(i)),
            )


def _call(skill: str) -> str:
    return json.dumps([{
        "id": "call-1",
        "type": "function",
        "function": {
            "name": "skill_view",
            "arguments": json.dumps({"name": skill}),
        },
    }])


def _scaffold(skill: str, instruction: str = "") -> str:
    content = (
        f'[IMPORTANT: The user has invoked the "{skill}" skill, indicating they want '
        "you to follow its instructions. The full skill content is loaded below.]\n\n"
        f"Private body for {skill}."
    )
    if instruction:
        content += (
            "\nThe user has provided the following instruction alongside the skill invocation: "
            + instruction
        )
    return content


def _insert(conn, session_id: str, role: str, content: str | None = None,
            tool_calls: str | None = None, active: int = 1) -> None:
    conn.execute(
        "INSERT INTO messages(session_id, role, content, tool_calls, active, timestamp) "
        "VALUES (?, ?, ?, ?, ?, 0)",
        (session_id, role, content, tool_calls, active),
    )


def _correction_db(path: Path, *, selected: str | None = None,
                   correction: str = "skill-b",
                   query: str = "Please trace the rare cobalt failure in this request.") -> None:
    _db(path)
    with sqlite3.connect(path) as conn:
        _insert(conn, "session-private-1", "user", query)
        if selected is not None:
            _insert(conn, "session-private-1", "assistant", tool_calls=_call(selected))
            _insert(conn, "session-private-1", "tool", '{"skill":"private response"}')
        _insert(conn, "session-private-1", "assistant", "I could not route that request.")
        _insert(conn, "session-private-1", "user", _scaffold(correction))


def test_extracts_missed_and_incorrect_skill_corrections(tmp_path):
    missed = tmp_path / "missed.db"
    incorrect = tmp_path / "incorrect.db"
    _correction_db(missed)
    _correction_db(incorrect, selected="skill-a")

    missed_result = extract_sessiondb(missed, CATALOG)
    incorrect_result = extract_sessiondb(incorrect, CATALOG)

    assert [(e.query, e.expected, e.split) for e in missed_result.examples] == [
        ("Please trace the rare cobalt failure in this request.", "skill-b", "train")
    ]
    assert [(e.query, e.expected) for e in incorrect_result.examples] == [
        ("Please trace the rare cobalt failure in this request.", "skill-b")
    ]


def test_ignores_correct_load_unknown_skill_and_unrelated_slash_command(tmp_path):
    correct = tmp_path / "correct.db"
    _correction_db(correct, selected="skill-b")
    unknown = tmp_path / "unknown.db"
    _correction_db(unknown, correction="not-in-catalog")
    unknown_selection = tmp_path / "unknown-selection.db"
    _db(unknown_selection)
    with sqlite3.connect(unknown_selection) as conn:
        _insert(conn, "session-private-1", "user", "Please trace the rare cobalt failure.")
        _insert(conn, "session-private-1", "assistant", tool_calls=_call("old-skill"))
        _insert(conn, "session-private-1", "user", _scaffold("skill-b"))
    unrelated = tmp_path / "unrelated.db"
    _db(unrelated)
    with sqlite3.connect(unrelated) as conn:
        _insert(conn, "session-private-1", "user", "Please trace the rare cobalt failure.")
        _insert(conn, "session-private-1", "assistant", "Try /help for commands.")
        _insert(conn, "session-private-1", "user", "/help")

    assert not extract_sessiondb(correct, CATALOG).examples
    assert not extract_sessiondb(unknown, CATALOG).examples
    assert not extract_sessiondb(unknown_selection, CATALOG).examples
    assert not extract_sessiondb(unrelated, CATALOG).examples


def test_ignores_malformed_tool_calls_and_empty_queries(tmp_path):
    malformed = tmp_path / "malformed.db"
    _db(malformed)
    with sqlite3.connect(malformed) as conn:
        _insert(conn, "session-private-1", "user", "A useful request with enough detail.")
        _insert(conn, "session-private-1", "assistant", tool_calls='[{"function":')
        _insert(conn, "session-private-1", "user", _scaffold("skill-b"))

    empty = tmp_path / "empty.db"
    _db(empty)
    with sqlite3.connect(empty) as conn:
        _insert(conn, "session-private-1", "user", "  ")
        _insert(conn, "session-private-1", "user", _scaffold("skill-b"))

    assert not extract_sessiondb(malformed, CATALOG).examples
    assert not extract_sessiondb(empty, CATALOG).examples


def test_preserves_non_ascii_user_queries(tmp_path):
    path = tmp_path / "unicode.db"
    _correction_db(path, query="請幫我找出這個罕見的故障")

    examples = extract_sessiondb(path, CATALOG).examples

    assert len(examples) == 1
    assert examples[0].query == "請幫我找出這個罕見的故障"


def test_does_not_associate_messages_across_sessions(tmp_path):
    path = tmp_path / "sessions.db"
    _db(path, ("session-private-a", "session-private-b"))
    with sqlite3.connect(path) as conn:
        _insert(conn, "session-private-a", "user", "Find the rare cobalt failure.")
        _insert(conn, "session-private-a", "assistant", "I could not route this.")
        _insert(conn, "session-private-b", "user", _scaffold("skill-b"))

    assert not extract_sessiondb(path, CATALOG).examples


def test_skips_generated_subagent_and_cron_sessions(tmp_path):
    path = tmp_path / "generated.db"
    _db(path, ("subagent-session", "cron-session"))
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE sessions SET source = 'subagent' WHERE id = 'subagent-session'")
        conn.execute("UPDATE sessions SET source = 'cron' WHERE id = 'cron-session'")
        for session_id in ("subagent-session", "cron-session"):
            _insert(conn, session_id, "user", "Find the rare cobalt failure.")
            _insert(conn, session_id, "assistant", "No skill selected.")
            _insert(conn, session_id, "user", _scaffold("skill-b"))

    assert not extract_sessiondb(path, CATALOG).examples


def test_deduplicates_corrections_and_uses_deterministic_non_session_ids(tmp_path):
    path = tmp_path / "duplicates.db"
    _db(path, ("session-private-a", "session-private-b"))
    with sqlite3.connect(path) as conn:
        for session_id in ("session-private-a", "session-private-b"):
            _insert(conn, session_id, "user", "Find the rare cobalt failure.")
            _insert(conn, session_id, "assistant", "No skill selected.")
            _insert(conn, session_id, "user", _scaffold("skill-b"))

    first = extract_sessiondb(path, CATALOG).examples
    second = extract_sessiondb(path, CATALOG).examples

    assert len(first) == 1
    assert first[0].id == second[0].id
    assert "session-private" not in first[0].id
    assert [e.id for e in first] == sorted(e.id for e in first)


def test_output_order_follows_stable_session_and_message_order(tmp_path):
    path = tmp_path / "ordered.db"
    _db(path)
    with sqlite3.connect(path) as conn:
        for query, skill in (
            ("First request about rare cobalt failures.", "skill-a"),
            ("Second request about unusual glacier routing.", "skill-b"),
        ):
            _insert(conn, "session-private-1", "user", query)
            _insert(conn, "session-private-1", "assistant", "No skill selected.")
            _insert(conn, "session-private-1", "user", _scaffold(skill))

    first = extract_sessiondb(path, CATALOG).examples
    second = extract_sessiondb(path, CATALOG).examples

    assert [example.query for example in first] == [
        "First request about rare cobalt failures.",
        "Second request about unusual glacier routing.",
    ]
    assert [example.id for example in first] == [example.id for example in second]


def test_skips_ambiguous_stacked_or_instruction_bearing_corrections(tmp_path):
    path = tmp_path / "ambiguous.db"
    _db(path, ("session-private-a", "session-private-b"))
    with sqlite3.connect(path) as conn:
        _insert(conn, "session-private-a", "user", "Find a rare cobalt failure.")
        _insert(conn, "session-private-a", "assistant", tool_calls=json.dumps([
            json.loads(_call("skill-a"))[0],
            json.loads(_call("skill-b"))[0],
        ]))
        _insert(conn, "session-private-a", "user", _scaffold("skill-b"))
        _insert(conn, "session-private-b", "user", "First unrelated request.")
        _insert(conn, "session-private-b", "assistant", "Answered.")
        _insert(conn, "session-private-b", "user", "A new unrelated request.")
        _insert(conn, "session-private-b", "user", _scaffold("skill-b"))
        _insert(conn, "session-private-b", "user", "Another request.")
        _insert(conn, "session-private-b", "user", _scaffold("skill-a", "do this new task"))
        _insert(conn, "session-private-b", "user", (
            '[IMPORTANT: The user has invoked the "/skill-a /skill-b" stacked skill bundle, '
            'loading 2 skills together.]\nSkills loaded: skill-a, skill-b'
        ))

    assert not extract_sessiondb(path, CATALOG).examples


def test_conflicting_duplicate_corrections_are_rejected(tmp_path):
    path = tmp_path / "conflicting.db"
    _db(path, ("session-private-a", "session-private-b"))
    with sqlite3.connect(path) as conn:
        for session_id, skill in (("session-private-a", "skill-a"),
                                  ("session-private-b", "skill-b")):
            _insert(conn, session_id, "user", "Find the rare cobalt failure.")
            _insert(conn, session_id, "assistant", "No skill selected.")
            _insert(conn, session_id, "user", _scaffold(skill))

    assert not extract_sessiondb(path, CATALOG).examples


@pytest.mark.parametrize("bad_schema", [
    "CREATE TABLE sessions (id TEXT); CREATE TABLE messages (id INTEGER, role TEXT);",
])
def test_rejects_missing_or_incompatible_schema(tmp_path, bad_schema):
    path = tmp_path / "bad.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(bad_schema)

    with pytest.raises(ValueError, match="schema"):
        extract_sessiondb(path, CATALOG)


def test_rejects_missing_database_without_creating_it(tmp_path):
    path = tmp_path / "missing.db"

    with pytest.raises((OSError, ValueError)):
        extract_sessiondb(path, CATALOG)

    assert not path.exists()


def test_reads_database_without_modifying_it(tmp_path):
    path = tmp_path / "readonly.db"
    _correction_db(path)
    before = path.read_bytes()

    extract_sessiondb(path, CATALOG)

    assert path.read_bytes() == before
    with sqlite3.connect(path) as conn:
        assert conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall() == [("messages",), ("sessions",)]


def test_held_out_exact_and_near_duplicate_leakage_is_reported():
    exact_candidate = RoutingExample(
        "candidate-1", "Tell me about the rare cobalt failure.", "skill-b",
        split="train",
    )
    exact_holdout = RoutingExample(
        "held-1", "Tell me about the rare cobalt failure.", "skill-b",
        split="test",
    )
    exact = check_training_leakage([exact_candidate], RoutingDataset([exact_holdout]), CATALOG)
    assert any("identical query" in error for error in exact.errors)

    near_candidate = RoutingExample(
        "candidate-2", "Please locate the rare cobalt failure in production after reboot today.",
        "skill-b", split="train",
    )
    near_holdout = RoutingExample(
        "held-2", "Please locate the rare cobalt failure in staging after reboot today.",
        "skill-b", split="test",
    )
    near = check_training_leakage([near_candidate], RoutingDataset([near_holdout]), CATALOG)
    assert any("near-duplicate" in error for error in near.errors)


def test_cli_emits_only_train_candidates_and_aggregate_counts(tmp_path, capsys):
    db = tmp_path / "state.db"
    _correction_db(db)
    heldout = tmp_path / "heldout.jsonl"
    RoutingDataset([RoutingExample(
        "heldout", "A separate request about glacier navigation.",
        "skill-a", split="test",
    )]).save(heldout)
    heldout_before = heldout.read_bytes()
    output = tmp_path / "reviewed.jsonl"

    assert main([
        "mine-sessiondb", "--db", str(db), "--skills-dir", str(_skills(tmp_path)),
        "--dataset", str(heldout), "--output", str(output),
    ]) == 0

    candidates = RoutingDataset.load(output)
    assert len(candidates.examples) == 1
    assert {example.split for example in candidates.examples} == {"train"}
    assert candidates.examples[0].source == "sessiondb"
    assert "weak" in candidates.examples[0].notes.lower() or "review" in candidates.examples[0].notes.lower()
    assert "rare cobalt failure" not in capsys.readouterr().out
    assert heldout.read_bytes() == heldout_before


def _skills(tmp_path: Path) -> Path:
    root = tmp_path / "skills"
    for name in ("skill-a", "skill-b"):
        skill = root / name
        skill.mkdir(parents=True, exist_ok=True)
        (skill / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Handle {name} work.\n---\n"
        )
    return root


def test_cli_requires_explicit_output_and_never_overwrites(tmp_path, capsys):
    db = tmp_path / "state.db"
    _correction_db(db)
    heldout = tmp_path / "heldout.jsonl"
    RoutingDataset([RoutingExample(
        "heldout", "A separate request about glacier navigation.",
        "skill-a", split="test",
    )]).save(heldout)
    output = tmp_path / "reviewed.jsonl"
    output.write_text("do not replace\n")
    before = output.read_text()

    assert main([
        "mine-sessiondb", "--db", str(db), "--skills-dir", str(_skills(tmp_path)),
        "--dataset", str(heldout), "--output", str(output),
    ]) == 2
    assert output.read_text() == before

    with pytest.raises(SystemExit):
        main([
            "mine-sessiondb", "--db", str(db), "--skills-dir", str(_skills(tmp_path)),
            "--dataset", str(heldout),
        ])


def test_cli_refuses_held_out_leakage_without_creating_output(tmp_path, capsys):
    query = "Tell me about the rare cobalt failure."
    db = tmp_path / "state.db"
    _correction_db(db, query=query)
    heldout = tmp_path / "heldout.jsonl"
    RoutingDataset([RoutingExample(
        "heldout", query, "skill-b", split="test",
    )]).save(heldout)
    output = tmp_path / "reviewed.jsonl"

    assert main([
        "mine-sessiondb", "--db", str(db), "--skills-dir", str(_skills(tmp_path)),
        "--dataset", str(heldout), "--output", str(output),
    ]) == 2

    assert not output.exists()
    captured = capsys.readouterr()
    assert "leakage_errors" in captured.err
    assert query not in captured.err
