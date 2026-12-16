"""Opt-in extraction of reviewable skill-routing corrections from Hermes state.db."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

from evolution.routing.catalog import SkillCatalog
from evolution.routing.dataset import (
    IntegrityReport,
    RoutingDataset,
    RoutingExample,
    check_integrity,
    examples_from_events,
)

_REQUIRED_COLUMNS = {
    "sessions": {"id", "source", "started_at"},
    "messages": {"id", "session_id", "role", "content", "tool_calls", "active"},
}
_SCAFFOLD = re.compile(
    r'^\[IMPORTANT: The user has invoked the "([^"]+)" skill, indicating they want '
    r"you to follow its instructions\. The full skill content is loaded below\.\]"
)
_INSTRUCTION_MARKER = "The user has provided the following instruction alongside the skill invocation: "
_EXCLUDED_SOURCES = ("subagent", "cron")


@dataclass(frozen=True)
class SessionDBResult:
    examples: list[RoutingExample]
    sessions_scanned: int
    messages_scanned: int
    corrections_seen: int
    rejected: dict[str, int]


@dataclass
class _SessionState:
    query: Optional[str] = None
    assistant_seen: bool = False
    skill_names: set[str] = field(default_factory=set)
    ambiguous: bool = False

    def reset(self, query: Optional[str] = None) -> None:
        self.query = query
        self.assistant_seen = False
        self.skill_names.clear()
        self.ambiguous = False


def _read_only_connection(path: Path) -> sqlite3.Connection:
    """Open only an existing DB in SQLite read-only mode."""
    try:
        conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=10)
        conn.execute("PRAGMA query_only = ON")
        return conn
    except sqlite3.Error as exc:
        raise ValueError("could not open SessionDB read-only") from exc


def _validate_schema(conn: sqlite3.Connection) -> None:
    for table, required in _REQUIRED_COLUMNS.items():
        try:
            columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        except sqlite3.Error as exc:
            raise ValueError("incompatible SessionDB schema") from exc
        if not required <= columns:
            raise ValueError("incompatible SessionDB schema")


def _tool_calls(value: object, catalog: SkillCatalog) -> tuple[set[str], bool]:
    """Return skill_view names and whether serialized calls are ambiguous."""
    if value in (None, ""):
        return set(), False
    try:
        calls = json.loads(value) if isinstance(value, str) else None
    except (TypeError, ValueError):
        return set(), True
    if not isinstance(calls, list):
        return set(), True

    names: set[str] = set()
    for call in calls:
        if not isinstance(call, dict):
            return names, True
        function = call.get("function")
        if not isinstance(function, dict):
            continue
        if function.get("name") != "skill_view":
            continue
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            return names, True
        try:
            args = json.loads(arguments)
        except (TypeError, ValueError):
            return names, True
        if not isinstance(args, dict) or not isinstance(args.get("name"), str) or not args["name"].strip():
            return names, True
        name = args["name"].strip()
        if name not in catalog.names:
            return names, True
        names.add(name)
    return names, False


def _manual_skill(content: object) -> Optional[str]:
    """Return only a bare, single-skill scaffold; user-supplied instructions are ambiguous."""
    if not isinstance(content, str):
        return None
    match = _SCAFFOLD.match(content)
    if match is None or _INSTRUCTION_MARKER in content:
        return None
    return match.group(1).strip()


def _is_skill_scaffold(content: object) -> bool:
    return isinstance(content, str) and content.startswith(
        "[IMPORTANT: The user has invoked the "
    )


def _example_id(query: str, expected: str) -> str:
    payload = json.dumps([_canonical_query(query), expected], ensure_ascii=False, separators=(",", ":"))
    return "sessiondb-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canonical_query(query: str) -> str:
    folded = unicodedata.normalize("NFKC", query).casefold()
    return " ".join(folded.split())


def extract_sessiondb(db_path: Path, catalog: SkillCatalog) -> SessionDBResult:
    """Extract conservative manual skill corrections from a current Hermes state.db.

    The transcript is read in durable message-id order within each session. A bare
    single-skill scaffold is a correction only when it follows an ordinary user
    request and an assistant response with either no skill selection or one
    distinct, different ``skill_view`` selection.
    """
    conn = _read_only_connection(Path(db_path))
    rejected: dict[str, int] = {}
    sessions: set[str] = set()
    messages_scanned = 0
    corrections_seen = 0
    unique: dict[str, dict] = {}
    conflicts: set[str] = set()

    def reject(reason: str) -> None:
        rejected[reason] = rejected.get(reason, 0) + 1

    try:
        conn.execute("BEGIN")
        _validate_schema(conn)
        rows = conn.execute(
            "SELECT s.id, s.source, m.id, m.role, m.content, m.tool_calls "
            "FROM sessions AS s JOIN messages AS m ON m.session_id = s.id "
            "WHERE m.active = 1 "
            "AND COALESCE(s.source, '') NOT IN (?, ?) "
            "ORDER BY s.started_at, s.id, m.id",
            _EXCLUDED_SOURCES,
        )
        current_session = None
        state = _SessionState()
        for session_id, _source, _message_id, role, content, calls in rows:
            messages_scanned += 1
            if session_id != current_session:
                current_session = session_id
                sessions.add(session_id)
                state = _SessionState()

            if role == "user":
                manual_skill = _manual_skill(content)
                if manual_skill is not None:
                    corrections_seen += 1
                    if manual_skill not in catalog.names:
                        reject("unknown_skill")
                    elif not state.query or not state.query.strip():
                        reject("missing_query")
                    elif not state.assistant_seen:
                        reject("no_assistant_response")
                    elif state.ambiguous or len(state.skill_names) > 1:
                        reject("ambiguous_selection")
                    elif state.skill_names == {manual_skill}:
                        reject("already_loaded")
                    else:
                        event = {"query": state.query, "manual_skill": manual_skill}
                        key = _canonical_query(state.query)
                        if not any(char.isalnum() for char in key):
                            reject("empty_query")
                        elif key in unique and unique[key]["manual_skill"] != manual_skill:
                            conflicts.add(key)
                            reject("conflicting_duplicate")
                        elif key in unique:
                            reject("duplicate")
                        else:
                            unique[key] = event
                    state.reset()
                    continue
                if _is_skill_scaffold(content):
                    reject("ambiguous_scaffold")
                    state.reset()
                    continue

                if not isinstance(content, str) or not content.strip():
                    state.reset()
                    if isinstance(content, str):
                        reject("empty_message")
                    continue
                state.reset(content.strip())
                continue

            if role == "assistant":
                names, ambiguous = _tool_calls(calls, catalog)
                state.skill_names.update(names)
                state.ambiguous = state.ambiguous or ambiguous
                state.assistant_seen = True

        rows.close()
    except sqlite3.Error as exc:
        raise ValueError("could not read SessionDB") from exc
    finally:
        conn.close()

    candidate_events = [
        event for key, event in unique.items() if key not in conflicts
    ]
    examples = examples_from_events(candidate_events, source="sessiondb")
    review_note = "weak supervision from a manual correction; human review required"
    examples = [
        replace(example, id=_example_id(example.query, example.expected or ""),
                notes=review_note)
        for example in examples
    ]
    return SessionDBResult(
        examples=examples,
        sessions_scanned=len(sessions),
        messages_scanned=messages_scanned,
        corrections_seen=corrections_seen,
        rejected=rejected,
    )


def check_training_leakage(
    candidates: list[RoutingExample],
    held_out: RoutingDataset,
    catalog: SkillCatalog,
    near_dup_jaccard: float = 0.8,
) -> IntegrityReport:
    """Check train candidates against supplied dev/test rows with routing integrity rules."""
    held_rows = [example for example in held_out.examples if example.split in {"dev", "test"}]
    if not held_rows:
        return IntegrityReport(errors=["held-out dataset has no dev/test examples"])
    combined = RoutingDataset([
        *candidates,
        *(replace(example) for example in held_rows),
    ])
    return check_integrity(
        combined, catalog, near_dup_jaccard=near_dup_jaccard, blind=False,
    )
