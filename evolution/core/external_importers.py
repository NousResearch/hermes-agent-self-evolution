"""Import session data from external AI tools into golden eval datasets.

Bridges the gap between existing tool usage (Claude Code, GitHub Copilot)
and Hermes self-evolution by mining real session history for skill-relevant
evaluation examples. Solves the cold-start problem: new Hermes users don't
have golden datasets, but they do have session history from tools they
already use.

Supported sources:
  - Claude Code (~/.claude/history.jsonl) — user inputs only; with
    --claude-projects also ~/.claude/projects/*/<session>.jsonl (prompt + reply)
  - GitHub Copilot (~/.copilot/session-state/*/events.jsonl) — full conversations
  - Hermes Agent ($HERMES_HOME/state.db, legacy sessions/*.json) — user + assistant

Usage as standalone CLI:
    python -m evolution.core.external_importers \\
        --source all --skill my-skill --dry-run

    python -m evolution.core.external_importers \\
        --source claude-code --skill my-skill --model openrouter/qwen/qwen4-35b-a3b

Usage from evolve_skill.py:
    python -m evolution.skills.evolve_skill --skill my-skill --eval-source sessiondb
"""

import hashlib
import json
import os
import random
import re
import sqlite3
from pathlib import Path
from typing import Iterable, Optional

import click
import dspy
from rich.console import Console
from rich.progress import Progress

from evolution.core.dataset_builder import EvalExample, EvalDataset, task_vote_key
from evolution.core.models import BudgetedLM, TrackedChainOfThought
from evolution.core.session_import import (
    SkillRanker,
    contains_extra_secret,
    group_key,
    iter_claude_project_files,
    normalize_prompt,
    parse_claude_project_session,
    provenance_record,
    scrub_for_dataset,
)

console = Console()

# ── Secret Detection ──────────────────────────────────────────────────────

# Patterns that indicate secrets — NEVER include these in datasets.
# Each pattern is intentionally anchored to known key formats to minimize
# false positives on normal prose.
SECRET_PATTERNS = re.compile(
    r'('
    r'sk-ant-api\S+'           # Anthropic API keys
    r'|sk-or-v1-\S+'          # OpenRouter API keys
    r'|sk-\S{20,}'            # Generic OpenAI-style keys (20+ chars after sk-)
    r'|authorization["\x27]?\s*:\s*["\x27]?(?:bearer|basic)\s+\S+'
    r'|github_pat_\S+'
    r'|gho_\S+'
    r'|ghp_\S+'               # GitHub personal access tokens
    r'|ghu_\S+'               # GitHub user tokens
    r'|xoxb-\S+'              # Slack bot tokens
    r'|xapp-\S+'              # Slack app tokens
    r'|ntn_\S+'               # Notion integration tokens
    r'|AKIA[0-9A-Z]{16}'      # AWS access key IDs
    r'|Bearer\s+\S{20,}'      # Bearer auth headers (20+ char tokens)
    r'|-----BEGIN\s+(RSA\s+)?PRIVATE\sKEY-----'  # PEM private keys
    r'|ANTHROPIC_API_KEY'      # Known env var names (exact match)
    r'|OPENAI_API_KEY'
    r'|OPENROUTER_API_KEY'
    r'|SLACK_BOT_TOKEN'
    r'|GITHUB_TOKEN'
    r'|AWS_SECRET_ACCESS_KEY'
    r'|DATABASE_URL'
    r"|\b(?:password|secret|client[_-]?secret|(?:access|refresh|auth|id)[_-]?token)\s*[=:]\s*\S+"
    r"|\btoken\s*[=:]\s*\S{10,}"  # retain the unquoted assignment policy
    # Quoted keys in pasted JSON/dicts, including JSON-encoded text. Only
    # skip literal null and empty fields, not the string "null".
    r"|\b(?:password|secret|client[_-]?secret|(?:access|refresh|auth|id)[_-]?token)"
    r"\\*[\"']\s*[=:]\s*(?!null\s*(?:[,}\]]|$)|(?P<empty>\\*[\"'])(?P=empty))\S"
    # Count inside the value: commas and spaces can be token characters,
    # but a closing delimiter and the next field never count toward ten.
    r"|\b(?:token|api[_-]?key)\\*[\"']\s*[=:]\s*"
    # A backslash at this encoding depth is the delimiter's slash prefix
    # plus one slash. Consume its escaped character as a single unit.
    r"(?:(?P<slashes>\\*)(?P<quote>[\"'])"
    r"(?:(?P=slashes)\\(?:(?P=slashes)(?:(?P=quote)|\\)|u[0-9a-f]{4}|[^u\\\"'])"
    r"|(?!(?P=quote))[^\\]){10}|[^\s\"'\\,}\]]{10})"
    r')',
    re.IGNORECASE,
)


VALID_DIFFICULTIES = {"easy", "medium", "hard"}

MIN_DATASET_SIZE = 3  # Minimum examples needed to produce a meaningful split


def _contains_secret(text: str) -> bool:
    """Check if text contains potential API keys or tokens."""
    if not isinstance(text, str):
        return False
    return bool(SECRET_PATTERNS.search(text)) or contains_extra_secret(text)


def _validate_eval_example(
    task_input: str,
    expected_behavior: str,
    difficulty: str,
    category: str,
) -> Optional[dict]:
    """Validate and normalize fields before creating an EvalExample.

    Returns:
        Dict of validated fields, or None if the example should be skipped.
    """
    # task_input and expected_behavior must be non-empty strings (LLM JSON
    # can hand back null, numbers, or lists here).
    if not isinstance(task_input, str) or not task_input.strip():
        return None
    if not isinstance(expected_behavior, str) or not expected_behavior.strip():
        return None

    # Normalize difficulty to a known value
    difficulty = difficulty.strip().lower() if isinstance(difficulty, str) else "medium"
    if difficulty not in VALID_DIFFICULTIES:
        difficulty = "medium"

    # Category must be a non-empty string
    category = category.strip() if isinstance(category, str) else ""
    if not category:
        category = "general"

    # Cap task_input length to prevent bloated datasets
    task_input = task_input[:2000]

    return {
        "task_input": task_input,
        "expected_behavior": expected_behavior.strip(),
        "difficulty": difficulty,
        "category": category,
    }


def _relevance_score(text: str, skill_name: str, skill_text: str) -> int:
    """Strength of the original heuristic (0 = no signal).

    +10 exact skill-name phrase, +3 per skill-name word (>3 chars), and +1 per
    keyword from the skill's first 500 chars once at least two match.
    ``score > 0`` is exactly the original boolean rule.
    """
    text_lower = text.lower()
    skill_lower = skill_name.lower().replace("-", " ").replace("_", " ")
    score = 0
    if skill_lower in text_lower:
        score += 10
    for word in skill_lower.split():
        if len(word) > 3 and word in text_lower:
            score += 3
    skill_keywords = set()
    for word in skill_text[:500].lower().split():
        word = re.sub(r'[^a-z]', '', word)
        if len(word) > 4:
            skill_keywords.add(word)
    overlap = set(re.sub(r'[^a-z\s]', '', text_lower).split()) & skill_keywords
    if len(overlap) >= 2:
        score += len(overlap)
    return score


def _is_relevant_to_skill(text: str, skill_name: str, skill_text: str) -> bool:
    """Quick heuristic check if a message might be relevant to a skill.

    Uses keyword overlap between the message and skill description/name.
    This is a cheap pre-filter before the LLM does proper relevance scoring.
    Returns True if the message shares enough vocabulary with the skill.
    """
    text_lower = text.lower()
    skill_lower = skill_name.lower().replace("-", " ").replace("_", " ")

    # Exact full skill name match (handles short names like "mcp", "tdd", "git")
    if skill_lower in text_lower:
        return True

    # Individual word match (only words > 3 chars to avoid false positives
    # from short fragments like "run", "use", etc.)
    for word in skill_lower.split():
        if len(word) > 3 and word in text_lower:
            return True

    # Extract meaningful keywords from skill text (first 500 chars)
    skill_keywords = set()
    for word in skill_text[:500].lower().split():
        word = re.sub(r'[^a-z]', '', word)
        if len(word) > 4:
            skill_keywords.add(word)

    # Require at least 2 keyword matches
    message_words = set(re.sub(r'[^a-z\s]', '', text_lower).split())
    overlap = message_words & skill_keywords
    return len(overlap) >= 2


# ── Importers ─────────────────────────────────────────────────────────────


class ClaudeCodeImporter:
    """Import user prompts from Claude Code history.jsonl.

    Claude Code stores a flat JSONL of user messages at ~/.claude/history.jsonl.
    Each line has: display (user text), timestamp, project, sessionId.
    Only user inputs are available — no assistant responses.
    """

    HISTORY_PATH = Path.home() / ".claude" / "history.jsonl"
    # Full transcripts (prompt + reply). Read only on explicit opt-in: they hold
    # far more private content than the prompt-only history log.
    PROJECTS_DIR = Path.home() / ".claude" / "projects"
    INCLUDE_PROJECTS = False

    @staticmethod
    def extract_messages(limit: int = 0, include_projects: Optional[bool] = None) -> list[dict]:
        """Read user messages from Claude Code history.

        Args:
            limit: Maximum messages to return (0 = no limit).
            include_projects: Also parse ``PROJECTS_DIR`` transcripts into
                (prompt, reply) pairs. ``None`` uses ``INCLUDE_PROJECTS``
                (off by default). History prompts already covered by a
                transcript pair from the same session are not repeated.

        Returns:
            List of dicts with keys: source, task_input, project, session_id,
            timestamp (+ assistant_response for transcript pairs).
        """
        if include_projects is None:
            include_projects = ClaudeCodeImporter.INCLUDE_PROJECTS
        if not include_projects:
            return ClaudeCodeImporter._extract_history(limit)
        pairs = ClaudeCodeImporter.extract_project_pairs(limit)
        if limit and len(pairs) >= limit:
            return pairs[:limit]
        seen = {(p["session_id"], normalize_prompt(p["task_input"])) for p in pairs}
        for msg in ClaudeCodeImporter._extract_history(0):
            if (msg["session_id"], normalize_prompt(msg["task_input"])) in seen:
                continue
            pairs.append(msg)
            if limit and len(pairs) >= limit:
                break
        return pairs

    @staticmethod
    def extract_project_pairs(limit: int = 0) -> list[dict]:
        """(prompt, reply) pairs from project transcripts, newest sessions first."""
        pairs: list[dict] = []
        for path in iter_claude_project_files(ClaudeCodeImporter.PROJECTS_DIR):
            pairs.extend(parse_claude_project_session(path, path.parent.name, _contains_secret))
            if limit and len(pairs) >= limit:
                return pairs[:limit]
        return pairs

    @staticmethod
    def _extract_history(limit: int = 0) -> list[dict]:
        if not ClaudeCodeImporter.HISTORY_PATH.exists():
            return []

        messages = []
        with open(ClaudeCodeImporter.HISTORY_PATH, encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(entry, dict):
                    continue

                text = entry.get("display", "")
                if not isinstance(text, str) or len(text) < 10:
                    continue
                if _contains_secret(text):
                    continue

                messages.append({
                    "source": "claude-code",
                    "task_input": text,
                    "project": entry.get("project", ""),
                    "session_id": entry.get("sessionId", ""),
                    "timestamp": entry.get("timestamp", 0),
                })

                if limit and len(messages) >= limit:
                    break

        return messages


class CopilotImporter:
    """Import conversations from GitHub Copilot session events.

    Copilot stores sessions at ~/.copilot/session-state/<session-id>/.
    Each session has workspace.yaml (project context) and events.jsonl
    (chronological stream of user.message / assistant.message events).
    Files can be 100MB+ so we stream line-by-line.

    Note: This path is the default Copilot CLI session storage location.
    Override SESSION_DIR for non-standard installations.
    """

    SESSION_DIR = Path.home() / ".copilot" / "session-state"

    @staticmethod
    def extract_messages(limit: int = 0) -> list[dict]:
        """Read user/assistant message pairs from Copilot sessions.

        Args:
            limit: Maximum messages to return (0 = no limit).

        Returns:
            List of dicts with keys: source, task_input, assistant_response,
            project, session_id.
        """
        if not CopilotImporter.SESSION_DIR.exists():
            return []

        messages = []
        event_files = list(CopilotImporter.SESSION_DIR.glob("*/events.jsonl"))

        with Progress() as progress:
            task = progress.add_task("Reading Copilot sessions...", total=len(event_files))

            for events_path in event_files:
                session_id = events_path.parent.name
                project = _read_copilot_workspace(events_path.parent / "workspace.yaml")

                pairs = _parse_copilot_events(events_path, session_id, project)
                messages.extend(pairs)

                progress.update(task, advance=1)

                if limit and len(messages) >= limit:
                    messages = messages[:limit]
                    break

        return messages


def _read_copilot_workspace(workspace_path: Path) -> str:
    """Extract cwd from a Copilot workspace.yaml file."""
    if not workspace_path.exists():
        return ""
    try:
        for line in workspace_path.read_text(encoding="utf-8").split("\n"):
            if line.startswith("cwd:"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return ""


def _parse_copilot_events(
    events_path: Path, session_id: str, project: str,
) -> list[dict]:
    """Parse a single Copilot events.jsonl into user/assistant pairs."""
    pairs = []
    current_user_msg = None
    current_assistant_msg = None

    try:
        with open(events_path) as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                event_type = event.get("type", "")
                data = event.get("data", {})

                if event_type == "user.message":
                    # Save previous pair before starting new one
                    if current_user_msg and current_assistant_msg:
                        if not _contains_secret(current_user_msg) and not _contains_secret(current_assistant_msg):
                            pairs.append({
                                "source": "copilot",
                                "task_input": current_user_msg,
                                "assistant_response": current_assistant_msg,
                                "project": project,
                                "session_id": session_id,
                            })

                    current_user_msg = data.get("content", "")
                    current_assistant_msg = None

                elif event_type == "assistant.message":
                    content = data.get("content", "")
                    if content and current_user_msg:
                        if current_assistant_msg:
                            current_assistant_msg += "\n" + content
                        else:
                            current_assistant_msg = content

        # Don't forget the last pair in the file
        if current_user_msg and current_assistant_msg:
            if not _contains_secret(current_user_msg) and not _contains_secret(current_assistant_msg):
                pairs.append({
                    "source": "copilot",
                    "task_input": current_user_msg,
                    "assistant_response": current_assistant_msg,
                    "project": project,
                    "session_id": session_id,
                })

    except Exception as e:
        console.print(f"[dim]Skipped {session_id}: {e}[/dim]")

    return pairs


def _hermes_home() -> Path:
    return Path(os.getenv("HERMES_HOME", "") or Path.home() / ".hermes").expanduser()


def _decode_sqlite_content(value):
    """Undo Hermes' storage envelope once. Never export a malformed payload."""
    prefix = "\x00json:"
    if isinstance(value, str) and value.startswith(prefix):
        try:
            return json.loads(value[len(prefix):])
        except (ValueError, RecursionError):
            return None
    return value


def _message_text(content) -> str:
    """Extract text parts; a JSON-looking user string is still literal text."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    if isinstance(content, list):
        parts = [
            p.get("text", "") for p in content
            if isinstance(p, dict) and p.get("type") in (None, "text", "input_text", "output_text")
        ]
        return "\n".join(t for t in parts if isinstance(t, str) and t)
    return ""


def _has_tool_calls(value: object) -> bool:
    # SQLite stores JSON; legacy transcripts may already contain a list.
    if isinstance(value, str):
        if not value.strip():
            return False
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return True  # Malformed action metadata is not evidence of a reply.
    return bool(value)


def _pair_turns(rows: Iterable[tuple[str, object] | tuple[str, object, object]],
                session_id: str, limit_left: int) -> list[dict]:
    """Stream to the first nonblank answer without tool calls or the next user boundary."""
    pairs = []
    pending = None

    def emit(reply: str):
        pairs.append({"source": "hermes", "task_input": pending,
                      "assistant_response": reply, "session_id": session_id})

    for row in rows:
        role, content = row[:2]
        if role == "user":
            if pending is not None:
                emit("")
                if limit_left and len(pairs) >= limit_left:
                    return pairs
            text = _message_text(content)
            pending = text if len(text) >= 10 and not _contains_secret(text) else None
        elif role == "assistant" and pending is not None:
            text = _message_text(content)
            if not text.strip():
                continue
            if not _contains_secret(text):
                if len(row) == 3 and _has_tool_calls(row[2]):
                    continue
                emit(text)
                if limit_left and len(pairs) >= limit_left:
                    return pairs
            pending = None  # A filtered first reply still consumes its user turn.
    if pending is not None:
        emit("")
    return pairs


def _lineage_root(conn, sid, roots):
    """Follow only parent metadata, including ancestors outside the import window."""
    path = {}
    while sid not in roots:
        if sid in path:
            # A malformed cycle has no root. Use the same representative from any leaf.
            sid = min(list(path)[path[sid]:], key=str)
            break
        path[sid] = len(path)
        row = conn.execute("SELECT parent_session_id FROM sessions WHERE id = ?", (sid,)).fetchone()
        if not row or row[0] in (None, ""):
            break
        sid = row[0]
    root = roots.get(sid, sid)
    roots.update(dict.fromkeys(path, root))
    return root


class HermesSessionImporter:
    """Import conversations from Hermes Agent session history.

    Current Hermes keeps transcripts in the SQLite store ``$HERMES_HOME/state.db``
    (``sessions`` + ``messages`` tables); ``~/.hermes/sessions/*.json`` now holds
    request dumps and an index, not transcripts. This importer reads state.db
    read-only (newest sessions first, never locking or writing the live DB),
    and falls back to the legacy per-session JSON layout for old installs.

    Each user message is paired with the next non-tool reply, giving the
    LLM judge both the task and how it was actually handled. Sessions started
    by subagents and cron jobs are skipped: their "user" turns are generated
    prompts, not things a person asked.
    """

    SESSION_DIR: Optional[Path] = None  # legacy JSON layout
    STATE_DB: Optional[Path] = None  # override; default $HERMES_HOME/state.db
    EXCLUDED_SOURCES = ("subagent", "cron")
    MAX_SESSIONS = 2000  # newest sessions scanned in state.db

    @classmethod
    def state_db_path(cls) -> Path:
        return cls.STATE_DB or (_hermes_home() / "state.db")

    @classmethod
    def extract_messages(cls, limit: int = 0) -> list[dict]:
        """Read user/assistant pairs, newest sessions first.

        Args:
            limit: Maximum messages to return (0 = no limit).

        Returns:
            List of dicts with keys: source, task_input, assistant_response,
            session_id.
        """
        db_path = cls.state_db_path()
        if db_path.exists():
            return cls._extract_from_state_db(db_path, limit)
        if cls.STATE_DB is not None and cls.SESSION_DIR is None:
            return []
        return cls._extract_from_json(limit)

    @classmethod
    def _extract_from_state_db(cls, db_path: Path, limit: int = 0) -> list[dict]:
        try:
            conn = sqlite3.connect(db_path.absolute().as_uri() + "?mode=ro", uri=True, timeout=10)
        except sqlite3.Error as e:
            console.print(f"[dim]Could not open {db_path}: {e}[/dim]")
            return []
        messages: list[dict] = []
        try:
            conn.execute("BEGIN")  # Keep parent links and paired turns on one read snapshot.
            session_cols = {r[1] for r in conn.execute("PRAGMA table_info(sessions)")}
            message_cols = {r[1] for r in conn.execute("PRAGMA table_info(messages)")}
            where, params = [], []
            if "source" in session_cols and cls.EXCLUDED_SOURCES:
                where.append(f"COALESCE(source, '') NOT IN ({','.join('?' * len(cls.EXCLUDED_SOURCES))})")
                params.extend(cls.EXCLUDED_SOURCES)
            order = "started_at DESC" if "started_at" in session_cols else "rowid DESC"
            sql = "SELECT id FROM sessions"
            if where:
                sql += " WHERE " + " AND ".join(where)
            sql += f" ORDER BY {order} LIMIT ?"
            session_ids = [r[0] for r in conn.execute(sql, (*params, cls.MAX_SESSIONS))]

            calls_col = "tool_calls" if "tool_calls" in message_cols else "NULL"
            msg_sql = (
                f"SELECT role, content, {calls_col} FROM messages WHERE session_id = ? "
                "AND role IN ('user', 'assistant')"
            )
            if "active" in message_cols:
                msg_sql += " AND active = 1"
            msg_sql += " ORDER BY id"

            roots = {}
            for session_id in session_ids:
                rows = conn.execute(msg_sql, (session_id,))
                remaining = limit - len(messages) if limit else 0
                decoded = ((role, _decode_sqlite_content(value), calls) for role, value, calls in rows)
                pairs = _pair_turns(decoded, session_id, remaining)
                if pairs and "parent_session_id" in session_cols:
                    root = _lineage_root(conn, session_id, roots)
                    if root != session_id:
                        for pair in pairs:
                            pair["lineage_root"] = root
                messages.extend(pairs)
                if limit and len(messages) >= limit:
                    break
        except sqlite3.Error as e:
            console.print(f"[yellow]Could not read Hermes state.db ({e}); no messages imported[/yellow]")
            return []
        finally:
            conn.close()
        return messages

    @classmethod
    def _extract_from_json(cls, limit: int = 0) -> list[dict]:
        legacy = cls.SESSION_DIR or (_hermes_home() / "sessions")
        if not legacy.exists():
            return []

        messages: list[dict] = []
        session_files = sorted(
            legacy.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,  # newest first
        )
        for session_file in session_files:
            try:
                data = json.loads(session_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError, UnicodeDecodeError):
                continue
            if not isinstance(data, dict) or data.get("source") in cls.EXCLUDED_SOURCES:
                continue
            msg_list = data.get("messages")
            if not isinstance(msg_list, list) or not msg_list:
                continue
            session_id = str(data.get("session_id") or session_file.stem)
            rows = [
                (m.get("role", ""), m.get("content", ""), m.get("tool_calls"))
                for m in msg_list if isinstance(m, dict)
            ]
            remaining = limit - len(messages) if limit else 0
            messages.extend(_pair_turns(rows, session_id, remaining))
            if limit and len(messages) >= limit:
                break
        return messages


# ── Relevance Filtering ───────────────────────────────────────────────────


def _family_split(group: str) -> str:
    """Stable across imports if the underlying conversation lineage is unchanged."""
    bucket = hashlib.sha256(group.encode()).digest()[-1] % 4
    return ("train", "train", "val", "holdout")[bucket]


def _saved_task(text: str) -> str:
    return scrub_for_dataset(text[:2000])


def _task_key(msg):
    # Match the optimizer before paying for a judge. Preserve the existing
    # whitespace normalization for punctuation-only prompts as well.
    return normalize_prompt(task_vote_key(_saved_task(msg["task_input"])))


def _partition_candidates(messages):
    """Exclude collisions across partitions before any corpus statistics are fit."""
    partitions = {name: [] for name in ("train", "val", "holdout")}
    owners: dict[str, str] = {}
    collisions = set()
    keyed = []
    for msg in messages:
        split = _family_split(group_key(msg))
        # Compare the persisted task, not a raw address or suffix the agent never sees.
        key = _task_key(msg)
        if owners.setdefault(key, split) != split:
            collisions.add(key)
        keyed.append((key, msg))
    for key, msg in keyed:
        if key not in collisions:
            partitions[owners[key]].append(msg)
    return partitions


class RelevanceScoreError(ValueError):
    """A budgeted relevance decision did not contain a scoring object."""


class RelevanceFilter:
    """Use LLM-as-judge to determine which messages are relevant to a skill.

    Two-stage pipeline:
      1. Cheap heuristic pre-filter (_is_relevant_to_skill)
      2. LLM scoring for final relevance + eval metadata generation
    """

    class ScoreRelevance(dspy.Signature):
        """Score whether a user message is relevant to a specific agent skill.

        Return a JSON object with:
        - relevant: boolean (true if the message relates to what this skill does)
        - expected_behavior: string (if relevant, what should a good response do?)
        - difficulty: string (easy, medium, or hard)
        - category: string (what aspect of the skill this tests)
        """
        skill_name: str = dspy.InputField(desc="Name of the skill")
        skill_description: str = dspy.InputField(desc="First 800 chars of the skill file")
        user_message: str = dspy.InputField(desc="The user's message to evaluate")
        assistant_response: str = dspy.InputField(desc="The assistant's actual response (may be empty)")
        scoring: str = dspy.OutputField(desc="JSON object with: relevant, expected_behavior, difficulty, category")

    lm = None

    def __init__(self, model: str, *, lm=None):
        self.scorer = TrackedChainOfThought(self.ScoreRelevance)
        self.model = model
        self.lm = lm

    def filter_and_score(
        self,
        messages: list[dict],
        skill_name: str,
        skill_text: str,
        max_examples: int = 50,
        *, partitioned: bool = False, score_saved_task: bool = False,
    ) -> list[EvalExample]:
        """Filter messages by relevance and generate eval examples.

        Args:
            messages: Raw messages from importers.
            skill_name: Name of the target skill.
            skill_text: Full text of the SKILL.md file.
            max_examples: Maximum eval examples to produce.

        Returns:
            List of EvalExample objects for relevant messages.
        """
        if max_examples < 1:
            raise ValueError("max_examples must be positive")
        # Stage 0: drop messages missing required fields (or non-text ones)
        messages = [
            m for m in messages
            if isinstance(m, dict) and isinstance(m.get("task_input"), str)
            and m["task_input"].strip() and m.get("source")
            and not _contains_secret(m["task_input"])
            and not _contains_secret(str(m.get("assistant_response") or ""))
        ]

        if partitioned:
            # No borrowing: a judge rejection must not allocate a slot to another split.
            partitions = _partition_candidates(messages)
            quarter, extra = divmod(max_examples, 4)
            quotas = (2 * quarter + int(extra > 0), quarter + int(extra > 1), quarter + int(extra > 2))
            selected, provenance, candidates = [], {}, []
            for subset, quota in zip(partitions.values(), quotas):
                if subset and quota:
                    selected.extend(self._score_partition(subset, skill_name, skill_text, quota, score_saved_task))
                    provenance.update(self.last_provenance)
                    candidates.extend(self.last_candidates)
            self.last_provenance, self.last_candidates = provenance, candidates
            return selected
        return self._score_partition(messages, skill_name, skill_text, max_examples, score_saved_task)

    def _score_partition(self, messages, skill_name, skill_text, max_examples, score_saved_task):
        skill_desc = skill_text[:800]
        # Stage 1: heuristic pre-filter, RANKED before the cap so the LLM
        # budget goes to the strongest matches rather than the first ones.
        # Identical prompts (within or across sources) are scored once.
        ranker = SkillRanker(
            skill_name, skill_text, (m["task_input"] for m in messages),
            legacy=lambda t: _relevance_score(t, skill_name, skill_text),
        )
        scored = [(ranker.score(m["task_input"]), i, m) for i, m in enumerate(messages)]
        scored.sort(key=lambda x: (-x[0], x[1]))
        seen_prompts: set[str] = set()
        candidates, reasons = [], {}
        rest = []
        for score, _, m in scored:
            norm = _task_key(m)
            if norm in seen_prompts:
                continue
            seen_prompts.add(norm)
            if score > 0:
                candidates.append(m)
                reasons[id(m)] = ("heuristic", score)
            else:
                rest.append(m)

        # If heuristics found too few, sample remaining messages
        if len(candidates) < max_examples:
            random.Random(0).shuffle(rest)
            for m in rest[:max_examples * 2]:
                candidates.append(m)
                reasons[id(m)] = ("sampled", 0.0)

        # Cap candidates to control LLM costs
        candidates = candidates[:max_examples * 3]
        self.last_candidates = list(candidates)
        self.last_provenance: dict[int, dict] = {}

        console.print(f"  Pre-filtered to {len(candidates)} candidates (from {len(messages)} total)")

        # Stage 2: LLM relevance scoring
        examples = []
        errors = 0
        scored = 0
        first_error = ""
        lm = self.lm if self.lm is not None else dspy.LM(self.model)

        with Progress() as progress:
            task = progress.add_task("Scoring relevance...", total=len(candidates))

            for msg in candidates:
                scrubbed = scrub_for_dataset(msg["task_input"])
                view = _saved_task(msg["task_input"]) if score_saved_task else scrubbed[:1000]
                # A raw cut through an email could expose a fragment the full scrub removed.
                if not scrubbed.startswith(view):
                    progress.update(task, advance=1)
                    continue
                scored += 1
                try:
                    with dspy.context(lm=lm):
                        result = self.scorer(
                            skill_name=skill_name,
                            skill_description=skill_desc,
                            user_message=view,
                            assistant_response=scrub_for_dataset(str(msg.get("assistant_response") or ""))[:1000],
                        )

                    scoring = _parse_scoring_json(result.scoring)
                    if scoring is None:
                        if isinstance(lm, BudgetedLM):
                            error = RelevanceScoreError("Could not parse relevance scoring JSON")
                            lm.budget.record_failure(lm.role, error)
                            raise error
                        errors += 1
                        progress.update(task, advance=1)
                        continue

                    if _is_relevant_flag(scoring.get("relevant", False)):
                        validated = _validate_eval_example(
                            task_input=msg["task_input"],
                            expected_behavior=scoring.get("expected_behavior", ""),
                            difficulty=scoring.get("difficulty", "medium"),
                            category=scoring.get("category", "general"),
                        )
                        # Defense in depth: the judge may echo a secret.
                        if validated and any(_contains_secret(v) for v in validated.values()):
                            validated = None
                        if validated:
                            for key in ("task_input", "expected_behavior", "category"):
                                validated[key] = scrub_for_dataset(validated[key])
                            ex = EvalExample(
                                source=msg["source"],
                                group=group_key(msg),
                                **validated,
                            )
                            reason, hscore = reasons.get(id(msg), ("heuristic", 0.0))
                            # Bind the generated rubric to what we save, not the raw session.
                            # Neither the transcript nor model output can assert authority.
                            self.last_provenance[id(ex)] = {
                                **provenance_record(msg, reason, hscore),
                                "rubric_source": "model_generated",
                                "judge_input_matches_saved_task": view == ex.task_input,
                                "judge_task_chars": len(view),
                                "saved_task_sha256": hashlib.sha256(
                                    ex.task_input.encode("utf-8", "surrogatepass")
                                ).hexdigest(),
                                "rubric_sha256": hashlib.sha256(
                                    ex.expected_behavior.encode("utf-8", "surrogatepass")
                                ).hexdigest(),
                            }
                            examples.append(ex)

                except Exception as e:
                    if self.lm is not None:
                        raise
                    errors += 1
                    if not first_error:
                        first_error = type(e).__name__

                progress.update(task, advance=1)

                if len(examples) >= max_examples:
                    break

        # Report error rate (against messages actually scored — the loop can
        # stop early at max_examples) so users know if the LLM is misbehaving.
        if errors > 0:
            console.print(
                f"  [yellow]LLM scoring: {errors}/{scored} failed "
                f"({errors / max(1, scored) * 100:.0f}% error rate)[/yellow]"
            )
            if first_error:
                console.print(f"  [dim]first error: {first_error[:300]}[/dim]")

        return examples


def _is_relevant_flag(value: object) -> bool:
    """Coerce an LLM ``relevant`` field without treating ``"false"`` as True."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1", "relevant"}
    return False


def _parse_scoring_json(text: str) -> Optional[dict]:
    """Extract the first JSON object from LLM scoring output.

    Handles clean JSON, fenced JSON, and prose (even prose containing stray
    braces) around the object by trying ``raw_decode`` at each ``{``.

    Returns:
        Parsed dict or None if no valid JSON object found.
    """
    if not isinstance(text, str) or not text:
        return None
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


# ── Orchestration ─────────────────────────────────────────────────────────


def build_dataset_from_external(
    skill_name: str,
    skill_text: str,
    sources: list[str],
    output_path: Path,
    model: str,
    max_examples: int = 50,
    claude_projects: bool = False,
    write_provenance: bool = True,
    *, lm=None, score_saved_task: bool = False,
) -> EvalDataset:
    """Extract messages from external tools, filter for relevance, and save.

    This is the main entry point called by both the standalone CLI and
    evolve_skill.py when --eval-source sessiondb is used.

    Args:
        skill_name: Name of the target skill.
        skill_text: Full text of the SKILL.md file.
        sources: List of source names ("claude-code", "copilot").
        output_path: Directory to write train/val/holdout JSONL files.
        model: LiteLLM model string for relevance scoring.
        max_examples: Maximum eval examples to generate.
        claude_projects: Opt in to Claude Code project transcripts
            (``~/.claude/projects``) in addition to ``history.jsonl``.
        score_saved_task: Show the judge the saved task rather than a 1,000-character preview.
        write_provenance: Write ``provenance.jsonl`` beside the splits with
            source, opaque conversation group, extraction reason and heuristic
            score per example (no raw session IDs, paths or text).

    Returns:
        EvalDataset with train/val/holdout splits.
    """
    all_messages = []

    importers = {
        "claude-code": ("Claude Code", ClaudeCodeImporter),
        "copilot": ("Copilot", CopilotImporter),
        "hermes": ("Hermes Agent", HermesSessionImporter),
    }

    for source in sources:
        if source not in importers:
            continue
        label, importer_cls = importers[source]
        console.print(f"\n[bold]Importing from {label}...[/bold]")
        if source == "claude-code" and claude_projects:
            msgs = importer_cls.extract_messages(include_projects=True)
        else:
            msgs = importer_cls.extract_messages()
        console.print(f"  Found {len(msgs)} messages")
        all_messages.extend(msgs)

    if not all_messages:
        console.print("[red]No messages found from any source.[/red]")
        return EvalDataset()

    console.print(f"\n[bold]Total messages: {len(all_messages)}[/bold]")
    console.print(f"[bold]Filtering for relevance to skill: {skill_name}[/bold]")

    relevance_filter = RelevanceFilter(model=model, lm=lm) if lm is not None else RelevanceFilter(model=model)
    examples = relevance_filter.filter_and_score(
        all_messages, skill_name, skill_text, max_examples=max_examples, partitioned=True,
        score_saved_task=score_saved_task,
    )

    console.print(f"\n[bold green]Found {len(examples)} relevant examples[/bold green]")

    if not examples:
        console.print("[yellow]No relevant examples found. Try a different skill or broader sources.[/yellow]")
        return EvalDataset()

    if len(examples) < MIN_DATASET_SIZE:
        console.print(
            f"[yellow]⚠ Only {len(examples)} examples found (minimum {MIN_DATASET_SIZE} "
            f"recommended for meaningful train/val/holdout split)[/yellow]"
        )

    dataset = EvalDataset()
    for ex in examples:
        if not ex.group:
            ex.group = group_key({"source": ex.source, "task_input": ex.task_input})
        getattr(dataset, _family_split(ex.group)).append(ex)

    dataset.save(output_path)
    console.print(f"\n[bold]Saved to {output_path}/[/bold]")
    console.print(f"  train: {len(dataset.train)}  val: {len(dataset.val)}  holdout: {len(dataset.holdout)}")
    groups = {ex.group or f"__{i}" for i, ex in enumerate(examples)}
    console.print(f"  independent conversations: {len(groups)}")
    if not dataset.holdout:
        console.print(
            "[yellow]⚠ No eligible holdout examples survived the fixed family split. "
            "Results from this dataset cannot be trusted for promotion.[/yellow]"
        )
    if write_provenance:
        _write_provenance(output_path, dataset, getattr(relevance_filter, "last_provenance", None))

    source_counts: dict[str, int] = {}
    for ex in examples:
        source_counts[ex.source] = source_counts.get(ex.source, 0) + 1
    for src, count in sorted(source_counts.items()):
        console.print(f"  {src}: {count}")

    return dataset


def _write_provenance(output_path: Path, dataset: EvalDataset, provenance: Optional[dict]) -> None:
    """Write per-example audit metadata aligned with the split JSONL lines."""
    provenance = provenance if isinstance(provenance, dict) else {}
    with open(Path(output_path) / "provenance.jsonl", "w", encoding="utf-8") as f:
        for split in ("train", "val", "holdout"):
            for index, ex in enumerate(getattr(dataset, split)):
                rec = dict(provenance.get(id(ex)) or {"source": ex.source, "group": ex.group})
                rec.update(split=split, index=index)
                f.write(json.dumps(rec, sort_keys=True) + "\n")


def source_report(
    sources: list[str], skill_name: str, skill_text: str, claude_projects: bool = False,
) -> list[dict]:
    """Per-source availability and candidate counts, without any model call."""
    hermes_db = HermesSessionImporter.state_db_path()
    hermes_legacy = HermesSessionImporter.SESSION_DIR or (_hermes_home() / "sessions")
    paths = {
        "claude-code": [ClaudeCodeImporter.HISTORY_PATH]
        + ([ClaudeCodeImporter.PROJECTS_DIR] if claude_projects else []),
        "copilot": [CopilotImporter.SESSION_DIR],
        "hermes": [hermes_db, hermes_legacy],
    }
    importers = {"claude-code": ClaudeCodeImporter, "copilot": CopilotImporter,
                 "hermes": HermesSessionImporter}
    rows = []
    for src in sources:
        if src not in importers:
            continue
        available = any(Path(p).exists() for p in paths[src])
        if src == "claude-code":
            msgs = ClaudeCodeImporter.extract_messages(include_projects=claude_projects)
        else:
            msgs = importers[src].extract_messages()
        candidates = sum(
            1 for m in msgs
            if isinstance(m.get("task_input"), str)
            and _is_relevant_to_skill(m["task_input"], skill_name, skill_text)
        )
        row = {
            "source": src,
            "available": available,
            "messages": len(msgs),
            "paired": sum(1 for m in msgs if m.get("assistant_response")),
            "candidates": candidates,
            "sessions": len({group_key(m) for m in msgs}),
        }
        if src == "claude-code":
            row["claude_projects"] = "enabled" if claude_projects else "disabled (pass --claude-projects)"
        rows.append(row)
    return rows


def _load_skill_text(skill_name: str, skills_dir: Optional[Path] = None) -> tuple[str, str]:
    """Load skill text from the installed Hermes skills directory.

    This is used by the standalone CLI only. When called via evolve_skill.py,
    skill loading goes through skill_module.find_skill() + load_skill() instead,
    which searches the hermes-agent repo path rather than installed skills.

    Args:
        skill_name: Name of the skill directory.
        skills_dir: Override skills directory (default: ~/.hermes/skills).

    Returns:
        Tuple of (skill_name, skill_file_contents).

    Raises:
        FileNotFoundError: If no SKILL.md found for the given name.
    """
    if skills_dir is None:
        skills_dir = _hermes_home() / "skills"
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", skill_name):
        raise FileNotFoundError("Expected a skill directory name")

    # Try direct match, then subdirectory search
    for pattern in [skill_name, f"*/{skill_name}"]:
        for skill_dir in skills_dir.glob(pattern):
            skill_file = skill_dir / "SKILL.md"
            if skill_file.exists():
                return skill_name, skill_file.read_text(encoding="utf-8")

    raise FileNotFoundError(f"Skill '{skill_name}' not found in {skills_dir}")


# ── CLI ───────────────────────────────────────────────────────────────────


@click.command()
@click.option(
    "--source",
    type=click.Choice(["claude-code", "copilot", "hermes", "all"]),
    default="all",
    help="Which tool to import from",
)
@click.option("--skill", required=True, help="Skill name to generate eval data for")
@click.option("--output", type=click.Path(), default=None,
              help="Output directory (default: datasets/skills/<skill>/)")
@click.option("--model", default=None,
              help="Explicit LiteLLM model required for live scoring")
@click.option("--max-examples", type=click.IntRange(min=1), default=50, help="Max eval examples to generate")
@click.option("--dry-run", is_flag=True, help="Show message counts without LLM scoring")
@click.option("--allow-session-data", is_flag=True, help="Allow sending session content to the configured model")
@click.option("--score-saved-task", is_flag=True, help="Send the saved task to --model for relevance scoring (first 2,000 raw characters, then scrubbed)")
@click.option("--claude-projects", is_flag=True,
              help="Also read Claude Code transcripts in ~/.claude/projects (prompt + reply pairs)")
def main(source, skill, output, model, max_examples, dry_run, allow_session_data, claude_projects=False, score_saved_task=False):
    """Import external session data into golden eval datasets for self-evolution."""
    console.print(f"\n[bold cyan]External Session Importer[/bold cyan] — skill: [bold]{skill}[/bold]\n")

    try:
        skill_name, skill_text = _load_skill_text(skill)
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        raise SystemExit(1)

    console.print(f"  Loaded skill: {skill_name} ({len(skill_text):,} chars)")

    sources = [source] if source != "all" else ["claude-code", "copilot", "hermes"]

    if dry_run:
        for row in source_report(sources, skill_name, skill_text, claude_projects):
            status = "available" if row["available"] else "unavailable"
            extra = f"  claude projects: {row['claude_projects']}" if "claude_projects" in row else ""
            console.print(
                f"  {row['source']}: {status}, {row['messages']} messages "
                f"({row['paired']} with replies, {row['sessions']} conversations), "
                f"{row['candidates']} heuristic candidates{extra}"
            )
        console.print("\n[bold green]DRY RUN — no LLM calls made.[/bold green]")
        return

    if not allow_session_data:
        raise click.UsageError("Scoring sends private history to the model. Review first; pass --allow-session-data to proceed.")
    if not model or not model.strip():
        raise click.UsageError("Choose --model explicitly before sending session data for scoring.")
    if output is None:
        output = Path(__file__).parent.parent.parent / "datasets" / "skills" / skill_name
    else:
        output = Path(output)

    build_dataset_from_external(
        skill_name=skill_name,
        skill_text=skill_text,
        sources=sources,
        output_path=output,
        model=model,
        max_examples=max_examples,
        claude_projects=claude_projects,
        score_saved_task=score_saved_task,
    )


if __name__ == "__main__":
    main()
