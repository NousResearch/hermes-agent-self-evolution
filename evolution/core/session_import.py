"""Safety, provenance and ranking helpers for session-history importers.

Kept separate from ``external_importers`` so the importer module stays a thin
orchestration layer. Nothing here talks to a network or a model.

* ``contains_extra_secret`` / ``scrub_for_dataset`` — extra secret formats and
  redaction of home-directory paths and e-mail addresses before persistence.
* ``group_key`` — opaque, deterministic split group per conversation (raw
  session IDs never reach disk); ID-less rows fall back to source + prompt.
* ``SkillRanker`` — ranks candidates by relevance *before* any budget cap,
  using the whole skill (description, headings, body) with corpus IDF weights.
* ``parse_claude_project_session`` / ``iter_claude_project_files`` — opt-in
  parser for Claude Code ``~/.claude/projects/<dir>/<session>.jsonl``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

# ── Secrets and redaction ─────────────────────────────────────────────────

# Formats not covered by external_importers.SECRET_PATTERNS. Anchored to
# concrete key shapes to avoid prose false positives.
EXTRA_SECRET_PATTERNS = re.compile(
    r"("
    r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{6,}"  # JWT
    r"|\b[a-z][a-z0-9+.-]{1,15}://[^\s/:@]+:[^\s/@]+@"  # scheme://user:pass@
    r"|-----BEGIN\s+[A-Z ]*PRIVATE\s+KEY-----"  # EC/OPENSSH/PKCS8 keys
    r"|\bAIza[0-9A-Za-z_-]{30,}"  # Google API keys
    r"|\bglpat-[0-9A-Za-z_-]{16,}"  # GitLab PATs
    r"|\bhf_[A-Za-z0-9]{30,}"  # Hugging Face tokens
    r"|\b(?:sk|rk)_live_[0-9A-Za-z]{16,}"  # Stripe live keys
    r"|\bxox[aprs]-[0-9A-Za-z-]{10,}"  # other Slack tokens
    r"|\bnpm_[A-Za-z0-9]{30,}"  # npm tokens
    r"|\bapi[_-]?key[\"']?\s*[=:]\s*[\"']?[A-Za-z0-9_\-]{12,}"  # api_key = ...
    r")",
    re.IGNORECASE,
)

_HOME_PATH = re.compile(
    r"(?:/home/|/Users/|[A-Za-z]:\\Users\\)[^/\\\s'\"`]+", re.IGNORECASE
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def contains_extra_secret(text: str) -> bool:
    return bool(isinstance(text, str) and EXTRA_SECRET_PATTERNS.search(text))


def scrub_for_dataset(text: str) -> str:
    """Redact user home directories and e-mail addresses from persisted text."""
    if not isinstance(text, str):
        return text
    return _EMAIL.sub("<email>", _HOME_PATH.sub("~", text))


# ── Grouping and provenance ───────────────────────────────────────────────


def _digest(*parts: str) -> str:
    h = hashlib.sha256("\x00".join(parts).encode("utf-8", "surrogatepass"))
    return h.hexdigest()[:16]


def normalize_prompt(text: str) -> str:
    return " ".join(str(text or "").lower().split())


def group_key(msg: dict) -> str:
    """Opaque split group for a mined message.

    Hermes database turns share a group across a parent-linked lineage.
    Other sources use physical session IDs. Rows without an ID
    are grouped by source + normalized prompt, so repeated identical prompts
    cannot straddle train and holdout. The value is a truncated SHA-256 so
    raw session identifiers are not written to the dataset.
    """
    source = str(msg.get("source") or "")
    session = msg.get("session_id")
    if source == "hermes":
        session = msg.get("lineage_root", session)
    if isinstance(session, (str, int)) and str(session).strip():
        return "s" + _digest(source, "session", str(session).strip())
    return "p" + _digest(source, "prompt", normalize_prompt(msg.get("task_input", "")))


def provenance_record(msg: dict, reason: str, score: float) -> dict:
    """Audit metadata without raw IDs, paths or message text."""
    rec = {
        "source": str(msg.get("source") or ""),
        "group": group_key(msg),
        "extraction_reason": reason,
        "heuristic_score": round(float(score), 3),
        "task_sha256": hashlib.sha256(
            str(msg.get("task_input", "")).encode("utf-8", "surrogatepass")
        ).hexdigest()[:16],
        "has_response": bool(msg.get("assistant_response")),
    }
    if msg.get("project"):
        rec["project"] = "p" + _digest("project", str(msg["project"]))
    if msg.get("transcript"):
        rec["transcript"] = str(msg["transcript"])
    return rec


# ── Ranking ───────────────────────────────────────────────────────────────

_STOP = frozenset(
    """about above after again against always another anything around because
    before being below between both cannot could does doing during each either
    every example first following found further having however include including
    instead itself later least might never other otherwise ought ourselves please
    rather really should since something still such than that their theirs them
    then there these they thing things this those though through under until using
    usually very want what when where whether which while whose will with within
    without would your yours make makes made just like only also into over more
    most much need needs used uses some same here been were have from file files
    name description version author tags metadata license title""".split()
)
_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_WORD = re.compile(r"[a-z][a-z0-9]+")


def _stem(word: str) -> str:
    for suf in ("ings", "ing", "ers", "er", "ies", "es", "ed", "s"):
        if len(word) > len(suf) + 3 and word.endswith(suf):
            return word[: -len(suf)] + ("y" if suf == "ies" else "")
    return word


def _terms(text: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall(text.lower()) if len(w) > 3 and w not in _STOP}


def skill_vocabulary(skill_name: str, skill_text: str) -> tuple[set[str], set[str]]:
    """Return (body terms, high-signal phrases) for a skill.

    Phrases come from the skill name, frontmatter description and markdown
    headings; terms come from the *whole* body rather than its first 500 chars
    (which is usually frontmatter).
    """
    text = skill_text or ""
    meta = ""
    m = _FRONTMATTER.match(text)
    if m:
        meta, text = m.group(1), text[m.end():]
    desc = " ".join(
        line.split(":", 1)[1] for line in meta.splitlines()
        if line.strip().lower().startswith("description:")
    )
    headings = " ".join(re.findall(r"^#{1,6}\s+(.+)$", text, re.MULTILINE))
    phrases: set[str] = set()
    for src in (skill_name.replace("-", " ").replace("_", " "), desc, headings):
        words = [w for w in _WORD.findall(src.lower()) if w not in _STOP and len(w) > 2]
        phrases.update(f"{a} {b}" for a, b in zip(words, words[1:]))
    terms = _terms(text) | _terms(desc) | _terms(skill_name.replace("-", " "))
    return terms, phrases


class SkillRanker:
    """Score messages against a skill; higher = stronger, 0 = no signal.

    ``legacy`` is the original boolean heuristic's strength (exact name, name
    words, first-500-char keywords). On top of that, body terms are weighted by
    inverse document frequency over the candidate corpus, so words that appear
    in most messages contribute little. At least two distinct term hits are
    needed before body terms count, mirroring the original floor.
    """

    def __init__(self, skill_name: str, skill_text: str, corpus: Iterable[str],
                 legacy: Callable[[str], int]):
        self.terms, self.phrases = skill_vocabulary(skill_name, skill_text)
        self.legacy = legacy
        docs = [_terms(t) & self.terms for t in corpus]
        n = max(1, len(docs))
        df: dict[str, int] = {}
        for d in docs:
            for t in d:
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}

    def score(self, text: str) -> float:
        base = float(self.legacy(text))
        low = " ".join(_WORD.findall(text.lower()))
        hits = _terms(text) & self.terms
        extra = 0.0
        if len(hits) >= 2:
            extra += sum(max(0.0, self.idf.get(t, 0.0)) for t in hits)
        extra += 4.0 * sum(1 for p in self.phrases if p in low)
        return base + extra


# ── Claude Code project transcripts (opt-in) ──────────────────────────────

MAX_LINE_BYTES = 4_000_000
_SYNTHETIC_PREFIXES = (
    "<command-name>", "<command-message>", "<command-args>",
    "<local-command-stdout>", "<local-command-stderr>", "<system-reminder>",
    "caveat: the messages below were generated", "[request interrupted",
)


def iter_claude_project_files(projects_dir: Path) -> Iterator[Path]:
    """Yield top-level session files, newest first, never following symlinks.

    Only ``projects/<dir>/<session>.jsonl`` is read; nested subagent
    transcripts and symlinked dirs/files are ignored.
    """
    if not projects_dir.is_dir() or projects_dir.is_symlink():
        return
    files = []
    for proj in projects_dir.iterdir():
        if proj.is_symlink() or not proj.is_dir():
            continue
        for f in proj.glob("*.jsonl"):
            if f.is_symlink() or not f.is_file():
                continue
            try:
                files.append((f.stat().st_mtime, str(f), f))
            except OSError:
                continue
    for _, _, f in sorted(files, reverse=True):
        yield f


def _user_prompt(message: dict) -> Optional[str]:
    """Return None only for tool results. Even an empty prompt ends a turn."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            return None
        parts = [b.get("text", "") for b in content
                 if isinstance(b, dict) and b.get("type") == "text"]
        return "\n".join(p for p in parts if isinstance(p, str) and p)
    return ""


def parse_claude_project_session(
    path: Path, project: str, is_secret: Callable[[str], bool],
) -> list[dict]:
    """Parse one Claude Code session JSONL into (user, assistant) pairs.

    Session boundaries: a new real prompt, a sessionId change, or a dropped
    (short / secret / synthetic) prompt closes the current turn, so a reply is
    never attached to an earlier prompt. Sidechain (subagent) and meta records
    are skipped; tool-result records continue the current turn.
    """
    pairs: list[dict] = []
    state: dict = {"user": None, "parts": [], "sid": None, "ts": ""}

    def flush():
        user, parts = state["user"], state["parts"]
        if user and parts:
            reply = "\n".join(parts).strip()
            if reply and not is_secret(user) and not is_secret(reply):
                pairs.append({
                    "source": "claude-code",
                    "task_input": user,
                    "assistant_response": reply,
                    "project": project,
                    "session_id": state["sid"] or path.stem,
                    "timestamp": state["ts"],
                    "transcript": "claude-projects",
                })
        state["user"], state["parts"] = None, []

    try:
        with open(path, "rb") as f:
            for raw in f:
                # An unreadable record could be the start of another turn.
                if len(raw) > MAX_LINE_BYTES:
                    flush()
                    continue
                if not raw.strip():
                    continue
                try:
                    rec = json.loads(raw)
                except (ValueError, RecursionError):
                    flush()
                    continue
                if not isinstance(rec, dict) or rec.get("isSidechain") or rec.get("isMeta"):
                    continue
                kind = rec.get("type")
                if kind not in ("user", "assistant"):
                    continue
                sid = rec.get("sessionId")
                sid = sid if isinstance(sid, str) and sid else None
                if sid and state["sid"] and sid != state["sid"]:
                    flush()
                message = rec.get("message")
                if not isinstance(message, dict):
                    if kind == "user":
                        flush()
                    continue
                if kind == "user":
                    text = _user_prompt(message)
                    if text is None:
                        continue  # tool result: same turn
                    flush()  # any new user text ends the previous turn
                    if sid:
                        state["sid"] = sid
                    text = text.strip()
                    if (len(text) < 10 or is_secret(text)
                            or text.lower().startswith(_SYNTHETIC_PREFIXES)):
                        continue  # dropped prompt; its reply is discarded
                    state["user"] = text
                    ts = rec.get("timestamp")
                    state["ts"] = ts if isinstance(ts, (str, int, float)) else ""
                elif state["user"] is not None:
                    content = message.get("content")
                    if isinstance(content, str):
                        content = [{"type": "text", "text": content}]
                    if not isinstance(content, list):
                        continue
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            t = block.get("text")
                            if isinstance(t, str) and t.strip():
                                state["parts"].append(t.strip())
        flush()
    except OSError:
        return pairs
    return pairs
