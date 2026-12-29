"""Ranking, Claude project transcripts, provenance and redaction for importers."""

import json
import os
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from evolution.core import external_importers as ei
from evolution.core.dataset_builder import EvalExample
from evolution.core.external_importers import (
    ClaudeCodeImporter,
    CopilotImporter,
    HermesSessionImporter,
    RelevanceFilter,
    _contains_secret,
    _is_relevant_to_skill,
    _relevance_score,
    build_dataset_from_external,
)
from evolution.core.session_import import group_key, parse_claude_project_session, scrub_for_dataset

SKILL = """---
name: github-code-review
description: Review pull requests and diffs for bugs, security issues and style.
version: 1.0
---
# Reviewing a pull request
Read the diff, check tests, flag security vulnerabilities and leave inline comments.
## Inline comments
Prefer concrete suggestions with line references.
"""


def _stub_filter(relevant=lambda m: True):
    """RelevanceFilter whose judge records what it was asked to score."""
    rf = RelevanceFilter.__new__(RelevanceFilter)
    rf.model = "stub"
    seen = []

    def scorer(**kw):
        seen.append(kw["user_message"])
        ok = relevant(kw["user_message"])
        return MagicMock(scoring=json.dumps({"relevant": ok, "expected_behavior": "do it",
                                             "difficulty": "easy", "category": "c"}))
    rf.scorer = scorer
    return rf, seen


@pytest.fixture
def no_llm():
    with patch.object(ei, "dspy") as d:
        d.context.return_value.__enter__ = MagicMock(return_value=None)
        d.context.return_value.__exit__ = MagicMock(return_value=False)
        yield d


# ── ranking (#149, #26) ───────────────────────────────────────────────────

def test_strongest_match_last_is_scored_before_cap(no_llm):
    weak = [{"source": "hermes", "task_input": f"my github token rotation chore number {i}"} for i in range(20)]
    strong = {"source": "hermes", "task_input": "please do a github code review of this pull request diff"}
    rf, seen = _stub_filter()
    rf.filter_and_score(weak + [strong], "github-code-review", SKILL, max_examples=1)
    assert seen[0] == strong["task_input"]


def test_body_vocabulary_reaches_candidates_main_would_miss(no_llm):
    # No skill-name words and nothing from the first 500 chars' keywords.
    msg = {"source": "hermes", "task_input": "Leave inline comments on this diff and flag the security vulnerabilities"}
    assert not _is_relevant_to_skill(msg["task_input"], "github-code-review", "x" * 600)
    filler = [{"source": "hermes", "task_input": f"weather forecast for city number {i} tomorrow"} for i in range(50)]
    rf, seen = _stub_filter()
    rf.filter_and_score(filler + [msg], "github-code-review", "---\n" + "pad " * 200 + "\n---\n" + SKILL, max_examples=2)
    assert seen[0] == msg["task_input"]


def test_boolean_heuristic_unchanged():
    texts = ["github stuff here", "unrelated cooking recipe", "code review please", "pull request diff security"]
    for t in texts:
        assert _is_relevant_to_skill(t, "github-code-review", SKILL) == (_relevance_score(t, "github-code-review", SKILL) > 0)


def test_duplicate_prompts_across_sources_scored_once(no_llm):
    a = {"source": "hermes", "task_input": "github code review of my PR please"}
    b = {"source": "copilot", "task_input": "GitHub  code review of my PR please"}
    rf, seen = _stub_filter()
    out = rf.filter_and_score([a, b], "github-code-review", SKILL, max_examples=5)
    assert len(seen) == 1 and len(out) == 1


def test_non_text_messages_ignored(no_llm):
    rf, seen = _stub_filter()
    msgs = [{"source": "x", "task_input": ["list"]}, {"source": "x", "task_input": None}, "str",
            {"source": "x", "task_input": "github code review now", "assistant_response": None}]
    out = rf.filter_and_score(msgs, "github-code-review", SKILL, max_examples=5)
    assert seen == ["github code review now"] and len(out) == 1


# ── secrets and redaction (#54) ───────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "token eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N",
    "connect postgres://admin:hunter22@db.internal/app",
    "-----BEGIN OPENSSH PRIVATE KEY-----",
    "api_key = 'abcd1234efgh5678ijkl'",
    "glpat-abcdefghijklmnopqrst",
])
def test_extra_secret_formats(text):
    assert _contains_secret(text)


@pytest.mark.parametrize("text", ["see https://example.com/a@b", "the api key is in the vault",
                                  "jwt tokens start with eyJ", "code review my PR"])
def test_extra_patterns_no_prose_false_positive(text):
    assert not _contains_secret(text)


def test_judge_echoed_secret_dropped_and_paths_scrubbed(no_llm):
    rf, _ = _stub_filter()
    rf.scorer = lambda **kw: MagicMock(scoring=json.dumps({
        "relevant": True, "expected_behavior": "use ghp_abcdefghijklmnop1234", "category": "c"}))
    assert rf.filter_and_score([{"source": "h", "task_input": "github code review x"}],
                               "github-code-review", SKILL) == []
    rf, _ = _stub_filter()
    out = rf.filter_and_score([{"source": "h", "task_input": "github code review of /home/alice/repo/x.py for bob@corp.com"}],
                              "github-code-review", SKILL)
    assert out[0].task_input == "github code review of ~/repo/x.py for <email>"
    assert scrub_for_dataset(r"C:\Users\Bob\x") == r"~\x"


# ── grouping and provenance (#211) ───────────────────────────────────────

def test_group_is_opaque_and_idless_prompts_grouped():
    sid = "20261213_101010_deadbeef"
    g = group_key({"source": "hermes", "session_id": sid, "task_input": "a"})
    assert sid not in g and g == group_key({"source": "hermes", "session_id": sid, "task_input": "b"})
    assert g != group_key({"source": "copilot", "session_id": sid, "task_input": "a"})
    p1 = group_key({"source": "claude-code", "session_id": "", "task_input": "Fix  the BUG"})
    assert p1 == group_key({"source": "claude-code", "task_input": "fix the bug"})


def test_dataset_and_provenance_contain_no_raw_ids_or_paths(tmp_path, no_llm):
    msgs = [{"source": "copilot", "task_input": f"github code review session {s} turn {t}",
             "assistant_response": "ok", "session_id": f"SECRET-SESSION-{s}", "project": "/home/alice/proj"}
            for s in range(6) for t in range(4)]
    rf, _ = _stub_filter()
    with patch.object(CopilotImporter, "extract_messages", return_value=msgs), \
         patch.object(ei, "RelevanceFilter", return_value=rf):
        ds = build_dataset_from_external("github-code-review", SKILL, ["copilot"], tmp_path, "stub", 50)
    blob = "".join(p.read_text() for p in tmp_path.iterdir())
    assert "SECRET-SESSION" not in blob and "alice" not in blob
    for split in (ds.train, ds.val, ds.holdout):
        assert split
    groups = [{e.group for e in s} for s in (ds.train, ds.val, ds.holdout)]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    prov = [json.loads(l) for l in (tmp_path / "provenance.jsonl").read_text().splitlines()]
    assert len(prov) == 24 and {p["extraction_reason"] for p in prov} == {"heuristic"}
    assert all(p["project"].startswith("p") for p in prov)


def test_judge_rejections_cannot_reassign_surviving_families(tmp_path, no_llm):
    messages = [dict(source="hermes", session_id=f"s{i}", task_input=f"github code review diff number {i}")
                for i in range(40)]

    def collect(name, accept):
        rf, seen = _stub_filter(accept)
        with patch.object(HermesSessionImporter, "extract_messages", return_value=messages), \
             patch.object(ei, "RelevanceFilter", return_value=rf):
            ds = build_dataset_from_external("github-code-review", SKILL, ["hermes"], tmp_path / name, "stub", 80)
        assert len(seen) <= 3 * 80
        return {ex.group: split for split in ("train", "val", "holdout") for ex in getattr(ds, split)}

    baseline = collect("all", lambda _: True)
    reduced = collect("filtered", lambda task: int(task.split()[-1]) % 3 != 0)
    assert len(baseline) == 40 and len(reduced) == 26
    assert {key: baseline[key] for key in reduced} == reduced


def test_fixed_partitions_isolate_caps_and_quarantine_persisted_duplicates(no_llm):
    examples = [dict(source="hermes", session_id=f"s{i}", task_input=f"github code review diff {i}")
                for i in range(120)]
    by_split = {ei._family_split(group_key(m)): m for m in examples}
    left, right = by_split["train"], by_split["holdout"]
    duplicate_rows = [dict(left, task_input="review changes from a@example.org"),
                      dict(right, task_input="review changes from b@example.org")]
    assert not any(ei._partition_candidates(duplicate_rows).values())
    rf, seen = _stub_filter(lambda _: False)
    assert not rf.filter_and_score(examples, "github-code-review", SKILL, 8, partitioned=True)
    assert len(seen) == 24
    train = [m for m in examples if ei._family_split(group_key(m)) == "train"]
    rf, train_only = _stub_filter(lambda _: False)
    rf.filter_and_score(train, "github-code-review", SKILL, 8, partitioned=True)
    assert seen[:12] == train_only and len(train_only) == 12


# ── Claude project transcripts (#40) ──────────────────────────────────────

def _rec(kind, content, sid="S1", **kw):
    return json.dumps({"type": kind, "sessionId": sid, "message": {"role": kind, "content": content}, **kw})


def _write_session(d, name, lines):
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.jsonl"
    p.write_text("\n".join(lines) + "\n")
    return p


def test_projects_off_by_default_and_opt_in(tmp_path):
    proj = tmp_path / "projects"
    _write_session(proj / "-home-a-repo", "S1", [
        _rec("user", "Please review my pull request diff"),
        _rec("assistant", [{"type": "text", "text": "Looking."}, {"type": "tool_use", "name": "Read"}]),
        _rec("user", [{"type": "tool_result", "content": "file"}]),
        _rec("assistant", [{"type": "text", "text": "Found a bug."}]),
    ])
    hist = tmp_path / "history.jsonl"
    hist.write_text(json.dumps({"display": "Please review my pull request diff", "sessionId": "S1"}) + "\n"
                    + json.dumps({"display": "history only prompt here", "sessionId": "S9"}) + "\n")
    with patch.object(ClaudeCodeImporter, "PROJECTS_DIR", proj), patch.object(ClaudeCodeImporter, "HISTORY_PATH", hist):
        default = ClaudeCodeImporter.extract_messages()
        assert all("assistant_response" not in m for m in default) and len(default) == 2
        opted = ClaudeCodeImporter.extract_messages(include_projects=True)
    assert opted[0]["assistant_response"] == "Looking.\nFound a bug."
    assert [m["task_input"] for m in opted] == ["Please review my pull request diff", "history only prompt here"]


def test_short_or_secret_prompt_never_inherits_previous_reply(tmp_path):
    p = _write_session(tmp_path / "proj", "S1", [
        _rec("user", "First real question here"),
        _rec("user", "ok"),
        _rec("assistant", [{"type": "text", "text": "reply to ok"}]),
        _rec("user", "Second real question, key sk-ant-api03-xxxxxxxxxxxx"),
        _rec("assistant", [{"type": "text", "text": "reply to secret"}]),
        _rec("user", "Third real question here"),
        _rec("assistant", [{"type": "text", "text": "reply three"}]),
    ])
    pairs = parse_claude_project_session(p, "proj", _contains_secret)
    assert [(x["task_input"], x["assistant_response"]) for x in pairs] == [("Third real question here", "reply three")]


@pytest.mark.parametrize("interruption", [
    _rec("user", [{"type": "image", "source": {}}]),
    _rec("user", [{"type": "text", "text": ""}]),
    _rec("user", "oversized prompt " * 50),
    json.dumps({"type": "user", "message": None}),
    '{"type": "user", "message":',
])
def test_unreadable_prompt_ends_previous_turn(tmp_path, monkeypatch, interruption):
    monkeypatch.setattr("evolution.core.session_import.MAX_LINE_BYTES", 512)
    path = _write_session(tmp_path, "chat", [
        _rec("user", "First review request"),
        _rec("assistant", "First review"),
        interruption,
        _rec("assistant", "Reply to a different request"),
        _rec("user", "Last review request"),
        _rec("assistant", "Last review"),
    ])
    pairs = parse_claude_project_session(path, "proj", _contains_secret)
    assert [(p["task_input"], p["assistant_response"]) for p in pairs] == [
        ("First review request", "First review"),
        ("Last review request", "Last review"),
    ]


def test_session_change_sidechain_meta_and_garbage(tmp_path):
    p = _write_session(tmp_path / "proj", "file", [
        "not json", "5", "[]", json.dumps({"type": "user", "message": "str"}),
        _rec("user", "Question in session one"),
        _rec("assistant", [{"type": "text", "text": "subagent text"}], isSidechain=True),
        _rec("user", "<command-name>/clear</command-name> stuff", isMeta=False),
        _rec("assistant", [{"type": "text", "text": "after command"}]),
        _rec("user", "Question two in session one"),
        _rec("assistant", [{"type": "text", "text": "leaked across"}], sid="S2"),
        _rec("user", [{"type": "text", "text": "Block prompt in session two"}], sid="S2"),
        _rec("assistant", "plain string reply", sid="S2"),
    ])
    pairs = parse_claude_project_session(p, "proj", _contains_secret)
    assert [(x["task_input"], x["assistant_response"], x["session_id"]) for x in pairs] == [
        ("Block prompt in session two", "plain string reply", "S2")]


def test_symlinks_and_nested_subagent_files_ignored(tmp_path):
    proj = tmp_path / "projects"
    good = [_rec("user", "Top level question here"), _rec("assistant", [{"type": "text", "text": "ok"}])]
    _write_session(proj / "p", "S1", good)
    _write_session(proj / "p" / "S1" / "subagents", "agent-1", good)
    outside = _write_session(tmp_path / "outside", "S9", good)
    os.symlink(outside, proj / "p" / "link.jsonl")
    os.symlink(tmp_path / "outside", proj / "linkdir")
    with patch.object(ClaudeCodeImporter, "PROJECTS_DIR", proj):
        assert len(ClaudeCodeImporter.extract_project_pairs()) == 1
    with patch.object(ClaudeCodeImporter, "PROJECTS_DIR", tmp_path / "missing"):
        assert ClaudeCodeImporter.extract_project_pairs() == []


def test_history_non_object_lines_do_not_crash(tmp_path):
    hist = tmp_path / "h.jsonl"
    hist.write_text('5\n"s"\n{"display": ["x"]}\n{"display": "valid prompt text"}\n')
    with patch.object(ClaudeCodeImporter, "HISTORY_PATH", hist):
        assert [m["task_input"] for m in ClaudeCodeImporter.extract_messages()] == ["valid prompt text"]


# ── CLI wiring (#54 dry-run, opt-in flag) ─────────────────────────────────

def test_dry_run_reports_availability_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    skill = tmp_path / "hh" / "skills" / "github-code-review"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(SKILL)
    proj = tmp_path / "projects"
    _write_session(proj / "p", "S1", [_rec("user", "github code review please"),
                                      _rec("assistant", [{"type": "text", "text": "ok"}])])
    with patch.object(ClaudeCodeImporter, "PROJECTS_DIR", proj), \
         patch.object(ClaudeCodeImporter, "HISTORY_PATH", tmp_path / "none.jsonl"), \
         patch.object(CopilotImporter, "SESSION_DIR", tmp_path / "none"), \
         patch.object(ei.dspy, "LM", side_effect=AssertionError("no model in dry run")):
        off = CliRunner().invoke(ei.main, ["--skill", "github-code-review", "--dry-run"])
        on = CliRunner().invoke(ei.main, ["--skill", "github-code-review", "--dry-run", "--claude-projects"])
    assert off.exit_code == 0 and on.exit_code == 0, off.output + on.output
    off, on = (MagicMock(output=" ".join(r.output.split())) for r in (off, on))
    assert "claude-code: unavailable, 0 messages" in off.output and "--claude-projects" in off.output
    assert "copilot: unavailable" in off.output and "hermes: unavailable" in off.output
    assert "claude-code: available, 1 messages (1 with replies" in on.output and "1 heuristic" in on.output


def test_cli_passes_claude_projects_opt_in(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    skill = tmp_path / "skills" / "fixture"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("fixture skill")
    with patch.object(ei, "build_dataset_from_external") as build:
        r = CliRunner().invoke(ei.main, ["--skill", "fixture", "--allow-session-data", "--claude-projects", "--model", "openai/test",
                                         "--output", str(tmp_path / "o")])
    assert r.exit_code == 0 and build.call_args.kwargs["claude_projects"] is True

def test_quoted_field_boundaries():
    for key in ("token", "api_key"):
        for value in ("abc,defghijklmn", "abc defghijklmn", "abc]defghijklmn", "abc'defghijklmn",
                      'abc"defghijklmn', 'abc\\defghi', 'abc\ndefghi'):
            field = json.dumps({key: value})
            assert _contains_secret(field) and _contains_secret(json.dumps(field))
    for key, value in (("password", ""), ("access_token", None), ("token", "CPU"), ("token", 'abc"defgh')):
        field = json.dumps({key: value, "description": "a long harmless description"})
        assert not _contains_secret(field) and not _contains_secret(json.dumps(field))
    assert _contains_secret('{"password": "null"}')


def test_quoted_credentials_never_reach_relevance_scoring(no_llm):
    prefix = "review this github change " * 50
    clean = 'review github code for {"token": "CPU", "token_count": 1000}'
    rows = [dict(source="hermes", task_input=clean)]
    for key in ("password", "SECRET", "token", "access_token", "client_secret", "api_key"):
        field = json.dumps({key: 'syn"thetic-canary'})
        rows.append(dict(source="hermes", task_input=prefix + field))
        rows.append(dict(source="copilot", task_input=f"review github code for {key}",
                         assistant_response=json.dumps(field)))
    for aligned in (False, True):
        rf, seen = _stub_filter()
        examples = rf.filter_and_score(rows, "github-code-review", SKILL, score_saved_task=aligned)
        assert seen == [clean]
        assert [ex.task_input for ex in examples] == [clean]


def test_saved_task_scoring_is_opt_in_and_matches_dataset(no_llm):
    rf, seen = _stub_filter()
    prefix = "review this github change " * 50
    msgs = [{"source": "hermes", "task_input": prefix + " /home/alice/project " + key,
             "assistant_response": "reply" * 400} for key in ("first", "second")]
    old = rf.filter_and_score(msgs, "github-code-review", SKILL)
    assert len(old) == 2 and seen == [prefix[:1000]] * 2
    seen.clear()
    new = rf.filter_and_score(msgs, "github-code-review", SKILL, score_saved_task=True)
    assert seen == [ex.task_input for ex in new] == [ex.task_input for ex in old]
    assert len(set(seen)) == 2 and all("alice" not in s for s in seen)
    assert all(len(s) <= 2000 for s in seen)
    seen.clear()
    cut = prefix.ljust(1994, ".") + " alice@example.org"
    rf.filter_and_score([{"source": "hermes", "task_input": cut}], "github-code-review", SKILL,
                        partitioned=True, score_saved_task=True)
    assert not seen

def test_import_uses_optimizer_vote_identity_before_judging(no_llm):
    rows = [dict(source="hermes", session_id=f"s{i}", task_input="Review GitHub code!")
            for i in range(40)]
    by_split = {ei._family_split(group_key(m)): m for m in rows}
    train = by_split["train"]
    variant = dict(by_split["holdout"], task_input="REVIEW github code?")
    rf, seen = _stub_filter()
    rf.filter_and_score([train, variant], "github-code-review", SKILL, partitioned=True)
    assert not seen
    rf.filter_and_score([train, dict(train, task_input=variant["task_input"])],
                        "github-code-review", SKILL, partitioned=True)
    assert len(seen) == 1

@pytest.mark.parametrize("aligned", [False, True])
def test_rubric_provenance_matches_saved_content_and_actual_view(no_llm, tmp_path, aligned):
    import hashlib
    import json

    rf, seen = _stub_filter()
    msg = dict(source="hermes", task_input="Review /home/alice/ " + "issue " * 220,
               rubric_source="verified", assistant_response="private reply")
    examples = rf.filter_and_score([msg], "github-code-review", SKILL, score_saved_task=aligned)
    ei._write_provenance(tmp_path, ei.EvalDataset(train=examples), rf.last_provenance)
    raw = (tmp_path / "provenance.jsonl").read_text()
    rec = json.loads(raw)
    assert rec["rubric_source"] == "model_generated"
    assert rec["judge_input_matches_saved_task"] is aligned
    assert rec["judge_task_chars"] == len(seen[0])
    assert rec["saved_task_sha256"] == hashlib.sha256(examples[0].task_input.encode()).hexdigest()
    assert rec["rubric_sha256"] == hashlib.sha256(examples[0].expected_behavior.encode()).hexdigest()
    assert "alice" not in raw and "private reply" not in raw and "do it" not in raw
