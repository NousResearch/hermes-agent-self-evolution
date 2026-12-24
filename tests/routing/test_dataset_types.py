"""Regression: dataset load boundary validates row object and label/field types.

A syntactically valid JSON line whose structure is wrong (an array row, a list
label, a non-string split/kind) must raise a controlled ValueError at load — not
a TypeError from a later membership test, index or hash. transfer --summary-only
reports the fixed dataset_load_error category (exit 2) with no traceback, no
untrusted content, no success report and no created/overwritten output file;
normal mode keeps a safe line-numbered diagnostic. Historically valid labels
(including null expected/decoy abstain) and id/query coercion are preserved.
"""

import json
from pathlib import Path

import pytest

from evolution.routing import RoutingDataset, RoutingExample, SkillCatalog, SkillEntry, check_integrity, trace_plan
from evolution.routing.cli import main

SENTINELS = ("PRIVATE_ID", "PRIVATE_QUERY", "PRIVATE_ANSWER", "UNTRUSTED_KEY")

# (raw JSON line, reason substring). Sentinels embedded in untrusted values assert
# that neither summary nor normal mode echoes them. Bounded, table-driven.
ILLEGAL = [
    ('[]', 'row must be a JSON object'),                                            # original case 1
    ('{"id":"r","query":"q","expected":[]}', 'expected must be a string or null'),  # original case 2
    ('["PRIVATE_QUERY"]', 'row must be a JSON object'),
    ('"PRIVATE_QUERY"', 'row must be a JSON object'),
    ('5', 'row must be a JSON object'),
    ('null', 'row must be a JSON object'),
    ('true', 'row must be a JSON object'),
    ('{"id":"r","query":"q","expected":["PRIVATE_ANSWER"]}', 'expected must be a string or null'),
    ('{"id":"r","query":"q","expected":{"PRIVATE_ANSWER":"x"}}', 'expected must be a string or null'),
    ('{"id":"r","query":"q","expected":5}', 'expected must be a string or null'),
    ('{"id":"r","query":"q","expected":true}', 'expected must be a string or null'),
    ('{"id":"r","query":"q","decoy":["PRIVATE_ANSWER"]}', 'decoy must be a string or null'),
    ('{"id":"r","query":"q","decoy":5}', 'decoy must be a string or null'),
    ('{"id":"r","query":"q","split":["PRIVATE_ID"]}', 'split must be a string'),
    ('{"id":"r","query":"q","split":5}', 'split must be a string'),
    ('{"id":"r","query":"q","split":true}', 'split must be a string'),
    ('{"id":"r","query":"q","kind":["UNTRUSTED_KEY"]}', 'kind must be a string'),
    ('{"id":"r","query":"q","kind":{"UNTRUSTED_KEY":"x"}}', 'kind must be a string'),
    ('{"query":"q"}', 'bad routing example'),   # missing required id -> KeyError wrapped by load
    ('{', 'bad routing example'),               # syntactically invalid JSON
]
# from_dict raises ValueError for structural/type faults; missing id is KeyError and
# invalid JSON is a load-level parse error, so those two are load-only.
TYPE_ILLEGAL = [(raw, reason) for raw, reason in ILLEGAL if reason != 'bad routing example']


def _assert_clean(*texts):
    joined = "\n".join(t for t in texts if t)
    for s in SENTINELS:
        assert s not in joined, f"sentinel {s!r} leaked: {joined!r}"
    assert "Traceback" not in joined


# ---- library entry ---------------------------------------------------------

@pytest.mark.parametrize("raw,reason", TYPE_ILLEGAL)
def test_from_dict_rejects_bad_types(raw, reason):
    with pytest.raises(ValueError) as ei:
        RoutingExample.from_dict(json.loads(raw))
    assert reason in str(ei.value)
    _assert_clean(str(ei.value))


def test_from_dict_missing_id_raises_keyerror():
    with pytest.raises(KeyError):
        RoutingExample.from_dict({"query": "q"})


@pytest.mark.parametrize("raw,reason", ILLEGAL)
def test_load_wraps_with_path_and_line(tmp_path, raw, reason):
    p = tmp_path / "d.jsonl"
    p.write_text(raw + "\n", encoding="utf-8")
    with pytest.raises(ValueError) as ei:
        RoutingDataset.load(p)
    msg = str(ei.value)
    assert f"{p}:1:" in msg and "bad routing example" in msg and reason in msg
    _assert_clean(msg)


VALID = [
    ({"id": "a", "query": "q", "expected": None, "kind": "no_skill"}, None, "no_skill", "test"),
    ({"id": "a", "query": "q"}, None, "positive", "test"),                      # expected absent -> None
    ({"id": "a", "query": "q", "expected": "notes"}, "notes", "positive", "test"),
    ({"id": "a", "query": "q", "expected": "notes", "decoy": None}, "notes", "positive", "test"),
    ({"id": "a", "query": "q", "expected": "notes", "split": "dev", "kind": "hard_negative", "decoy": "tasks"},
     "notes", "hard_negative", "dev"),
    ({"id": 123, "query": 456, "expected": "notes"}, "notes", "positive", "test"),  # historical id/query coercion
]


@pytest.mark.parametrize("d,expected,kind,split", VALID)
def test_valid_labels_defaults_and_coercion_preserved(d, expected, kind, split):
    e = RoutingExample.from_dict(d)
    assert e.expected == expected and e.kind == kind and e.split == split
    assert e.id == str(d["id"]) and e.query == str(d["query"])


def test_null_expected_loads_and_passes_integrity(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text(json.dumps({"id": "a", "query": "generic request", "expected": None, "kind": "no_skill"}) + "\n",
                 encoding="utf-8")
    ds = RoutingDataset.load(p)
    assert ds.examples[0].expected is None
    assert check_integrity(ds).ok          # null abstain label must not TypeError


# ---- CLI -------------------------------------------------------------------

CAT = SkillCatalog((
    SkillEntry("notes", "capture meeting minutes and action items", "productivity"),
    SkillEntry("tasks", "track todo checklist deadlines", "productivity"),
    SkillEntry("weather", "forecast rain temperature climate", "science"),
))
CAND = CAT.with_descriptions({"notes": "capture meeting minutes action items standup"})


def _base_ds():
    return RoutingDataset([RoutingExample(f"q{i}", f"generic request {i}", None, kind="no_skill") for i in range(3)])


def _skills(tmp_path):
    root = tmp_path / "skills"
    for e in CAT.entries:
        d = root / e.category / e.name
        d.mkdir(parents=True, exist_ok=True)
        (d / "SKILL.md").write_text(f"---\nname: {e.name}\ndescription: {e.description}\n---\n", encoding="utf-8")
    return root


def _traces(ds, cat):
    return [dict(tpl, output="NONE", model="public-script") for tpl in (t for _, t in trace_plan(ds, cat))]


def _cli_setup(tmp_path, dataset_text):
    ds = _base_ds()
    sk = _skills(tmp_path)
    (tmp_path / "d.jsonl").write_text(dataset_text, encoding="utf-8")
    (tmp_path / "c.json").write_text(json.dumps({"notes": CAND.get("notes").description}), encoding="utf-8")
    for name, cat in (("a.jsonl", CAT), ("b.jsonl", CAND)):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in _traces(ds, cat)), encoding="utf-8")
    return ["transfer", "--skills-dir", str(sk), "--dataset", str(tmp_path / "d.jsonl"),
            "--candidate", str(tmp_path / "c.json"), "--pin", ds.split("test").digest(), "--threshold", "0",
            "--model-original", str(tmp_path / "a.jsonl"), "--model-candidate", str(tmp_path / "b.jsonl")]


def _invoke(tmp_path, capsys, args, *, summary, mode):
    out = tmp_path / "out.json"
    out.unlink(missing_ok=True)
    if mode == "old":
        out.write_text("OLD_FILE_SENTINEL", encoding="utf-8")
    full = args + (["--summary-only"] if summary else []) + (["--output", str(out)] if mode != "none" else [])
    rc = main(full)
    cap = capsys.readouterr()
    if mode == "old":
        state = out.read_text(encoding="utf-8")
    else:
        state = "CREATED" if out.exists() else "absent"
    file_text = out.read_text(encoding="utf-8") if out.exists() else None
    return rc, cap.out, cap.err, state, file_text


@pytest.mark.parametrize("mode", ["none", "new", "old"])
@pytest.mark.parametrize("raw,reason", ILLEGAL)
def test_cli_summary_illegal_dataset_redacted(tmp_path, capsys, raw, reason, mode):
    args = _cli_setup(tmp_path, raw + "\n")
    rc, out, err, state, file_text = _invoke(tmp_path, capsys, args, summary=True, mode=mode)
    assert rc == 2
    assert "dataset_load_error" in err
    assert out == ""                       # no success report
    _assert_clean(out, err, file_text)
    assert state == ("OLD_FILE_SENTINEL" if mode == "old" else "absent")  # never created/overwritten


@pytest.mark.parametrize("raw,reason", ILLEGAL)
def test_cli_normal_illegal_dataset_keeps_safe_detail(tmp_path, capsys, raw, reason):
    args = _cli_setup(tmp_path, raw + "\n")
    rc, out, err, state, file_text = _invoke(tmp_path, capsys, args, summary=False, mode="none")
    assert rc == 2
    assert "bad routing example" in err and reason in err and ":1:" in err
    assert "Traceback" not in err
    _assert_clean(out, err)                # reason is field+type, never the untrusted value
    assert out == "" and state == "absent"


def test_cli_valid_dataset_summary_success_unchanged(tmp_path, capsys):
    ds = _base_ds()
    text = "".join(json.dumps(e.to_dict()) + "\n" for e in ds.examples)
    args = _cli_setup(tmp_path, text)
    rc, out, err, state, file_text = _invoke(tmp_path, capsys, args, summary=True, mode="new")
    assert rc == 0 and err == ""
    j = json.loads(out)
    assert j["confirmatory"] and j["per_query"] == [] and j["categories"] == {}
    assert j["evidence"]["model"]["original"] == "public-script"
    assert out == file_text and state == "CREATED"
    _assert_clean(out, err, file_text)


def test_cli_valid_dataset_check_ok(tmp_path, capsys):
    ds = _base_ds()
    text = "".join(json.dumps(e.to_dict()) + "\n" for e in ds.examples)
    sk = _skills(tmp_path)
    (tmp_path / "d.jsonl").write_text(text, encoding="utf-8")
    rc = main(["check", "--skills-dir", str(sk), "--dataset", str(tmp_path / "d.jsonl")])
    cap = capsys.readouterr()
    assert rc == 0
    assert json.loads(cap.out)["ok"] is True