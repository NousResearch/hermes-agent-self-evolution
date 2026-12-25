"""Regression: transfer --summary-only must redact early input-stage failures.

Covers catalog load (duplicate/invalid skill name), dataset load, selector
construction, and candidate parsing/rejection (unknown keys, ID->answer or
query->answer maps misused as a candidate). Synthetic sentinels assert that
stdout, stderr and any --output file carry no untrusted input values, while
normal mode keeps the full diagnostic and exit codes stay correct.
"""

import json
from pathlib import Path

import pytest

from evolution.routing import RoutingDataset, RoutingExample, SkillCatalog, SkillEntry, trace_plan
from evolution.routing.cli import main

CAT = SkillCatalog((
    SkillEntry("notes", "capture meeting minutes and action items", "productivity"),
    SkillEntry("tasks", "track todo checklist deadlines", "productivity"),
    SkillEntry("weather", "forecast rain temperature climate", "science"),
))
CAND = CAT.with_descriptions({"notes": "capture meeting minutes action items standup"})
SENTINELS = ("PRIVATE_ID", "PRIVATE_QUERY", "PRIVATE_ANSWER", "UNTRUSTED_KEY")


def _assert_clean(*texts):
    joined = "\n".join(t for t in texts if t)
    for s in SENTINELS:
        assert s not in joined, f"sentinel {s!r} leaked: {joined!r}"
    assert "Traceback" not in joined


def _ds():
    return RoutingDataset([RoutingExample(f"PRIVATE_ID_{i}", f"PRIVATE_QUERY_{i}", None, kind="no_skill")
                           for i in range(3)])


def _traces(ds, cat):
    return [dict(tpl, output=f"PRIVATE_ANSWER_{i}", model="public-script")
            for i, (_, tpl) in enumerate(trace_plan(ds, cat))]


def _skills(tmp_path, entries=None, dup=False):
    root = tmp_path / "skills"
    if dup:
        for i in range(2):
            d = root / str(i)
            d.mkdir(parents=True, exist_ok=True)
            (d / "SKILL.md").write_text("---\nname: UNTRUSTED_KEY\ndescription: example\n---\n", encoding="utf-8")
        return root
    for e in (entries or CAT.entries):
        d = root / e.category / e.name
        d.mkdir(parents=True, exist_ok=True)
        (d / "SKILL.md").write_text(f"---\nname: {e.name}\ndescription: {e.description}\n---\n# body\n",
                                    encoding="utf-8")
    return root


def _setup(tmp_path, candidate_text, *, skills=None, dataset_text=None, threshold="0"):
    ds = _ds()
    sk = skills if skills is not None else _skills(tmp_path)
    data = tmp_path / "d.jsonl"
    data.write_text(dataset_text if dataset_text is not None
                    else "".join(json.dumps(e.to_dict()) + "\n" for e in ds.examples), encoding="utf-8")
    cf = tmp_path / "c.json"
    cf.write_text(candidate_text, encoding="utf-8")
    pa, pb = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    pa.write_text("".join(json.dumps(r) + "\n" for r in _traces(ds, CAT)), encoding="utf-8")
    pb.write_text("".join(json.dumps(r) + "\n" for r in _traces(ds, CAND)), encoding="utf-8")
    args = ["transfer", "--skills-dir", str(sk), "--dataset", str(data), "--candidate", str(cf),
            "--pin", ds.digest(), "--model-original", str(pa), "--model-candidate", str(pb)]
    if threshold is not None:
        args += ["--threshold", threshold]
    return args, ds


def _invoke(tmp_path, capsys, args, *, summary, output):
    out = tmp_path / "out.json"
    out.unlink(missing_ok=True)
    full = args + (["--summary-only"] if summary else []) + (["--output", str(out)] if output else [])
    rc = main(full)
    cap = capsys.readouterr()
    file_text = out.read_text(encoding="utf-8") if out.exists() else None
    return rc, cap.out, cap.err, file_text, out.exists()


@pytest.mark.parametrize("output", [False, True])
@pytest.mark.parametrize("candidate,category", [
    (json.dumps({"UNTRUSTED_KEY": "x"}), "candidate_error"),                 # unknown skill key
    (json.dumps({f"PRIVATE_ID_{i}": f"PRIVATE_ANSWER_{i}" for i in range(3)}), "candidate_error"),  # ID->answer map
    (json.dumps({f"PRIVATE_QUERY_{i}": f"PRIVATE_ANSWER_{i}" for i in range(3)}), "candidate_error"),  # query->answer map
    ('{"PRIVATE_ID_0":"PRIVATE_ANSWER_0",', "candidate_error"),              # malformed candidate JSON
])
def test_summary_candidate_errors_redacted(tmp_path, capsys, candidate, category, output):
    args, _ = _setup(tmp_path, candidate)
    rc, out, err, file_text, exists = _invoke(tmp_path, capsys, args, summary=True, output=output)
    assert rc == 2
    _assert_clean(out, err, file_text)
    assert category in err
    assert out == ""              # early errors emit no stdout report
    assert not exists             # and create no output file


@pytest.mark.parametrize("output", [False, True])
def test_summary_duplicate_skill_name_redacted(tmp_path, capsys, output):
    args, _ = _setup(tmp_path, json.dumps({"notes": "x"}), skills=_skills(tmp_path, dup=True))
    rc, out, err, file_text, exists = _invoke(tmp_path, capsys, args, summary=True, output=output)
    assert rc == 2
    _assert_clean(out, err, file_text)
    assert "catalog_load_error" in err
    assert out == "" and not exists


@pytest.mark.parametrize("output", [False, True])
def test_summary_bad_dataset_redacted(tmp_path, capsys, output):
    args, _ = _setup(tmp_path, json.dumps({"notes": "x"}), dataset_text='{"query": "PRIVATE_QUERY",')
    rc, out, err, file_text, exists = _invoke(tmp_path, capsys, args, summary=True, output=output)
    assert rc == 2
    _assert_clean(out, err, file_text)
    assert "dataset_load_error" in err
    assert out == "" and not exists


def test_summary_selector_error_redacted(tmp_path, capsys):
    # No --threshold and a test-only split: dev calibration fails at selector build.
    args, _ = _setup(tmp_path, json.dumps({"notes": "x"}), threshold=None)
    rc, out, err, file_text, exists = _invoke(tmp_path, capsys, args, summary=True, output=True)
    assert rc == 2
    _assert_clean(out, err, file_text)
    assert "selector_error" in err
    assert out == "" and not exists


def test_summary_empty_catalog_redacted(tmp_path, capsys):
    empty = tmp_path / "empty_skills"
    empty.mkdir()
    args, _ = _setup(tmp_path, json.dumps({"notes": "x"}), skills=empty)
    rc, out, err, file_text, exists = _invoke(tmp_path, capsys, args, summary=True, output=True)
    assert rc == 2
    _assert_clean(out, err, file_text)
    assert "catalog_empty" in err


def test_normal_mode_candidate_error_keeps_detail(tmp_path, capsys):
    # Without --summary-only the untrusted-key diagnostic is preserved (control).
    cand = json.dumps({f"PRIVATE_ID_{i}": f"PRIVATE_ANSWER_{i}" for i in range(3)})
    args, _ = _setup(tmp_path, cand)
    rc, out, err, file_text, exists = _invoke(tmp_path, capsys, args, summary=False, output=False)
    assert rc == 2
    assert "PRIVATE_ID_0" in err and "not in catalog" in err
    assert "Traceback" not in err


def test_normal_mode_duplicate_skill_keeps_detail(tmp_path, capsys):
    args, _ = _setup(tmp_path, json.dumps({"notes": "x"}), skills=_skills(tmp_path, dup=True))
    rc, out, err, file_text, exists = _invoke(tmp_path, capsys, args, summary=False, output=False)
    assert rc == 2
    assert "UNTRUSTED_KEY" in err and "duplicate skill name" in err


def test_summary_success_contract_unchanged(tmp_path, capsys):
    # A valid edit still confirms in summary mode with metadata but no row tables.
    args, ds = _setup(tmp_path, json.dumps({"notes": CAND.get("notes").description}))
    rc, out, err, file_text, exists = _invoke(tmp_path, capsys, args, summary=True, output=True)
    assert rc == 0
    _assert_clean(out, err, file_text)
    j = json.loads(out)
    assert j["confirmatory"] and j["per_query"] == [] and j["categories"] == {}
    assert j["evidence"]["model"]["original"] == "public-script"  # disclosed metadata
    assert out == file_text