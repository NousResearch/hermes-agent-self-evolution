"""Regression tests for the independent review blockers (NO-GO items 1-3).

Each test asserts the *fixed* behavior: identical catalogs are refused, summary
mode never leaks per-row sentinels on success or failure paths, and malformed ID
types are binding errors (exit 2) rather than unhashable TypeErrors (exit 1).
"""

import json
from pathlib import Path

import pytest

from evolution.routing import (
    Decision, LexicalSelector, RoutingDataset, RoutingExample, SkillCatalog, SkillEntry,
    audit_transfer, trace_plan,
)
from evolution.routing.cli import main
from evolution.routing.transfer import TraceBindingError, read_rows

CAT = SkillCatalog((
    SkillEntry("notes", "capture meeting minutes and action items", "productivity"),
    SkillEntry("tasks", "track todo checklist deadlines", "productivity"),
    SkillEntry("weather", "forecast rain temperature climate", "science"),
))
CAND = CAT.with_descriptions({"notes": "capture meeting minutes action items standup"})
MODEL = "unit-model"
SENTINELS = ("ID_SNT", "QUERY_SNT", "RAW_SNT", "CAT_SNT")


def _assert_clean(text):
    for s in SENTINELS:
        assert s not in text, f"sentinel {s!r} leaked into output"


def _sentinel_ds(n=4):
    return RoutingDataset([RoutingExample(f"ID_SNT{i}", "QUERY_SNT", None, kind="no_skill")
                           for i in range(n)])


def _traces(ds, cat, outputs, model=MODEL):
    return [dict(tpl, output=o, model=model) for (_, tpl), o in zip(trace_plan(ds, cat), outputs)]


def _live(query, catalog):
    return Decision(None, abstained=True)


def _fixture(tmp_path, ds, cat, cand, rows_a, rows_b):
    skills = tmp_path / "skills"
    for e in cat.entries:
        d = skills / e.category / e.name
        d.mkdir(parents=True, exist_ok=True)
        (d / "SKILL.md").write_text(f"---\nname: {e.name}\ndescription: {e.description}\n---\n# body\n",
                                    encoding="utf-8")
    data = tmp_path / "d.jsonl"
    ds.save(data)
    cf = tmp_path / "c.json"
    cf.write_text(json.dumps({e.name: e.description for e in cand.entries
                              if e.description != cat.get(e.name).description}), encoding="utf-8")
    pa, pb = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    pa.write_text("".join(json.dumps(r) + "\n" for r in rows_a), encoding="utf-8")
    pb.write_text("".join(json.dumps(r) + "\n" for r in rows_b), encoding="utf-8")
    return skills, data, cf, pa, pb


def _args(skills, data, cf, pa, pb, pin, extra=()):
    return ["transfer", "--skills-dir", str(skills), "--dataset", str(data), "--candidate", str(cf),
            "--pin", pin, "--threshold", "0", "--model-original", str(pa),
            "--model-candidate", str(pb), *extra]


# --------------------------------------------------------------------------- #
# Blocker 1: a single recording / no-op edit must not reach confirmation.
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("cand", [
    CAT,                                                  # same object
    CAT.with_descriptions({}),                            # empty rewrite
    CAT.with_descriptions({"notes": CAT.get("notes").description}),  # self-overwrite
])
def test_identical_catalog_refused_library(cand):
    ds = _sentinel_ds()
    rows = _traces(ds, CAT, ["NONE"] * 4)
    with pytest.raises(ValueError, match="identical"):
        audit_transfer(ds, CAT, cand, _live, rows, rows, pinned_digest=ds.digest())


def test_identical_catalog_refused_cli_empty_rewrite(tmp_path, capsys):
    ds = _sentinel_ds()
    rows = _traces(ds, CAT, ["NONE"] * 4)
    skills, data, _, pa, pb = _fixture(tmp_path, ds, CAT, CAT, rows, rows)
    cf = tmp_path / "empty.json"
    cf.write_text("{}", encoding="utf-8")
    assert main(_args(skills, data, cf, pa, pb, ds.digest())) == 2
    err = capsys.readouterr().err
    assert "identical" in err and "Traceback" not in err


def test_identical_catalog_refused_cli_self_overwrite(tmp_path, capsys):
    ds = _sentinel_ds()
    rows = _traces(ds, CAT, ["NONE"] * 4)
    skills, data, _, pa, pb = _fixture(tmp_path, ds, CAT, CAT, rows, rows)
    cf = tmp_path / "self.json"
    cf.write_text(json.dumps({"notes": CAT.get("notes").description}), encoding="utf-8")
    assert main(_args(skills, data, cf, pa, pb, ds.digest())) == 2
    assert "identical" in capsys.readouterr().err


def test_same_recording_two_files_identical_catalog_refused(tmp_path, capsys):
    # Both --model-* point at the same original recording and the edit is a no-op:
    # digest binding alone would accept it; the identical-catalog rule must refuse.
    ds = _sentinel_ds()
    rows = _traces(ds, CAT, ["NONE"] * 4)
    skills, data, _, pa, _ = _fixture(tmp_path, ds, CAT, CAT, rows, rows)
    cf = tmp_path / "empty.json"
    cf.write_text("{}", encoding="utf-8")
    assert main(_args(skills, data, cf, pa, pa, ds.digest())) == 2
    capsys.readouterr()


def test_different_catalogs_identical_selections_not_refused():
    # Distinct descriptions (distinct digests) that happen to select identically
    # must NOT be refused: the rule compares content digests, not answers or paths.
    ds = _sentinel_ds()
    a = _traces(ds, CAT, ["NONE"] * 4)
    b = _traces(ds, CAND, ["NONE"] * 4)
    assert CAT.digest() != CAND.digest()
    rep = audit_transfer(ds, CAT, CAND, _live, a, b, pinned_digest=ds.digest())
    assert rep.confirmatory and rep.status == "complete"


# --------------------------------------------------------------------------- #
# Blocker 3: malformed ID types are binding errors, not unhashable TypeErrors.
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("bad", [[], ["x"], {}, {"a": 1}, None, 123, 1.5, True, False, ""])
def test_bad_id_types_raise_binding_error(bad):
    ds = _sentinel_ds()
    a = _traces(ds, CAT, ["NONE"] * 4)
    b = _traces(ds, CAND, ["NONE"] * 4)
    b[0] = dict(b[0], id=bad)
    with pytest.raises(TraceBindingError) as ei:
        audit_transfer(ds, CAT, CAND, _live, a, b, pinned_digest=ds.digest())
    assert ei.value.code == "bad_id"


def test_missing_id_key_raises_binding_error():
    ds = _sentinel_ds()
    a = _traces(ds, CAT, ["NONE"] * 4)
    b = _traces(ds, CAND, ["NONE"] * 4)
    del b[0]["id"]
    with pytest.raises(TraceBindingError) as ei:
        audit_transfer(ds, CAT, CAND, _live, a, b, pinned_digest=ds.digest())
    assert ei.value.code == "missing_key"


def test_bad_id_cli_exit2_no_traceback(tmp_path, capsys):
    ds = _sentinel_ds()
    a = _traces(ds, CAT, ["NONE"] * 4)
    b = _traces(ds, CAND, ["NONE"] * 4)
    b[0] = dict(b[0], id=[])
    skills, data, cf, pa, pb = _fixture(tmp_path, ds, CAT, CAND, a, b)
    assert main(_args(skills, data, cf, pa, pb, ds.digest())) == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err and "error:" in err


def test_valid_id_pairing_and_missing_evidence_preserved():
    ds = _sentinel_ds()
    a = _traces(ds, CAT, ["NONE"] * 4)
    b = _traces(ds, CAND, ["NONE"] * 3)  # one row absent -> missing evidence
    rep = audit_transfer(ds, CAT, CAND, _live, a, b, pinned_digest=ds.digest())
    assert rep.status == "incomplete" and not rep.confirmatory
    assert rep.complete_n == 3 and rep.missing["model_candidate"] == ["ID_SNT3"]
    assert rep.category_counts["incomplete"] == 1


# --------------------------------------------------------------------------- #
# Blocker 2: --summary-only must not leak sentinels on success or failure paths.
# --------------------------------------------------------------------------- #

def test_summary_success_no_sentinels(tmp_path, capsys):
    ds = _sentinel_ds()
    a = _traces(ds, CAT, ["RAW_SNT"] * 4)
    b = _traces(ds, CAND, ["NONE"] * 4)
    skills, data, cf, pa, pb = _fixture(tmp_path, ds, CAT, CAND, a, b)
    out = tmp_path / "report.json"
    assert main(_args(skills, data, cf, pa, pb, ds.digest(), ["--summary-only", "--output", str(out)])) == 0
    cap = capsys.readouterr()
    _assert_clean(cap.out + cap.err)
    _assert_clean(out.read_text(encoding="utf-8"))
    j = json.loads(cap.out)
    assert j["per_query"] == [] and j["categories"] == {}


def test_summary_incomplete_no_sentinels(tmp_path, capsys):
    ds = _sentinel_ds()
    a = _traces(ds, CAT, ["NONE"] * 4)
    b = _traces(ds, CAND, ["NONE"] * 3)
    skills, data, cf, pa, pb = _fixture(tmp_path, ds, CAT, CAND, a, b)
    assert main(_args(skills, data, cf, pa, pb, ds.digest(), ["--summary-only"])) == 1
    cap = capsys.readouterr()
    _assert_clean(cap.out + cap.err)
    assert json.loads(cap.out)["status"] == "incomplete"


@pytest.mark.parametrize("mut,code", [
    (lambda b: b + [b[0]], "duplicate_id"),
    (lambda b: [dict(b[0], id="ID_SNT_EXTRA"), *b[1:]], "unknown_id"),
    (lambda b: [dict(b[0], output="  "), *b[1:]], "blank_output"),
    (lambda b: [dict(b[0], catalog="CAT_SNT"), *b[1:]], "wrong_catalog"),
    (lambda b: [dict(b[0], id=[]), *b[1:]], "bad_id"),
])
def test_summary_binding_errors_no_sentinels(tmp_path, capsys, mut, code):
    ds = _sentinel_ds()
    a = _traces(ds, CAT, ["NONE"] * 4)
    b = mut(_traces(ds, CAND, ["NONE"] * 4))
    skills, data, cf, pa, pb = _fixture(tmp_path, ds, CAT, CAND, a, b)
    out = tmp_path / "report.json"
    rc = main(_args(skills, data, cf, pa, pb, ds.digest(), ["--summary-only", "--output", str(out)]))
    assert rc == 2
    cap = capsys.readouterr()
    _assert_clean(cap.out + cap.err)
    assert "Traceback" not in cap.err
    # Useful redacted category retained: arm + reason code, no raw values.
    assert "model_candidate" in cap.err and code in cap.err
    assert not out.exists()  # binding errors refuse before emitting a report


def test_summary_dataset_integrity_no_sentinels(tmp_path, capsys):
    ds = RoutingDataset(_sentinel_ds().examples + [RoutingExample("ID_SNT0", "QUERY_SNT", None, kind="no_skill")])
    a = _traces(ds, CAT, ["NONE"] * 5)
    b = _traces(ds, CAND, ["NONE"] * 5)
    skills, data, cf, pa, pb = _fixture(tmp_path, ds, CAT, CAND, a, b)
    out = tmp_path / "report.json"
    assert main(_args(skills, data, cf, pa, pb, ds.digest(), ["--summary-only", "--output", str(out)])) == 2
    cap = capsys.readouterr()
    _assert_clean(cap.out + cap.err)
    _assert_clean(out.read_text(encoding="utf-8"))
    j = json.loads(cap.out)
    assert j["error"] == "dataset integrity failed" and j["error_count"] >= 1
    assert "errors" not in j  # raw error strings (with IDs) are dropped


def test_normal_mode_binding_error_still_reports_detail(tmp_path, capsys):
    # Without --summary-only the detailed diagnostic is preserved (IDs allowed).
    ds = _sentinel_ds()
    a = _traces(ds, CAT, ["NONE"] * 4)
    b = _traces(ds, CAND, ["NONE"] * 4)
    b = b + [b[0]]
    skills, data, cf, pa, pb = _fixture(tmp_path, ds, CAT, CAND, a, b)
    assert main(_args(skills, data, cf, pa, pb, ds.digest())) == 2
    err = capsys.readouterr().err
    assert "ID_SNT0" in err and "duplicate" in err