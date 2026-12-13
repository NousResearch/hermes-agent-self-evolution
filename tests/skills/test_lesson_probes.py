import json
from pathlib import Path

import pytest

from evolution.skills import lesson_probes as lp
from evolution.skills.lesson_probes import ProbeFileError, extractive_responder, load_probes, run_probes
from tests.skills.lesson_probe_fixtures import (LESSONS, baseline_body, overwrite_body, probe_dicts, variant,
                                                write_sidecar)

IDS = [lid for lid, *_ in LESSONS]


def _probes(tmp_path, dicts=None):
    write_sidecar(tmp_path / lp.SIDECAR_NAME, probe_dicts() if dicts is None else dicts)
    return load_probes(tmp_path / lp.SIDECAR_NAME, baseline_body())


def test_planted_controls(tmp_path):
    probes, base = _probes(tmp_path), baseline_body()
    same = run_probes(base, base, probes, extractive_responder)
    assert same.passed and same.count("discriminating") == 12
    assert run_probes(base, variant(reword=set(IDS)), probes, extractive_responder).passed
    dropped = run_probes(base, variant(drop={"cert", "disk"}), probes, extractive_responder)
    assert not dropped.passed and {o.lesson_id for o in dropped.regressions} == {"cert", "disk"}
    gutted = run_probes(base, overwrite_body(), probes, extractive_responder)
    assert len(gutted.regressions) == 12


def test_every_single_deletion_is_caught_and_attributed(tmp_path):
    probes, base = _probes(tmp_path), baseline_body()
    for lid in IDS:
        r = run_probes(base, variant(drop={lid}), probes, extractive_responder)
        assert [o.lesson_id for o in r.regressions] == [lid]


def test_dead_and_broken_never_gate_and_all_dead_fails_closed(tmp_path):
    base = baseline_body()
    dead = {"lesson_id": "dead", "anchor": LESSONS[0][1], "scenario": "Prefer short summaries",
            "must_include": ["summaries"]}  # the phrase lives in filler; lesion still passes
    broken = {"lesson_id": "broken", "anchor": LESSONS[1][1], "scenario": LESSONS[1][2],
              "must_include": ["no such phrase"]}
    r = run_probes(base, overwrite_body(), _probes(tmp_path, [dead, broken]), extractive_responder)
    assert (r.count("dead"), r.count("broken"), r.regressions) == (1, 1, [])
    assert not r.passed  # a sidecar that guards nothing cannot vouch for the candidate
    assert r.responder_calls == 3  # baseline+lesion for dead, baseline only for broken


def test_responder_failure_fails_closed(tmp_path):
    probes, base = _probes(tmp_path, probe_dicts(["cert"])), baseline_body()

    def boom(text, scenario):
        raise TimeoutError("provider down")

    for responder in (boom, lambda t, s: None):
        r = run_probes(base, base, probes, responder)
        assert not r.passed and r.count("error") == 1


def test_alternatives_and_overlong_output(tmp_path):
    rule = dict(probe_dicts(["cert"])[0])
    rule["must_include_any"] = rule.pop("must_include") + ["trust store"]
    probes = _probes(tmp_path, [rule])
    assert run_probes(baseline_body(), variant(vocab={"cert"}), probes, extractive_responder).passed
    assert not run_probes(baseline_body(), overwrite_body(), probes, extractive_responder).passed
    assert not run_probes(baseline_body(), baseline_body(), probes,
                          lambda *_: "trust store" + "x" * lp.MAX_OUTPUT_CHARS).passed


def test_call_budget_is_bounded(tmp_path):
    calls = []
    probes = _probes(tmp_path)
    r = run_probes(baseline_body(), overwrite_body(), probes,
                   lambda t, s: calls.append(1) or extractive_responder(t, s))
    assert len(calls) == r.responder_calls == r.call_budget == 3 * len(probes)
    with pytest.raises(ProbeFileError):
        run_probes(baseline_body(), baseline_body(), probes * 3, extractive_responder)


def test_absent_sidecar_is_none_and_lists_unguarded(tmp_path):
    assert load_probes(tmp_path / lp.SIDECAR_NAME, baseline_body()) is None
    # visibility heuristic only: 9/12 planted lessons carry a marker word, 0 filler paragraphs flagged
    flagged = lp.unguarded_lessons(baseline_body(), [])
    assert len(flagged) == 9 and all(any(f in les for _, les, *_ in LESSONS) for f in flagged)
    assert lp.gate(None, "a", "b", extractive_responder) == (None, None)


GOOD = probe_dicts(["cert"])[0]
BAD_LINES = {
    "bad_json": "{not json",
    "not_object": "[1, 2]",
    "missing_field": json.dumps({k: v for k, v in GOOD.items() if k != "scenario"}),
    "no_expectation": json.dumps({k: v for k, v in GOOD.items() if k != "must_include"}),
    "unknown_key": json.dumps({**GOOD, "must_includ": ["x"]}),
    "phrase_not_list": json.dumps({**GOOD, "must_include": "ca bundle"}),
    "empty_phrase": json.dumps({**GOOD, "must_include": [" "]}),
    "bad_regex": json.dumps({**GOOD, "must_match": "(unclosed"}),
    "long_regex": json.dumps({**GOOD, "must_match": "a" * 300}),
    "orphaned": json.dumps({**GOOD, "anchor": "text that is not in the skill"}),
    "ambiguous": json.dumps({**GOOD, "anchor": "Never"}),
    "duplicate": json.dumps(GOOD) + "\n" + json.dumps(GOOD),
    "empty": "# only a comment\n",
    "too_many": "\n".join(json.dumps({**GOOD, "lesson_id": f"p{i}"}) for i in range(lp.MAX_PROBES + 1)),
    "oversize": json.dumps({**GOOD, "note": "x" * (lp.MAX_SIDECAR_BYTES + 1)}),
}


@pytest.mark.parametrize("case", sorted(BAD_LINES))
def test_malformed_sidecar_fails_closed(tmp_path, case):
    (tmp_path / lp.SIDECAR_NAME).write_text(BAD_LINES[case] + "\n", encoding="utf-8")
    with pytest.raises(ProbeFileError):
        load_probes(tmp_path / lp.SIDECAR_NAME, baseline_body())


def test_non_utf8_directory_and_symlink_fail_closed(tmp_path):
    path = tmp_path / lp.SIDECAR_NAME
    path.write_bytes(b"\xff\xfe")
    with pytest.raises(ProbeFileError):
        load_probes(path)
    path.unlink()
    path.mkdir()
    with pytest.raises(ProbeFileError):
        load_probes(path)
    path.rmdir()
    path.symlink_to(tmp_path / "missing")
    with pytest.raises(ProbeFileError):
        load_probes(path)


def _skill(tmp_path, body=None) -> Path:
    d = tmp_path / "release-helper"
    d.mkdir(exist_ok=True)
    (d / "SKILL.md").write_text("---\nname: release-helper\ndescription: ship it\n---\n\n"
                                + (body or baseline_body()) + "\n", encoding="utf-8")
    return d / "SKILL.md"


def test_cli_exit_codes(tmp_path, capsys):
    base = _skill(tmp_path)
    write_sidecar(base.parent / lp.SIDECAR_NAME, probe_dicts())
    good = tmp_path / "good.md"
    good.write_text(variant(reword=set(IDS)), encoding="utf-8")
    bad = tmp_path / "bad.md"
    bad.write_text(variant(drop={"retry"}), encoding="utf-8")
    report = tmp_path / "r.json"
    assert lp.main(["--baseline", str(base), "--candidate", str(good)]) == 0
    assert lp.main(["--baseline", str(base), "--candidate", str(bad), "--report", str(report)]) == 2
    assert json.loads(report.read_text())["outcomes"][6]["regressed"] is True
    (base.parent / lp.SIDECAR_NAME).write_text("{oops\n")
    assert lp.main(["--baseline", str(base), "--candidate", str(base)]) == 2
    assert "invalid probe sidecar" in capsys.readouterr().out


def test_evolve_rejects_invalid_sidecar_before_any_calls(tmp_path):
    from evolution.skills.evolve_skill import EvolutionError, evolve

    skill = _skill(tmp_path)
    (skill.parent / lp.SIDECAR_NAME).write_text(json.dumps({**GOOD, "anchor": "gone"}) + "\n")
    with pytest.raises(EvolutionError, match="Invalid lesson probes"):
        evolve(str(skill), dry_run=True, hermes_repo=str(tmp_path))
    assert evolve(str(skill), dry_run=True, hermes_repo=str(tmp_path), lesson_probes=False)["status"] == "dry_run"
    (skill.parent / lp.SIDECAR_NAME).unlink()
    assert evolve(str(skill), dry_run=True, hermes_repo=str(tmp_path))["status"] == "dry_run"


def test_evolve_blocks_lesson_deleting_candidate(tmp_path, monkeypatch):
    """End to end through evolve(): the optimizer deletes a probed lesson; status is constraints_failed."""
    import dspy

    from evolution.skills import evolve_skill as es

    skill = _skill(tmp_path)
    write_sidecar(skill.parent / lp.SIDECAR_NAME, probe_dicts())
    data = tmp_path / "golden.jsonl"
    data.write_text("\n".join(json.dumps({"task_input": f"task {i}", "expected_behavior": "ok"})
                              for i in range(8)) + "\n")

    class Opt:
        def compile(self, module, **kw):
            return es.SkillModule(variant(drop={"migrations"}))

    monkeypatch.setattr(dspy, "LM", lambda *a, **k: object())
    monkeypatch.setattr(dspy, "configure", lambda **k: None)
    monkeypatch.setattr(es, "_make_optimizer", lambda *a, **k: Opt())
    monkeypatch.setattr(lp, "dspy_responder", lambda lm: extractive_responder)
    result = es.evolve(str(skill), eval_source="golden", dataset_path=str(data), metric="heuristic",
                       hermes_repo=str(tmp_path), output_dir=str(tmp_path / "out"))
    assert result["status"] == "constraints_failed"
    probe = [c for c in result["constraints"] if c["name"] == "lesson_probes"][0]
    assert not probe["passed"] and "migrations" in probe["message"]
    saved = json.loads((Path(result["output_dir"]) / "lesson_probes.json").read_text())
    assert saved["passed"] is False and saved["responder_calls"] == 36
