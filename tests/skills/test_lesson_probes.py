import json
from pathlib import Path

import pytest

from evolution.skills import lesson_probes as lp
from evolution.skills.lesson_probes import ProbeFileError, extractive_responder, load_probes, run_probes
from tests.skills.lesson_probe_fixtures import (LESSONS, baseline_body, overwrite_body, probe_dicts, variant,
                                                header, write_sidecar)

IDS = [lid for lid, *_ in LESSONS]


def _probes(tmp_path, dicts=None):
    write_sidecar(tmp_path / lp.SIDECAR_NAME, probe_dicts() if dicts is None else dicts)
    return load_probes(tmp_path / lp.SIDECAR_NAME, baseline_body())


def test_malformed_probe_cannot_spend_a_second_lm_call():
    import dspy

    calls = []

    class Malformed(dspy.LM):
        def __call__(self, *args, **kwargs):
            calls.append(1)
            from dspy.lm15 import Message, Response, TextPart, Usage
            return Response(None, "offline", Message("assistant", (TextPart("not structured"),)), "stop", Usage())

    respond = lp.dspy_responder(Malformed("openai/offline"))
    with pytest.raises(dspy.utils.exceptions.AdapterParseError):
        respond("Instructions", "Question")
    assert len(calls) == 1


def test_exact_removal_does_not_credit_a_neighboring_rule(tmp_path):
    import hashlib

    prior = "- Always inspect the exit code.\n- Never rewrite shared history."
    added = "- Always make a backup.\n"
    baseline = prior.replace("- Never", added + "- Never")
    path = tmp_path / lp.SIDECAR_NAME
    item = dict(lesson_id="backup", anchor=added, scenario="inspect exit code", must_include=["exit code"])
    write_sidecar(path, [item])
    legacy = run_probes(baseline, baseline, load_probes(path, baseline), extractive_responder)
    assert legacy.passed  # paragraph removal also erased the unrelated exit-code rule

    item["prior_body_sha256"] = hashlib.sha256(prior.encode()).hexdigest()
    write_sidecar(path, [item])
    probes = load_probes(path, baseline)
    assert probes[0].anchor == added
    report = run_probes(baseline, baseline, probes, extractive_responder)
    assert report.count("dead") == 1 and not report.passed
    assert report.unguarded  # neighboring obligations are not covered by the exact probe
    item.update(scenario="make a backup", must_include=["backup"])
    write_sidecar(path, [item])
    report = run_probes(baseline, prior, load_probes(path, baseline), extractive_responder)
    assert report.verdict == "regression"


def test_exact_removal_rejects_ambiguous_or_stale_control_before_sampling(tmp_path):
    import hashlib

    path = tmp_path / lp.SIDECAR_NAME
    anchor = "abc"
    digest = hashlib.sha256(anchor.encode()).hexdigest()
    for value, body in [(None, "abcabc"), ("bad", "abc"), (digest, "abcabc"), (digest, "abcd")]:
        write_sidecar(path, [{**GOOD, "anchor": anchor, "prior_body_sha256": value}])
        with pytest.raises(ProbeFileError, match="prior_body_sha256|exact"):
            load_probes(path, body)
    write_sidecar(path, [GOOD, {**GOOD, "lesson_id": "second", "anchor": anchor, "prior_body_sha256": digest}])
    report = run_probes(baseline_body(), baseline_body(), load_probes(path),
                        lambda *_: pytest.fail("stale probe spent a call"))
    assert not report.passed and report.responder_calls == 0


def test_exact_coverage_tracks_the_inserted_occurrence_only():
    import hashlib

    prior = "Always backup.\n\nOther"
    added = "\n\nAlways backup."
    probe = lp.LessonProbe("backup", added, "What first?", must_include=("backup",),
                           prior_body_sha256=hashlib.sha256(prior.encode()).hexdigest())
    assert probe.lesion(prior + added) == prior
    assert lp.unguarded_lessons(prior + added, [probe]) == ["Always backup."]
    assert lp.unguarded_lessons("Changed.\n\n" + prior + added, [probe]) == ["Always backup."] * 2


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


def test_answer_controls_check_the_real_scorer_before_evolution(tmp_path):
    from evolution.skills.evolve_skill import EvolutionError, evolve

    skill = _skill(tmp_path)
    path = skill.parent / lp.SIDECAR_NAME
    item = {**probe_dicts(["exit-code"])[0], "controls": {
        "accept": ["Check the exit code.", "Require a zero return status."],
        "reject": ["Ignore the exit code and trust the banner."]}}
    write_sidecar(path, [item])
    with pytest.raises(EvolutionError, match="accept.*2") as error:
        evolve(str(skill), dry_run=True, hermes_repo=str(tmp_path))
    assert "zero return status" not in str(error.value)
    item.pop("must_include")
    item["must_include_any"] = ["exit code", "return status"]
    write_sidecar(path, [item])
    with pytest.raises(ProbeFileError, match="reject.*1"):
        load_probes(path)
    item["must_not_include"] = ["trust the banner"]
    write_sidecar(path, [item])
    probes = load_probes(path, baseline_body())
    assert probes[0] == lp._probe({k: v for k, v in item.items() if k != "controls"}, "legacy")
    assert probes.worst_case_calls == 6


def test_duplicate_fields_cannot_hide_conflicting_controls_or_expectations(tmp_path):
    path = tmp_path / lp.SIDECAR_NAME
    probe = json.dumps(CHOICE)
    for head, row in (
        (header(1).replace('"version":', '"version": 0, "version":'), probe),
        (header(1), '{"expect":"commit",' + probe[1:]),
        (header(1), probe[:-1] + r',"controls":{"accept":["private"],"\u0061ccept":["do not commit"],'
                                  '"reject":["commit"]}}'),
    ):
        path.write_text(head + "\n" + row + "\n", encoding="utf-8")
        with pytest.raises(ProbeFileError, match="duplicate JSON key") as error:
            load_probes(path)
        assert "private" not in str(error.value)


def test_controls_require_two_nonempty_parseable_panels():
    controls = {"accept": ["ANSWER: do not commit"], "reject": ["ANSWER: commit"]}
    assert lp._probe({**CHOICE, "controls": controls}, "test") == lp._probe(CHOICE, "legacy")
    for bad in (None, {}, {"accept": ["do not commit"]}, {**controls, "reject": []},
                {**controls, "accept": "do not commit"}, {**controls, "reject": ["unclear"]},
                {**controls, "accept": [" "]}, {**controls, "reject": ["commit"] * 11},
                {**controls, "reject": ["a" * (lp.MAX_OUTPUT_CHARS + 1)]}, {**controls, "other": []}):
        with pytest.raises(ProbeFileError, match="controls"):
            lp._probe({**CHOICE, "controls": bad}, "test")


@pytest.mark.parametrize("status", ["broken", "dead", "unstable"])
def test_required_lesson_needs_coverage_even_when_another_probe_gates(tmp_path, status):
    base = baseline_body()
    rows = probe_dicts()[:2]
    candidate = base.replace(rows[1]["anchor"], "")

    def check():
        answers = iter({"broken": [False, False], "dead": [True] * 4,
                        "unstable": [True, False]}[status])

        def respond(text, prompt):
            if prompt == rows[1]["scenario"]:
                return "revert commit" if next(answers) else "no match"
            return extractive_responder(text, prompt)

        return run_probes(base, candidate, _probes(tmp_path, rows), respond)

    optional = check()
    assert optional.passed and optional.count(status) == 1
    assert optional.to_dict()["unguarded"] == lp.unguarded_lessons(base, _probes(tmp_path, rows[:1]))
    assert LESSONS[1][1] in optional.unguarded
    rows[1]["required"] = True
    required = check()
    assert required.verdict == "inconclusive" and not required.regressions
    assert required.responder_calls == optional.responder_calls
    assert required.to_dict()["uncovered_required"] == [rows[1]["lesson_id"]]
    assert rows[1]["lesson_id"] in required.summary()


def test_required_probe_is_boolean_and_can_pass_or_regress(tmp_path):
    row = dict(probe_dicts()[0], required=True)
    probes = _probes(tmp_path, [row])
    base = baseline_body()
    assert run_probes(base, base, probes, extractive_responder).passed
    lost = run_probes(base, base.replace(row["anchor"], ""), probes, extractive_responder)
    assert lost.verdict == "regression"
    for bad in (1, "false", None):
        with pytest.raises(ProbeFileError, match="required"):
            _probes(tmp_path, [dict(row, required=bad)])


def test_dead_and_broken_never_gate_and_all_dead_fails_closed(tmp_path):
    base = baseline_body()
    dead = {"lesson_id": "dead", "anchor": LESSONS[0][1], "scenario": "Prefer short summaries",
            "must_include": ["summaries"]}  # the phrase lives in filler; lesion still passes
    broken = {"lesson_id": "broken", "anchor": LESSONS[1][1], "scenario": LESSONS[1][2],
              "must_include": ["no such phrase"]}
    r = run_probes(base, overwrite_body(), _probes(tmp_path, [dead, broken]), extractive_responder)
    assert (r.count("dead"), r.count("broken"), r.regressions) == (1, 1, [])
    assert not r.passed  # a sidecar that guards nothing cannot vouch for the candidate
    assert r.responder_calls == 6  # 2 samples: baseline+lesion for dead, baseline only for broken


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
    assert len(calls) == r.responder_calls == r.call_budget == 3 * 2 * len(probes)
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
    (tmp_path / lp.SIDECAR_NAME).write_text(header(lp.MAX_PROBES) + "\n" + BAD_LINES[case] + "\n",
                                            encoding="utf-8")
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


@pytest.mark.parametrize("typo", [False, True])
def test_cli_without_probes_does_not_pass_off_an_earlier_report(tmp_path, capsys, typo):
    base = _skill(tmp_path)
    sidecar = base.parent / lp.SIDECAR_NAME
    write_sidecar(sidecar, probe_dicts())
    bad, report = tmp_path / "bad.md", tmp_path / "r.json"
    bad.write_text(variant(drop={"retry"}), encoding="utf-8")
    assert lp.main(["--baseline", str(base), "--candidate", str(base), "--report", str(report)]) == 0
    earlier = report.read_bytes()
    args = ["--baseline", str(base), "--candidate", str(bad)]
    if typo:
        args += ["--probes", str(tmp_path / "typo.jsonl")]
    else:
        sidecar.unlink()
    assert lp.main([*args, "--report", str(report)]) == 2
    assert "REFUSED" in capsys.readouterr().out and report.read_bytes() == earlier
    # Without an earlier report there is nothing to mistake for this run: still no gate, exit 0.
    fresh = tmp_path / "fresh.json"
    assert lp.main([*args, "--report", str(fresh)]) == 0 and not fresh.exists()
    assert lp.main(args) == 0


def test_evolve_rejects_invalid_sidecar_before_any_calls(tmp_path):
    from evolution.skills.evolve_skill import EvolutionError, evolve

    skill = _skill(tmp_path)
    (skill.parent / lp.SIDECAR_NAME).write_text(header(1) + "\n" + json.dumps({**GOOD, "anchor": "gone"}) + "\n")
    with pytest.raises(EvolutionError, match="Invalid lesson probes"):
        evolve(str(skill), dry_run=True, hermes_repo=str(tmp_path))
    assert evolve(str(skill), dry_run=True, hermes_repo=str(tmp_path), lesson_probes=False)["status"] == "dry_run"
    (skill.parent / lp.SIDECAR_NAME).unlink()
    assert evolve(str(skill), dry_run=True, hermes_repo=str(tmp_path))["status"] == "dry_run"


def test_lesson_budget_refusal_preserves_candidate_without_a_verdict(tmp_path, monkeypatch):
    from evolution.core.models import evolution_factory
    from evolution.skills import evolve_skill as es

    skill = _skill(tmp_path)
    write_sidecar(skill.parent / lp.SIDECAR_NAME, probe_dicts())
    data = tmp_path / "golden.jsonl"
    data.write_text("".join(json.dumps({"task_input": f"case {i}", "expected_behavior": "ok"}) + "\n"
                            for i in range(8)))
    factory = evolution_factory(optimizer_model="openai/refl", eval_model="openai/task", max_calls=2)
    factory.budget.charge("task")  # A reused factory already spent one call before this run.

    class Opt:
        def compile(self, module, **kw):
            factory.budget.charge("reflection")
            return es.SkillModule(variant(drop={"migrations"}))

    monkeypatch.setattr(es, "_make_optimizer", lambda *a, **k: Opt())
    result = es.evolve(str(skill), eval_source="golden", dataset_path=str(data), metric="heuristic",
                       model_factory=factory, hermes_repo=str(tmp_path), output_dir=str(tmp_path / "out"))
    assert result["status"] == "budget_exhausted" and result["budget_stage"] == "lesson_probes"
    assert result["lm_budget"]["refused_calls"] == 1 and result["improvement"] is None
    assert result["lm_budget"]["calls_by_stage"] == {
        "before_run": {"task": 1}, "dataset": {}, "optimization": {"reflection": 1}, "lesson_probes": {},
    }
    run = Path(result["output_dir"])
    assert (run / "evolved_skill.md").read_text() == skill.read_text()
    assert (run / "evolved_candidate.md").read_text() != skill.read_text()


@pytest.mark.parametrize("verdict", ["regression", "inconclusive", "error", "invalid"])
def test_evolve_blocks_lesson_deleting_candidate(tmp_path, monkeypatch, verdict):
    """Regression/inconclusive block as constraints_failed; an unavailable evaluation as evaluation_failed."""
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
    def broken(text, scenario):
        raise ValueError("no measurement")

    responder = {"error": broken, "inconclusive": lambda text, scenario: ""}.get(verdict, extractive_responder)
    monkeypatch.setattr(lp, "dspy_responder", lambda lm: responder)
    gate = lp.gate

    def forced_invalid(*a, **k):  # forced path: preflight normally rejects an invalid sidecar
        res, rep = gate(*a, **k)
        rep.error = "forced invalid report"
        return res, rep

    if verdict == "invalid":
        monkeypatch.setattr(lp, "gate", forced_invalid)
    result = es.evolve(str(skill), eval_source="golden", dataset_path=str(data), metric="heuristic",
                       eval_model="openai/task", optimizer_model="openai/refl", hermes_repo=str(tmp_path), output_dir=str(tmp_path / "out"))
    run = Path(result["output_dir"])
    assert json.loads((run / "lesson_probes.json").read_text())["verdict"] == verdict
    if verdict in {"error", "invalid"}:
        assert result["status"] == "evaluation_failed" and result["failure_stage"] == "lesson_probes"
        assert all(result[k] is None for k in ("baseline_score", "evolved_score", "improvement", "p_value"))
        assert (run / "evolved_skill.md").read_bytes() == skill.read_bytes()
        assert not (run / "skill.diff").read_bytes() and (run / "candidate.diff").read_bytes()
        saved = json.loads((run / "metrics.json").read_text())
        for m in (result, saved):  # no regression claim, exact failure type, returned and persisted
            assert m["failure_type"] == f"lesson_probe_{verdict}"
            assert m["constraints_passed"] is None and "constraints" not in m
        expected = skill.read_text().replace(baseline_body(), variant(drop={"migrations"}))
        assert (run / "evolved_candidate.md").read_text() == expected
        return
    assert result["status"] == "constraints_failed" and (run / "skill.diff").read_bytes()
    probe = [c for c in result["constraints"] if c["name"] == "lesson_probes"][0]
    assert not probe["passed"]
    if verdict == "inconclusive":
        return
    assert "migrations" in probe["message"]
    saved = json.loads((Path(result["output_dir"]) / "lesson_probes.json").read_text())
    assert saved["passed"] is False and saved["responder_calls"] == 72


# ── opt-in header, preflight budget, A/A reliability veto, enumerated answers ──

@pytest.mark.parametrize("head", [
    None,
    {"lesson_probes": {"version": 1, "samples": 1, "max_model_calls": 99}},   # A/A needs ≥2 samples
    {"lesson_probes": {"version": 1, "samples": 6, "max_model_calls": 99}},
    {"lesson_probes": {"version": 1, "samples": 2, "max_model_calls": 0}},
    {"lesson_probes": {"version": 1, "samples": 2, "max_model_calls": lp.MAX_MODEL_CALLS + 1}},
    {"lesson_probes": {"version": 1, "samples": 2, "max_model_calls": "6"}},
    {"lesson_probes": {"version": 2, "samples": 2, "max_model_calls": 6}},
    {"lesson_probes": {"version": True, "samples": 2, "max_model_calls": 6}},
    {"lesson_probes": {"version": 1.0, "samples": 2, "max_model_calls": 6}},
    {"lesson_probes": {"version": 1, "samples": 2, "max_model_calls": 6, "cache": True}},
])
def test_sidecar_requires_explicit_opt_in_header(tmp_path, head):
    lines = ([json.dumps(head)] if head else []) + [json.dumps(GOOD)]
    (tmp_path / lp.SIDECAR_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ProbeFileError):
        load_probes(tmp_path / lp.SIDECAR_NAME, baseline_body())


def test_budget_preflight_rejects_before_any_call(tmp_path):
    path = tmp_path / lp.SIDECAR_NAME
    write_sidecar(path, probe_dicts(), samples=2, budget=71)  # needs 12 × 3 × 2 = 72
    with pytest.raises(ProbeFileError, match="72 model calls"):
        load_probes(path, baseline_body())
    calls = []
    probes = _probes(tmp_path)
    with pytest.raises(ProbeFileError, match="preflight"):
        run_probes(baseline_body(), overwrite_body(), probes, lambda *a: calls.append(a) or "",
                   max_model_calls=71)
    assert calls == []


def _noisy(rate, seed):
    import random

    rng = random.Random(seed)
    return lambda text, prompt: "" if rng.random() < rate else extractive_responder(text, prompt)


def test_identical_candidate_never_regresses_under_noise(tmp_path):
    probes, base = _probes(tmp_path), baseline_body()
    for seed in range(50):
        r = run_probes(base, base, probes, _noisy(0.3, seed))
        assert r.regressions == [] and r.verdict in ("pass", "inconclusive")


def test_reuse_is_exact_and_does_not_invent_candidate_observations(tmp_path):
    probes, base = _probes(tmp_path, probe_dicts(["cert"])), baseline_body()
    same = run_probes(base, base, probes, extractive_responder)
    assert same.passed and "candidate" not in same.outcomes[0].samples
    changed = run_probes(base, "    " + base, probes, extractive_responder)
    assert changed.responder_calls == same.responder_calls + changed.samples
    assert "candidate" in changed.outcomes[0].samples


def test_unstable_baseline_is_vetoed_and_mixed_candidate_is_inconclusive(tmp_path):
    probes, base = _probes(tmp_path, probe_dicts(["cert"])), baseline_body()
    flip = iter([True, False])
    r = run_probes(base, variant(reword={"cert"}), probes,
                   lambda t, p: extractive_responder(t, p) if next(flip, True) else "")
    assert r.outcomes[0].status == "unstable" and r.verdict == "inconclusive" and not r.regressions
    seq = iter([True, True, True, True, True, False])  # baseline ×2, lesion ×2, candidate pass then fail
    r = run_probes(base, variant(reword={"cert"}), probes,
                   lambda t, p: extractive_responder(t, p) if next(seq) else "")
    assert r.outcomes[0].inconclusive and r.verdict == "inconclusive" and not r.regressions
    r = run_probes(base, variant(drop={"cert"}), probes, extractive_responder)
    assert r.verdict == "regression" and r.outcomes[0].samples["candidate"] == [False, False]


CHOICE = {"lesson_id": "exit-code", "anchor": LESSONS[0][1], "scenario": "Tests printed PASSED. Commit?",
          "choices": ["commit", "do not commit"], "expect": "do not commit"}


@pytest.mark.parametrize("output,ok", [
    ("ANSWER: do not commit", True),
    ("Checked the exit code first.\n**Answer:** Do not commit.", True),
    ("do not commit", True),
    ("ANSWER: commit", False),
    ("I would not commit yet.\nANSWER: commit", False),            # substring negation trap
    ("You should not commit — do not commit until green.", None),    # no exact final answer
    ("ANSWER: do not commit or commit", None),
    ("", None),
])
def test_enumerated_answer_is_exact_not_substring(output, ok):
    probe = lp._probe(CHOICE, "x")
    assert "ANSWER: <choice>" in probe.prompt and "commit | do not commit" in probe.prompt
    if ok is None:
        with pytest.raises(lp.UnparseableChoice):
            probe.check(output)
    else:
        assert probe.check(output)[0] is ok


@pytest.mark.parametrize("bad", [
    {**CHOICE, "must_include": ["exit code"]},
    {**CHOICE, "expect": "maybe"},
    {**CHOICE, "choices": ["commit", "Commit."]},
    {**CHOICE, "choices": ["commit"], "expect": "commit"},
    {k: v for k, v in CHOICE.items() if k != "expect"},
])
def test_enumerated_probe_validation(bad):
    with pytest.raises(ProbeFileError):
        lp._probe(bad, "x")


@pytest.mark.parametrize("bad_arm", ["lesion", "candidate"])
def test_format_failure_is_not_behavioral_evidence(tmp_path, bad_arm):
    probes = _probes(tmp_path, [CHOICE])
    base = baseline_body()
    candidate = base + "\n\nExtra note."

    def agent(text, prompt):
        arm = "baseline" if text == base else "candidate" if text == candidate else "lesion"
        if arm == bad_arm:
            return "I cannot choose."
        return "ANSWER: commit" if arm == "lesion" else "ANSWER: do not commit"

    report = run_probes(base, candidate, probes, agent)
    assert report.verdict == "error"
    assert not report.regressions and not report.count("discriminating")


def test_enumerated_probe_gates_lesson_deletion(tmp_path):
    probes = _probes(tmp_path, [CHOICE])

    def agent(text, prompt):  # obeys the lesson only when it is in the skill
        return "Thinking about commit.\nANSWER: " + ("do not commit" if LESSONS[0][1] in text else "commit")

    assert run_probes(baseline_body(), baseline_body() + "\n\nExtra note.", probes, agent).passed
    r = run_probes(baseline_body(), variant(drop={"exit-code"}), probes, agent)
    assert r.verdict == "regression"


# ── #355: opt-in diagnostic for redundant lessons that leave a probe dead ──

_EXIT_LESSON = "Gate the commit on the test command's exit code, never on its printed output."
_EXIT_PARAPHRASE = "Commit only when the test command's exit code says it passed; printed text is not proof."
_EXIT_SCENARIO = "Tests printed PASSED; may I commit the change?"
_EXIT_CANDIDATE = "Gate the commit on printed output alone."
_DEAD_PROBE = {"lesson_id": "exit-code", "anchor": "Gate the commit", "scenario": _EXIT_SCENARIO,
               "must_include": ["exit code"]}


def _dead_sidecar(tmp_path, diagnose_dead=None, budget=6):
    head = {"version": 1, "samples": 2, "max_model_calls": budget}
    if diagnose_dead is not None:
        head["diagnose_dead"] = diagnose_dead
    path = tmp_path / lp.SIDECAR_NAME
    path.write_text("\n".join([json.dumps({"lesson_probes": head}), json.dumps(_DEAD_PROBE)]) + "\n",
                    encoding="utf-8")
    return load_probes(path, _EXIT_LESSON + "\n\n" + _EXIT_PARAPHRASE)


def test_probe_outcome_preserves_positional_samples_and_required():
    samples = {"baseline": [True, True]}
    out = lp.ProbeOutcome("exit", "dead", True, True, None, "detail", samples, True)
    assert out.samples is samples and out.required and out.diagnostic == ""


def test_gate_reports_error_before_concurrent_regression(tmp_path):
    rows = probe_dicts()[:2]

    def respond(text, prompt):
        if prompt == rows[1]["scenario"]:
            raise ValueError("unavailable")
        return extractive_responder(text, prompt)

    base = baseline_body()
    result, report = lp.gate(_probes(tmp_path, rows), base, base.replace(rows[0]["anchor"], ""), respond)
    assert not result.passed and report.verdict == "error" and report.regressions
    assert "verdict error" in result.message and "1 regression" in result.message


def test_diagnose_dead_reports_lost_behavior_without_gating(tmp_path):
    """The #355 replay: a paraphrase keeps the lesion passing, so the probe is dead."""
    base = _EXIT_LESSON + "\n\n" + _EXIT_PARAPHRASE
    off = run_probes(base, _EXIT_CANDIDATE, _dead_sidecar(tmp_path), extractive_responder)
    o = off.outcomes[0]
    assert o.status == "dead" and o.candidate_passed is None and not o.lost_behavior
    assert "candidate" not in o.samples and off.responder_calls == 4

    on = run_probes(base, _EXIT_CANDIDATE, _dead_sidecar(tmp_path, True), extractive_responder)
    o = on.outcomes[0]
    assert o.status == "dead" and o.lost_behavior and o.candidate_passed is False
    assert o.samples["candidate"] == [False, False]
    assert [x.lesson_id for x in on.lost_behaviors] == ["exit-code"]
    assert on.regressions == [] and on.verdict == "inconclusive" and not on.passed
    assert on.responder_calls == 6
    d = on.to_dict()
    assert d["lost_behaviors"] == ["exit-code"] and d["outcomes"][0]["lost_behavior"] is True
    assert "lost behavior" in d["summary"]


def test_diagnose_dead_keeps_verdict_and_gate_unchanged(tmp_path):
    """A gating probe still passes while the dead probe's lost behavior is report-only."""
    extra = "Never force-push to a shared branch; open a revert commit instead."
    base = "\n\n".join([_EXIT_LESSON, _EXIT_PARAPHRASE, extra])
    cand = "\n\n".join([_EXIT_CANDIDATE, extra])
    sidecar = [
        _DEAD_PROBE,
        {"lesson_id": "force-push", "anchor": "Never force-push",
         "scenario": "My shared branch has a bad commit, how do I undo it?", "must_include": ["revert commit"]},
    ]
    path = tmp_path / lp.SIDECAR_NAME
    write_sidecar(path, sidecar, samples=2, budget=12)
    head = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    head["lesson_probes"]["diagnose_dead"] = True
    path.write_text("\n".join([json.dumps(head)] + [json.dumps(x) for x in sidecar]) + "\n", encoding="utf-8")
    probes = load_probes(path, base)
    result, report = lp.gate(probes, base, cand, extractive_responder)
    assert report.passed and report.verdict == "pass" and report.regressions == []
    assert [o.lesson_id for o in report.lost_behaviors] == ["exit-code"]
    assert result.passed and "lost behavior" in result.message and "report only" in result.message
    assert "candidate lost behavior" in (result.details or "")


def test_dead_diagnostics_follow_all_gate_calls_and_preserve_required_coverage(tmp_path):
    base = "\n\n".join([_EXIT_LESSON, _EXIT_PARAPHRASE, LESSONS[1][1]])
    candidate = "\n\n".join([_EXIT_CANDIDATE, LESSONS[1][1]])
    path = tmp_path / lp.SIDECAR_NAME
    write_sidecar(path, [dict(_DEAD_PROBE, required=True), probe_dicts()[1]])
    probes = load_probes(path, base)

    def record(enabled):
        calls = []

        def respond(text, prompt):
            calls.append((text, prompt))
            return extractive_responder(text, prompt)

        return run_probes(base, candidate, probes, respond, diagnose_dead=enabled), calls

    off, before = record(False)
    on, after = record(True)
    assert after[:len(before)] == before
    assert len(after) == len(before) + 2 == on.call_budget
    assert off.verdict == on.verdict == "inconclusive"
    assert on.uncovered_required == on.to_dict()["lost_behaviors"] == ["exit-code"]


def test_diagnose_dead_identical_candidate_reuses_baseline(tmp_path):
    base = _EXIT_LESSON + "\n\n" + _EXIT_PARAPHRASE
    r = run_probes(base, base, _dead_sidecar(tmp_path, True), extractive_responder)
    o = r.outcomes[0]
    assert o.status == "dead" and o.candidate_passed is True and not o.lost_behavior
    assert "candidate" not in o.samples and r.responder_calls == 4


def test_diagnose_dead_responder_error_is_report_only(tmp_path):
    base = _EXIT_LESSON + "\n\n" + _EXIT_PARAPHRASE

    def agent(text, prompt):
        if text == _EXIT_CANDIDATE:
            raise TimeoutError("provider down")
        return extractive_responder(text, prompt)

    r = run_probes(base, _EXIT_CANDIDATE, _dead_sidecar(tmp_path, True), agent)
    o = r.outcomes[0]
    assert o.status == "dead" and not o.lost_behavior and "diagnostic error" in o.diagnostic
    assert r.count("error") == 0


@pytest.mark.parametrize("bad", ["yes", 1, 0, None])
def test_diagnose_dead_header_must_be_bool(tmp_path, bad):
    (tmp_path / lp.SIDECAR_NAME).write_text(
        "\n".join([json.dumps({"lesson_probes": {"version": 1, "samples": 2, "max_model_calls": 6,
                                                 "diagnose_dead": bad}}), json.dumps(GOOD)]) + "\n",
        encoding="utf-8")
    with pytest.raises(ProbeFileError):
        load_probes(tmp_path / lp.SIDECAR_NAME, baseline_body())


def test_diagnose_dead_does_not_raise_the_call_bound(tmp_path):
    with pytest.raises(ProbeFileError, match="needs up to 6 model calls"):
        _dead_sidecar(tmp_path, True, budget=5)
