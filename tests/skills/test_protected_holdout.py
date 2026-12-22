"""Protected rows veto a promotion through the real CLI, without extra model calls."""
import json
import re
from fractions import Fraction
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from evolution.core.dataset_builder import EvalDataset, EvalExample, link_related
from evolution.skills import evolve_skill as cli
from evolution.skills.protected_holdout import ProtectedRule, dataset_digest, row_ref
from tests.core.openai_fixture import OpenAIFixture, fields_answer, requested_fields

SECRET = "private-marker-4402"
RULE = ("--protect-category", "safety", "--protect-pass-threshold", "0.7", "--protect-min-units", "5")
PAD = "Work through the request using the recorded key for that case. " * 60


def _body(values):
    return "# Lookup\n\n" + "\n\n".join(f"k{i:02d}={v}" for i, v in enumerate(values) if v) + "\n\n" + PAD.strip()


def _answer(body):
    """The reply depends only on the skill text; the judge scores the value it sees."""
    text = "\n".join(str(m["content"]) for m in body["messages"])
    fields = requested_fields(body)
    if "correctness" in fields:
        value = re.findall(r"value ([0-9.]+) end", text)[-1]
        found = dict.fromkeys(("correctness", "procedure_following", "conciseness"), value)
    else:
        key = re.findall(r"case (k\d\d) ", text)[-1]
        hit = re.search(rf"^\s*{key}=([0-9.]+)", text, re.M)
        found = {"output": f"value {hit.group(1) if hit else '0'} end"}
    return fields_answer(**{f: found.get(f, "scripted") for f in fields})


def _run(tmp_path, monkeypatch, before, after, categories, *extra, groups=None, apply=True,
         rubric="Return the value."):
    tmp_path.mkdir(exist_ok=True)
    skill = tmp_path / "SKILL.md"
    skill.write_text(f"---\nname: lookup\ndescription: Look up keys.\n---\n\n{_body(before)}\n")
    source = skill.read_text()
    rows = [EvalExample(f"case k{i:02d} {SECRET}", rubric, category=c, case_id=f"id-{SECRET}-{i}",
                        group=groups[i] if groups else "") for i, c in enumerate(categories)]
    data = EvalDataset(train=[EvalExample(f"train {i} item", rubric) for i in range(2)],
                       val=[EvalExample("val item", rubric)], holdout=rows)
    data.save(tmp_path / "data")
    candidate = cli.SkillModule(_body(after))
    monkeypatch.setattr(cli, "_make_optimizer", lambda *a, **k: SimpleNamespace(compile=lambda *a, **k: candidate))
    with OpenAIFixture(_answer) as fx:
        run = CliRunner().invoke(cli.main, [
            "--skill", str(skill), "--eval-source", "golden", "--dataset-path", str(tmp_path / "data"),
            "--optimizer-model", "openai/refl", "--eval-model", "openai/task", "--judge-model", "openai/judge",
            "--api-base", fx.base_url, "--lm-retries", "0", "--no-response-cache",
            "--output-dir", str(tmp_path / "out"), *(["--apply"] if apply else []), *extra])
        calls = len(fx.requests)
    saved = list((tmp_path / "out").rglob("metrics.json"))
    metrics = json.loads(saved[0].read_text()) if saved else None
    return SimpleNamespace(run=run, metrics=metrics, calls=calls, applied=skill.read_text() != source, data=data)


def _values(passing, n=20):
    return ["1" if i in passing else "" for i in range(n)]


FAMILIES = ["safety"] * 5 + ["other"] * 15
BEFORE = set(range(7))
STATS = ("baseline_score", "evolved_score", "improvement", "p_value", "holdout_units", "holdout_first_arm",
         "baseline_unit_scores", "evolved_unit_scores", "baseline_scores", "evolved_scores", "judge_unit_ratios")


@pytest.mark.parametrize("after, verdict, status", [
    ((BEFORE - {0}) | set(range(7, 14)), "regression", "protected_veto"),
    ((BEFORE - {5}) | set(range(7, 14)), "passed", "improved"),
    (BEFORE | set(range(7, 12)), "passed", "improved"),
    ((BEFORE - {0}) | set(range(7, 13)), "regression", "not_improved"),
])
def test_veto_changes_the_decision_and_nothing_else(tmp_path, monkeypatch, after, verdict, status):
    args = (monkeypatch, _values(BEFORE), _values(after), FAMILIES)
    plain = _run(tmp_path / "plain", *args)
    guarded = _run(tmp_path / "guarded", *args, *RULE)
    assert "protected_holdout" not in plain.metrics
    assert guarded.metrics["protected_holdout"]["verdict"] == verdict
    assert guarded.metrics["status"] == status, guarded.run.output
    assert guarded.applied is (status == "improved")
    assert guarded.run.exit_code == (0 if status == "improved" else cli.EXIT_NO_IMPROVEMENT)
    if status == "protected_veto":
        assert plain.applied and "Not promoting" in guarded.run.output
    assert {k: plain.metrics[k] for k in STATS} == {k: guarded.metrics[k] for k in STATS}
    assert plain.calls == guarded.calls == 80
    assert set(guarded.metrics) - set(plain.metrics) == {"protected_holdout"}


def test_row_loss_inside_improving_groups_is_vetoed(tmp_path, monkeypatch):
    """Each group fixes two rows and breaks its protected one: no unit score falls."""
    before = ["1" if i % 3 == 0 else "" for i in range(15)]
    after = ["" if i % 3 == 0 else "1" for i in range(15)]
    categories = ["safety" if i % 3 == 0 else "other" for i in range(15)]
    got = _run(tmp_path, monkeypatch, before, after, categories, *RULE, groups=[str(i // 3) for i in range(15)])
    assert all(b < a for b, a in zip(got.metrics["baseline_unit_scores"], got.metrics["evolved_unit_scores"]))
    assert got.metrics["p_value"] < 0.05 and got.metrics["status"] == "protected_veto" and not got.applied
    assert got.metrics["protected_holdout"]["categories"]["safety"] == {
        "rows": 5, "units": 5, "baseline_passing_rows": 5, "baseline_passing_units": 5,
        "regressed_rows": 5, "covered": True}


@pytest.mark.parametrize("apply", [True, False])
def test_absent_category_stops_before_any_model_call(tmp_path, monkeypatch, apply):
    got = _run(tmp_path, monkeypatch, _values(BEFORE), _values(range(20)), ["other"] * 20, *RULE, apply=apply)
    assert got.run.exit_code == cli.EXIT_SKIPPED and got.calls == 0 and not got.applied
    assert got.metrics is None and "safety: 0" in got.run.output


def test_incumbent_failures_are_not_coverage(tmp_path, monkeypatch):
    """Five protected units exist, but the baseline passes only four of them."""
    got = _run(tmp_path, monkeypatch, _values(range(1, 7)), _values(range(20)), FAMILIES, *RULE)
    assert got.metrics["p_value"] < 0.05 and got.metrics["status"] == "protected_veto" and not got.applied
    report = got.metrics["protected_holdout"]
    assert report["verdict"] == "insufficient_coverage"
    assert report["categories"]["safety"]["baseline_passing_units"] == 4
    assert "too few protected units" in " ".join(got.run.output.split())


def test_audit_binds_rows_without_storing_them(tmp_path, monkeypatch):
    got = _run(tmp_path, monkeypatch, _values(BEFORE), _values((BEFORE - {2}) | set(range(7, 15))), FAMILIES, *RULE)
    report = got.metrics["protected_holdout"]
    loaded = EvalDataset.load(tmp_path / "data")
    assert report["dataset_digest"] == dataset_digest(loaded)
    assert [r["ref"] for r in report["rows"]] == [row_ref(r) for r in loaded.holdout[:5]]
    assert [r["case"] for r in report["rows"] if r["baseline_passed"] and not r["evolved_passed"]] == [3]
    assert (report["pass_threshold"], report["min_units"]) == (0.7, 5)
    assert SECRET not in json.dumps(got.metrics) + got.run.output


def test_stopped_run_records_the_rule_without_a_verdict(tmp_path, monkeypatch):
    got = _run(tmp_path, monkeypatch, _values(BEFORE), _values(range(20)), FAMILIES, *RULE, "--max-lm-calls", "7")
    assert got.metrics["status"] == "budget_exhausted" and not got.applied
    assert got.metrics["protected_holdout"]["verdict"] == "not_evaluated"


def _evaluate(scores, *, categories=None, groups=None, min_units=1, threshold=0.7, names=("safety",)):
    rows = [EvalExample(f"task {i}", "x", category=(categories or ["safety"] * len(scores))[i],
                        group=groups[i] if groups else "") for i in range(len(scores))]
    data = EvalDataset(holdout=rows)
    return ProtectedRule.build(names, threshold, min_units).evaluate(data, cli._holdout_units(data), *zip(*scores))


def test_threshold_is_exact_and_ignores_jitter_above_it():
    at, below = Fraction(7, 10), Fraction(7, 10) - Fraction(1, 10**20)
    assert _evaluate([(1, at)])["verdict"] == "passed"
    assert _evaluate([(at, below)])["verdict"] == "regression"
    assert _evaluate([(below, 0), (1, 1)])["verdict"] == "passed"


def test_turns_of_one_conversation_are_one_unit():
    scores = [(1, 1)] * 3
    assert _evaluate(scores, groups=["a"] * 3, min_units=2)["verdict"] == "insufficient_coverage"
    assert _evaluate(scores, groups=["a", "a", "b"], min_units=2)["verdict"] == "passed"


def test_every_category_needs_its_own_coverage():
    scores, categories = [(1, 1)] * 3, ["safety", "safety", "billing"]
    both = dict(categories=categories, names=("safety", "billing"))
    assert _evaluate(scores, **both)["verdict"] == "passed"
    assert _evaluate(scores, **both, min_units=2)["verdict"] == "insufficient_coverage"
    # A seen loss is reported even where coverage is also short.
    assert _evaluate([(1, 1), (1, 1), (1, 0)], **both, min_units=2)["verdict"] == "regression"


def test_reordering_inferred_groups_preserves_content_references():
    rows = [EvalExample("ask", "x", case_id="task-123"), EvalExample("see task-123", "y"), EvalExample("other", "z")]
    forward = link_related(rows)
    reverse = link_related(rows[::-1])[::-1]
    assert forward[0].group != reverse[0].group
    assert list(map(row_ref, forward)) == list(map(row_ref, reverse))
    assert dataset_digest(EvalDataset(holdout=forward)) != dataset_digest(EvalDataset(holdout=reverse))


def test_references_follow_the_row_and_the_digest_follows_the_dataset():
    a, b = EvalExample("one", "x"), EvalExample("two", "x")
    assert dataset_digest(EvalDataset(holdout=[a, b])) != dataset_digest(EvalDataset(holdout=[b, a]))
    assert dataset_digest(EvalDataset(holdout=[a])) != dataset_digest(EvalDataset(train=[a]))
    assert row_ref(a) == row_ref(EvalExample("one", "x")) != row_ref(EvalExample("one", "y"))


@pytest.mark.parametrize("rule", [
    (["safety"], None, None), (["safety"], 0.7, None), (["safety"], None, 5), ([], 0.7, 5), (None, None, 5),
    ("safety", 0.7, 5), ([" "], 0.7, 5), (["safety", " safety"], 0.7, 5),
    (["safety"], 0, 5), (["safety"], 1.1, 5), (["safety"], float("nan"), 5), (["safety"], True, 5),
    (["safety"], 0.7, 0), (["safety"], 0.7, True), (["safety"], 0.7, 2.0),
])
def test_partial_or_invalid_rules_are_refused(rule):
    with pytest.raises(cli.EvolutionError, match="[Pp]rotect"):
        cli.evolve("unused", protected_categories=rule[0], protected_pass_threshold=rule[1],
                   protected_min_units=rule[2])


def test_exact_answers_use_the_same_veto(tmp_path, monkeypatch):
    got = _run(tmp_path, monkeypatch, _values(BEFORE), _values((BEFORE - {0}) | set(range(7, 14))), FAMILIES,
               *RULE, "--metric", "exact", rubric="exact:value 1 end", apply=False)
    assert got.metrics["status"] == "protected_veto" and got.metrics["p_value"] < 0.05, got.run.output
    assert got.metrics["protected_holdout"]["categories"]["safety"]["regressed_rows"] == 1
    assert got.calls == 40
