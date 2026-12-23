"""An incomplete holdout names the arm, case and phase, never the exception's content."""
import json
import time
import traceback
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from evolution.core.dataset_builder import EvalDataset, EvalExample
from evolution.skills import evolve_skill as cli
from tests.core.openai_fixture import OpenAIFixture, fields_answer, requested_fields

BODY = "# Addition\nReturn only the decimal sum of the two supplied integers.\n" + "Work from the digits as given. " * 8
HINT = "Check the carry digit before answering."
SECRET = "private-marker-7731"
ARMS = ("baseline", "evolved")
HOLDOUT = [EvalExample(f"holdout {i} {SECRET}", "Return the sum.") for i in range(4)]


def _setup(tmp_path, monkeypatch):
    skill = tmp_path / "SKILL.md"
    skill.write_text(f"---\nname: addition\ndescription: Add integers.\n---\n{BODY}\n")
    data = tmp_path / "data"
    EvalDataset(train=[EvalExample(f"train {i}", "Return the sum.") for i in range(2)],
                val=[EvalExample("val 0", "Return the sum.")], holdout=HOLDOUT).save(data)
    # Only the proposal is scripted. Task and judge calls go through the real client.
    candidate = cli.SkillModule(f"{BODY.strip()}\n{HINT}")
    monkeypatch.setattr(cli, "_make_optimizer", lambda *a, **k: SimpleNamespace(compile=lambda *a, **k: candidate))
    return skill, data


def _responder(arm, case, phase, fault):
    """Break one cell of the arm x case x phase grid; every other call succeeds."""
    def answer(body):
        text = json.dumps(body["messages"])
        fields = requested_fields(body)
        grading = "correctness" in fields
        # The judge sees no skill text, so each arm's answer names itself.
        seen = ("evolved" if "ran evolved" in text else "baseline") if grading else (
            "evolved" if HINT in text else "baseline")
        if (seen, "grading" if grading else "response") == (arm, phase) and f"holdout {case - 1} " in text:
            if fault == "timeout":
                time.sleep(1.2)
            else:
                return f"no fields here {SECRET}"
        values = dict.fromkeys(fields, "1") if grading else {"output": f"ran {seen}"}
        return fields_answer(**{f: values.get(f, "thinking") for f in fields})
    return answer


def _run(skill, data, out, base_url, *extra):
    run = CliRunner().invoke(cli.main, [
        "--skill", str(skill), "--eval-source", "golden", "--dataset-path", str(data),
        "--optimizer-model", "openai/refl", "--eval-model", "openai/task", "--judge-model", "openai/judge",
        "--api-base", base_url, "--request-timeout", "0.4", "--lm-retries", "0", "--no-response-cache",
        "--output-dir", str(out), *extra])
    return run, json.loads(next(out.rglob("metrics.json")).read_text())


@pytest.mark.parametrize("fault, kind", [("timeout", "LMTransportError"), ("parse", "AdapterParseError")])
@pytest.mark.parametrize("phase", ["response", "grading"])
@pytest.mark.parametrize("arm", ARMS)
def test_failure_names_the_broken_cell(tmp_path, monkeypatch, arm, phase, fault, kind):
    skill, data = _setup(tmp_path, monkeypatch)
    with OpenAIFixture(_responder(arm, 3, phase, fault)) as fx:
        run, metrics = _run(skill, data, tmp_path / "out", fx.base_url)
    assert run.exit_code == cli.EXIT_ERROR, run.output
    assert (metrics["status"], metrics["failure_stage"]) == ("evaluation_failed", "holdout")
    assert metrics["failure_type"] == kind
    position = metrics["holdout_failure"].pop("arm_position")
    assert metrics["holdout_failure"] == {
        "arm": arm, "case": 3, "phase": phase, "timed_out": fault == "timeout"}
    # The recorded order agrees with the calls admitted: four per finished case.
    calls = metrics["lm_budget"]["calls"]
    expected = {"task": 4 + position, "judge": 4 + position - (phase == "response")}
    if fault == "parse":  # DSPy asks once more through its JSON adapter.
        expected["task" if phase == "response" else "judge"] += 1
    assert calls == expected
    assert all(metrics[k] is None for k in ("baseline_score", "evolved_score", "improvement", "p_value"))
    assert SECRET not in run.output + json.dumps(metrics)
    assert f"{arm} arm, case 3, {phase}" in " ".join(run.output.split())


def test_refused_connection_is_not_a_timeout(tmp_path, monkeypatch):
    """The same failure_type as a read timeout, so the class name alone cannot attribute it."""
    skill, data = _setup(tmp_path, monkeypatch)
    with OpenAIFixture() as fx:
        closed = fx.base_url
    _, metrics = _run(skill, data, tmp_path / "out", closed)
    assert metrics["failure_type"] == "LMTransportError"
    failure = metrics["holdout_failure"]
    assert failure.pop("arm") in ARMS
    assert failure == {"case": 1, "arm_position": 1, "phase": "response", "timed_out": False}


def test_budget_stop_names_where_the_holdout_stopped(tmp_path, monkeypatch):
    skill, data = _setup(tmp_path, monkeypatch)
    with OpenAIFixture(_responder("none", 0, "none", "none")) as fx:
        run, metrics = _run(skill, data, tmp_path / "out", fx.base_url, "--max-lm-calls", "7")
    assert run.exit_code == cli.EXIT_BUDGET and metrics["budget_stage"] == "holdout"
    failure = metrics["holdout_failure"]
    assert failure.pop("arm") in ARMS
    # Four calls finish case 1; the eighth call is case 2's second judgment.
    # A spent budget is not a request timeout.
    assert failure == {"case": 2, "arm_position": 2, "phase": "grading", "timed_out": False}


def test_complete_holdout_records_no_failure(tmp_path, monkeypatch):
    skill, data = _setup(tmp_path, monkeypatch)
    with OpenAIFixture(_responder("none", 0, "none", "none")) as fx:
        run, metrics = _run(skill, data, tmp_path / "out", fx.base_url)
    assert metrics["status"] == "not_improved" and "holdout_failure" not in metrics, run.output


@pytest.mark.parametrize("error, timed_out", [(TimeoutError, True), (RuntimeError, False)])
def test_api_error_carries_no_provider_exception(tmp_path, monkeypatch, error, timed_out):
    skill, data = _setup(tmp_path, monkeypatch)

    def fail(self, task_input):
        raise error(f"{SECRET} {task_input}")

    monkeypatch.setattr(cli.SkillModule, "forward", fail)
    with pytest.raises(cli.EvolutionError, match=error.__name__) as caught:
        cli.evolve(str(skill), eval_source="golden", dataset_path=str(data), metric="heuristic",
                   eval_model="openai/task", optimizer_model="openai/refl", output_dir=str(tmp_path / "out"))
    # A caller logging this error with its traceback must not print the request.
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    assert SECRET not in "".join(traceback.format_exception(caught.value))
    saved = next((tmp_path / "out").rglob("metrics.json")).read_text()
    assert SECRET not in saved and json.loads(saved)["holdout_failure"]["timed_out"] is timed_out


@pytest.mark.parametrize("output, score, phase", [("  ", 1, "response"), ("ok", 2, "grading")])
def test_invalid_measurements_are_attributed(output, score, phase):
    def module(task_input):
        return SimpleNamespace(output=output if task_input == HOLDOUT[1].task_input else "fine")

    def metric(ex, pred):
        return score if ex is HOLDOUT[1] else 1

    at = {}
    with pytest.raises(cli.EvolutionError):
        cli._score_pairs(module, module, HOLDOUT, metric, list(range(4)), 0, at=at)
    assert (at["case"], at["arm_position"], at["phase"]) == (2, 1, phase)
