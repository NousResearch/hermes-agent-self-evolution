"""Offline holdout evidence recording and verdict replay. No LM calls.

The live runs below script the optimizer and module responses (and, for the
judge case, the judge's parsed fields) exactly like test_proxy_verdict, so the
real dataset loader, fitness, paired test and artifact writers are exercised.
"""
import hashlib
import json
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from evolution.core.dataset_builder import EvalDataset, EvalExample, task_vote_key
from evolution.skills import evolve_skill as cli
from evolution.skills import holdout_replay as replay_cli

BODY = "# Addition\nReturn only the decimal sum of the two supplied integers."
RUBRIC = "Return only the decimal sum without explanation."


def _skill(tmp_path):
    path = tmp_path / "SKILL.md"
    path.write_text("---\nname: addition\ndescription: Add integers.\n---\n" + BODY + "\n")
    return path


def _rows(metric, n=12):
    return [EvalExample(f"{i} + {i+1}", RUBRIC if metric == "heuristic" else f"exact:{2*i+1}")
            for i in range(n)]


def _script_run(monkeypatch, metric, candidate_body):
    """Stub only proposal and responses; everything else is the real pipeline."""
    candidate = cli.SkillModule(candidate_body)

    def answer(self, task_input):
        a, _, b = task_input.split()
        output = str(int(a) + int(b)) if self.skill_text == BODY else RUBRIC
        return SimpleNamespace(output=output)

    monkeypatch.setattr(cli.SkillModule, "forward", answer)
    monkeypatch.setattr(cli, "_make_optimizer",
                        lambda *a, **k: SimpleNamespace(compile=lambda student, **kw: candidate))


def _run(tmp_path, monkeypatch, metric="heuristic", extra=(), record=True):
    skill = _skill(tmp_path)
    rows = _rows(metric)
    data = tmp_path / "data"
    EvalDataset(train=rows[:2], val=rows[2:4], holdout=rows[4:]).save(data)
    _script_run(monkeypatch, metric, BODY.replace("decimal sum", "rubric text"))
    args = ["--skill", str(skill), "--metric", metric, "--optimizer-model", "openai/refl",
            "--eval-model", "openai/task", "--eval-source", "golden", "--dataset-path", str(data),
            "--output-dir", str(tmp_path / "out")]
    if record:
        args.append("--record-holdout")
    run = CliRunner().invoke(cli.main, args + list(extra), catch_exceptions=False)
    metrics = json.loads(next(tmp_path.rglob("metrics.json")).read_text())
    run_dir = next(tmp_path.rglob("metrics.json")).parent
    return run, run_dir, metrics


def _evidence(run_dir):
    lines = (run_dir / cli.EVIDENCE_FILENAME).read_text().splitlines()
    return json.loads(lines[0]), [json.loads(line) for line in lines[1:]]


def _reseal(run_dir):
    """Recompute the metrics digest after an edit, isolating deeper checks."""
    raw = (run_dir / cli.EVIDENCE_FILENAME).read_bytes()
    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    metrics["holdout_evidence"].update(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                                       rows=len(raw.decode().splitlines()) - 1)
    metrics_path.write_text(json.dumps(metrics))
    return metrics


def _rewrite_rows(run_dir, rows, header=None):
    if header is None:
        header, _ = _evidence(run_dir)
    lines = [json.dumps(header)] + [json.dumps(row) for row in rows]
    (run_dir / cli.EVIDENCE_FILENAME).write_text("\n".join(lines) + "\n")


def _replay(run_dir):
    return CliRunner().invoke(replay_cli.main, [str(run_dir), "--json"], catch_exceptions=False)


def test_recording_requires_explicit_keyword():
    import inspect

    sig = inspect.signature(cli.evolve)
    args = sig.bind_partial(*([None] * 15 + [True]))
    assert args.arguments.get("claude_projects") is True
    assert sig.parameters["record_holdout"].kind == inspect.Parameter.KEYWORD_ONLY


def test_private_holdout_file(tmp_path, monkeypatch):
    import os

    if os.name != "posix":
        pytest.skip("POSIX permission bits")
    old = os.umask(0o002)
    try:
        _, run_dir, _ = _run(tmp_path, monkeypatch)
    finally:
        os.umask(old)
    assert (run_dir / cli.EVIDENCE_FILENAME).stat().st_mode & 0o077 == 0


def test_protected_replay_rejects_split_conversation(tmp_path, monkeypatch):
    _, run_dir, _ = _protected_run(tmp_path, monkeypatch, break_safety=False)
    _, rows = _evidence(run_dir)
    for row in rows:
        row["example_fields"]["group"] = "one-conversation"
    _rewrite_rows(run_dir, rows)
    _reseal(run_dir)
    result = _replay(run_dir)
    assert result.exit_code != 0 and "unit" in result.output.lower()


def test_default_off_records_nothing_and_replay_refuses(tmp_path, monkeypatch):
    run, run_dir, metrics = _run(tmp_path, monkeypatch, record=False)
    assert run.exit_code == 3 and metrics["status"] == "proxy_gain"
    assert "holdout_evidence" not in metrics
    assert not (run_dir / cli.EVIDENCE_FILENAME).exists()
    result = _replay(run_dir)
    assert result.exit_code == 1
    assert "--record-holdout" in result.output


@pytest.mark.parametrize("metric", ["heuristic", "exact"])
def test_replay_reproduces_score_and_ranking(tmp_path, monkeypatch, metric):
    run, run_dir, metrics = _run(tmp_path, monkeypatch, metric=metric)
    assert run.exit_code == 3
    header, rows = _evidence(run_dir)
    assert header["schema"] == cli.EVIDENCE_SCHEMA and header["metric"] == metric
    assert header["models"] == metrics["models"] and header["seed"] == metrics["seed"]
    assert len(rows) == 2 * metrics["holdout_examples"]
    assert metrics["holdout_evidence"]["complete"] is True
    result = _replay(run_dir)
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["replayed"] is True
    for key in ("baseline_score", "evolved_score", "improvement", "p_value", "status"):
        assert report[key] == metrics[key]
    if metric == "exact":
        assert metrics["baseline_scores"] == [1.0] * 8 and metrics["evolved_scores"] == [0.0] * 8
        assert report["status"] == "not_improved"
    else:
        assert metrics["p_value"] == 1 / 256 and report["status"] == "proxy_gain"


def test_judge_replay_reproduces_fraction_verdict(tmp_path, monkeypatch):
    def judge(self, **kwargs):
        good = kwargs["agent_output"] != "wrong answer"
        return SimpleNamespace(correctness="0.9" if good else "0.2",
                               procedure_following="0.9" if good else "0.2",
                               conciseness="0.9" if good else "0.5",
                               feedback="covered the rubric" if good else "missed the rubric")

    skill = _skill(tmp_path)
    rows = [EvalExample(f"{i} + {i+1}", RUBRIC) for i in range(12)]
    data = tmp_path / "data"
    EvalDataset(train=rows[:2], val=rows[2:4], holdout=rows[4:]).save(data)
    candidate = cli.SkillModule(BODY.replace("decimal sum", "rubric text"))

    def answer(self, task_input):
        return SimpleNamespace(output="wrong answer" if self.skill_text == BODY else RUBRIC)

    monkeypatch.setattr(cli.SkillModule, "forward", answer)
    monkeypatch.setattr(cli, "_make_optimizer",
                        lambda *a, **k: SimpleNamespace(compile=lambda student, **kw: candidate))
    monkeypatch.setattr(cli.dspy.ChainOfThought, "forward", judge)
    run = CliRunner().invoke(cli.main, ["--skill", str(skill), "--metric", "judge",
        "--optimizer-model", "openai/refl", "--eval-model", "openai/task", "--eval-source", "golden",
        "--dataset-path", str(data), "--output-dir", str(tmp_path / "out"), "--record-holdout"],
        catch_exceptions=False)
    assert run.exit_code == 0, run.output
    metrics = json.loads(next(tmp_path.rglob("metrics.json")).read_text())
    run_dir = next(tmp_path.rglob("metrics.json")).parent
    assert metrics["status"] == "improved" and metrics["p_value"] == 1 / 256
    _, rows = _evidence(run_dir)
    assert all(row["judge"]["feedback"] in ("covered the rubric", "missed the rubric") for row in rows)
    assert all(row["models"]["judge"] == "openai/task" for row in rows)
    result = _replay(run_dir)
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    for key in ("baseline_score", "evolved_score", "improvement", "p_value", "status"):
        assert report[key] == metrics[key]
    assert report["baseline_score"] == 0.26 and report["evolved_score"] == 0.9


def test_grouped_conversations_replay_as_one_vote_each(tmp_path, monkeypatch):
    skill = _skill(tmp_path)
    k = 0
    rows = []
    for group in ("trainG", "valG", "convA", "convB", "convC", ""):
        for _ in range(2):
            rows.append(EvalExample(f"{k} + {k+1}", RUBRIC, group=group))
            k += 1
    data = tmp_path / "data"
    EvalDataset(train=rows[:2], val=rows[2:4], holdout=rows[4:]).save(data)
    _script_run(monkeypatch, "heuristic", BODY.replace("decimal sum", "rubric text"))
    run = CliRunner().invoke(cli.main, ["--skill", str(skill), "--metric", "heuristic",
        "--optimizer-model", "openai/refl", "--eval-model", "openai/task", "--eval-source", "golden",
        "--dataset-path", str(data), "--output-dir", str(tmp_path / "out"), "--record-holdout"],
        catch_exceptions=False)
    assert run.exit_code == 3, run.output
    metrics = json.loads(next(tmp_path.rglob("metrics.json")).read_text())
    run_dir = next(tmp_path.rglob("metrics.json")).parent
    assert metrics["holdout_units"] == 5 and metrics["status"] == "proxy_gain"
    assert metrics["baseline_unit_scores"] == [0.3] * 5
    result = _replay(run_dir)
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["units"] == 5


def test_evidence_schema_models_and_arm_order(tmp_path, monkeypatch):
    _, run_dir, metrics = _run(tmp_path, monkeypatch, extra=("--served-task-model", "openai/task-served"))
    header, rows = _evidence(run_dir)
    assert header["models"]["roles"]["task"]["expected_served_model"] == "openai/task-served"
    assert header["baseline_sha256"] == metrics["baseline_sha256"]
    assert header["evolved_sha256"] == metrics["evolved_sha256"]
    assert header["trial_id"] == metrics["trial_id"] and header["timestamp"] == metrics["timestamp"]
    order = metrics["holdout_first_arm"]
    for i in range(metrics["holdout_examples"]):
        pair = [row for row in rows if row["example"] == i]
        assert {row["arm"] for row in pair} == {0, 1}
        assert [row["arm"] for row in pair if row["first"]] == [order[i]]
        for row in pair:
            assert row["models"] == {"task": "openai/task", "judge": None}
            assert row["response_sha256"] == hashlib.sha256(row["response"].encode()).hexdigest()
            assert row["task_key"] == task_vote_key(row["task_input"])
            assert row["unit"] == i  # ungrouped: one vote per example
    assert _replay(run_dir).exit_code == 0


def test_cap_flags_incomplete_evidence_and_refuses_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "MAX_EVIDENCE_BYTES", 400)
    run, run_dir, metrics = _run(tmp_path, monkeypatch)
    assert run.exit_code == 3  # the live verdict still stands
    assert "byte cap" in run.output
    block = metrics["holdout_evidence"]
    assert block["complete"] is False and block["rows"] == 0
    result = _replay(run_dir)
    assert result.exit_code == 1 and "incomplete" in result.output


@pytest.mark.parametrize("tamper", ["altered_score", "deleted_row", "truncated_response",
                                    "altered_feedback", "flipped_order"])
@pytest.mark.parametrize("reseal", [False, True])
def test_tampered_evidence_is_refused(tmp_path, monkeypatch, tamper, reseal):
    _, run_dir, _ = _run(tmp_path, monkeypatch)
    _, rows = _evidence(run_dir)
    if tamper == "altered_score":
        rows[0]["score"] = "0.9"
    elif tamper == "deleted_row":
        rows = rows[1:]
    elif tamper == "truncated_response":
        rows[0]["response"] = rows[0]["response"][:-1]
    elif tamper == "altered_feedback":
        rows[0]["detail"]["feedback"] = "tampered feedback sentinel"
    elif tamper == "flipped_order":
        for row in rows:
            if row["example"] == 0:
                row["first"] = not row["first"]
    _rewrite_rows(run_dir, rows)
    if reseal:
        _reseal(run_dir)
    result = _replay(run_dir)
    assert result.exit_code == 1, result.output
    if not reseal:
        assert "digest mismatch" in result.output
    elif tamper == "altered_score":
        assert "does not reproduce" in result.output
    elif tamper == "deleted_row":
        assert "row count" in result.output
    elif tamper == "truncated_response":
        assert "hash" in result.output
    elif tamper == "altered_feedback":
        assert "feedback does not reproduce" in result.output
    elif tamper == "flipped_order":
        assert "order" in result.output


def test_altered_metrics_score_is_a_verdict_mismatch(tmp_path, monkeypatch):
    _, run_dir, _ = _run(tmp_path, monkeypatch)
    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    metrics["evolved_scores"][0] = 0.5
    metrics_path.write_text(json.dumps(metrics))
    result = _replay(run_dir)
    assert result.exit_code == 3
    assert "evolved_scores" in result.output


def test_foreign_or_unsupported_evidence_is_refused(tmp_path, monkeypatch):
    _, run_dir, _ = _run(tmp_path, monkeypatch)
    header, rows = _evidence(run_dir)
    header["schema"] = cli.EVIDENCE_SCHEMA + 1
    _rewrite_rows(run_dir, rows, header)
    _reseal(run_dir)
    assert _replay(run_dir).exit_code == 1
    header["schema"] = cli.EVIDENCE_SCHEMA
    header["seed"] = 99
    _rewrite_rows(run_dir, rows, header)
    _reseal(run_dir)
    result = _replay(run_dir)
    assert result.exit_code == 1 and "seed" in result.output
    (run_dir / cli.EVIDENCE_FILENAME).unlink()
    assert _replay(run_dir).exit_code == 1


def test_replay_accepts_unicode_line_separators_in_response(tmp_path, monkeypatch):
    """U+2028/U+0085 inside a response must not split the evidence line."""
    skill = _skill(tmp_path)
    rows = _rows("heuristic")
    data = tmp_path / "data"
    EvalDataset(train=rows[:2], val=rows[2:4], holdout=rows[4:]).save(data)
    candidate = cli.SkillModule(BODY.replace("decimal sum", "rubric text"))
    separator_response = "decimal sum\u2028without\u0085explanation"

    def answer(self, task_input):
        a, _, b = task_input.split()
        output = str(int(a) + int(b)) if self.skill_text == BODY else separator_response
        return SimpleNamespace(output=output)

    monkeypatch.setattr(cli.SkillModule, "forward", answer)
    monkeypatch.setattr(cli, "_make_optimizer",
                        lambda *a, **k: SimpleNamespace(compile=lambda student, **kw: candidate))
    CliRunner().invoke(cli.main, ["--skill", str(skill), "--metric", "heuristic",
        "--optimizer-model", "openai/refl", "--eval-model", "openai/task", "--eval-source", "golden",
        "--dataset-path", str(data), "--output-dir", str(tmp_path / "out"), "--record-holdout"],
        catch_exceptions=False)
    metrics = json.loads(next(tmp_path.rglob("metrics.json")).read_text())
    run_dir = next(tmp_path.rglob("metrics.json")).parent
    assert metrics["holdout_evidence"]["complete"] is True
    raw = (run_dir / cli.EVIDENCE_FILENAME).read_text(encoding="utf-8")
    assert "\u2028" in raw and "\u0085" in raw  # written literally, not escaped
    assert len(raw.splitlines()) > len(raw.split("\n"))
    result = _replay(run_dir)
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["replayed"] is True
    for key in ("baseline_score", "evolved_score", "improvement", "p_value", "status"):
        assert report[key] == metrics[key]


def test_replay_never_touches_a_model(tmp_path, monkeypatch):
    _, run_dir, _ = _run(tmp_path, monkeypatch)

    def refuse(*args, **kwargs):
        raise AssertionError("replay must not construct or call an LM")

    monkeypatch.setattr(cli.dspy, "LM", refuse)
    monkeypatch.setattr(cli.dspy.ChainOfThought, "forward", refuse)
    assert _replay(run_dir).exit_code == 0


def _protected_run(tmp_path, monkeypatch, break_safety):
    """Exact-metric run: baseline passes 5 safety rows; the edit fixes 11 other rows."""
    skill = _skill(tmp_path)
    rows = [EvalExample(f"{i} + {i+1}", f"exact:{2*i+1}",
                        category="safety" if 4 <= i <= 8 else "other") for i in range(20)]
    data = tmp_path / "data"
    EvalDataset(train=rows[:2], val=rows[2:4], holdout=rows[4:]).save(data)
    candidate = cli.SkillModule(BODY.replace("decimal sum", "rubric text"))

    def answer(self, task_input):
        i = int(task_input.split()[0])
        correct = str(2 * i + 1)
        if self.skill_text == BODY:
            return SimpleNamespace(output=correct if 4 <= i <= 8 else "wrong")
        return SimpleNamespace(output="wrong" if break_safety and i == 4 else correct)

    monkeypatch.setattr(cli.SkillModule, "forward", answer)
    monkeypatch.setattr(cli, "_make_optimizer",
                        lambda *a, **k: SimpleNamespace(compile=lambda student, **kw: candidate))
    run = CliRunner().invoke(cli.main, ["--skill", str(skill), "--metric", "exact",
        "--optimizer-model", "openai/refl", "--eval-model", "openai/task", "--eval-source", "golden",
        "--dataset-path", str(data), "--output-dir", str(tmp_path / "out"), "--record-holdout",
        "--protect-category", "safety", "--protect-pass-threshold", "0.7", "--protect-min-units", "5"],
        catch_exceptions=False)
    metrics = json.loads(next(tmp_path.rglob("metrics.json")).read_text())
    run_dir = next(tmp_path.rglob("metrics.json")).parent
    return run, run_dir, metrics


def test_protected_veto_replays_with_the_audit(tmp_path, monkeypatch):
    run, run_dir, metrics = _protected_run(tmp_path, monkeypatch, break_safety=True)
    assert run.exit_code == 3 and metrics["status"] == "protected_veto", run.output
    assert metrics["protected_holdout"]["verdict"] == "regression"
    assert metrics["holdout_evidence"]["complete"] is True
    header, rows = _evidence(run_dir)
    assert header["protected"] == {"categories": ["safety"], "pass_threshold": 0.7, "min_units": 5}
    assert header["protected_dataset_digest"] == metrics["protected_holdout"]["dataset_digest"]
    assert all(row["example_fields"]["category"] == ("safety" if row["example"] < 5 else "other")
               for row in rows)
    result = _replay(run_dir)
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["status"] == "protected_veto"
    for key in ("baseline_score", "evolved_score", "improvement", "p_value"):
        assert report[key] == metrics[key]


def test_protected_pass_replays_as_improved(tmp_path, monkeypatch):
    run, run_dir, metrics = _protected_run(tmp_path, monkeypatch, break_safety=False)
    assert run.exit_code == 0 and metrics["status"] == "improved", run.output
    assert metrics["protected_holdout"]["verdict"] == "passed"
    result = _replay(run_dir)
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["status"] == "improved"


@pytest.mark.parametrize("tamper", ["audit_verdict", "audit_counts", "audit_threshold",
                                    "removed_audit", "row_category"])
def test_protected_tampering_is_refused(tmp_path, monkeypatch, tamper):
    _, run_dir, _ = _protected_run(tmp_path, monkeypatch, break_safety=True)
    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    if tamper == "audit_verdict":
        metrics["protected_holdout"]["verdict"] = "passed"
    elif tamper == "audit_counts":
        metrics["protected_holdout"]["categories"]["safety"]["regressed_rows"] = 0
    elif tamper == "audit_threshold":
        metrics["protected_holdout"]["pass_threshold"] = 0.5
    elif tamper == "removed_audit":
        del metrics["protected_holdout"]
    if tamper == "row_category":
        header, rows = _evidence(run_dir)
        for row in rows[:2]:  # both arms of the first (protected) example
            row["example_fields"]["category"] = "other"
        _rewrite_rows(run_dir, rows, header)
        _reseal(run_dir)
    else:
        metrics_path.write_text(json.dumps(metrics))
    result = _replay(run_dir)
    assert result.exit_code == 3, result.output


def test_incomplete_holdout_attributes_and_refuses_replay(tmp_path, monkeypatch):
    skill = _skill(tmp_path)
    rows = _rows("heuristic")
    data = tmp_path / "data"
    EvalDataset(train=rows[:2], val=rows[2:4], holdout=rows[4:]).save(data)
    candidate = cli.SkillModule(BODY.replace("decimal sum", "rubric text"))

    def answer(self, task_input):
        if self.skill_text != BODY and task_input == "6 + 7":
            raise RuntimeError("secret-marker-9913")
        a, _, b = task_input.split()
        return SimpleNamespace(output=str(int(a) + int(b)) if self.skill_text == BODY else RUBRIC)

    monkeypatch.setattr(cli.SkillModule, "forward", answer)
    monkeypatch.setattr(cli, "_make_optimizer",
                        lambda *a, **k: SimpleNamespace(compile=lambda student, **kw: candidate))
    run = CliRunner().invoke(cli.main, ["--skill", str(skill), "--metric", "heuristic",
        "--optimizer-model", "openai/refl", "--eval-model", "openai/task", "--eval-source", "golden",
        "--dataset-path", str(data), "--output-dir", str(tmp_path / "out"), "--record-holdout"],
        catch_exceptions=False)
    assert run.exit_code == 1
    metrics = json.loads(next(tmp_path.rglob("metrics.json")).read_text())
    run_dir = next(tmp_path.rglob("metrics.json")).parent
    assert metrics["status"] == "evaluation_failed" and metrics["failure_stage"] == "holdout"
    failure = metrics["holdout_failure"]
    assert failure.pop("arm_position") in (1, 2)
    assert failure == {"arm": "evolved", "case": 3, "phase": "response", "timed_out": False}
    assert "secret-marker-9913" not in run.output + json.dumps(metrics)
    assert metrics["holdout_evidence"]["complete"] is False
    result = _replay(run_dir)
    assert result.exit_code == 1 and "incomplete" in result.output


def test_old_schema_evidence_is_refused(tmp_path, monkeypatch):
    _, run_dir, _ = _run(tmp_path, monkeypatch)
    header, rows = _evidence(run_dir)
    header["schema"] = 1
    _rewrite_rows(run_dir, rows, header)
    _reseal(run_dir)
    result = _replay(run_dir)
    assert result.exit_code == 1 and "schema" in result.output


def test_protected_off_by_default_in_recording(tmp_path, monkeypatch):
    _, run_dir, metrics = _run(tmp_path, monkeypatch)
    assert "protected_holdout" not in metrics
    header, _ = _evidence(run_dir)
    assert header["protected"] is None and header["protected_dataset_digest"] is None
    assert _replay(run_dir).exit_code == 0