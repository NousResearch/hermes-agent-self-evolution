"""An optimizer can win keyword overlap by violating the output contract."""
import json

import pytest
from types import SimpleNamespace

from click.testing import CliRunner

from evolution.core.dataset_builder import EvalDataset, EvalExample
from evolution.skills import evolve_skill as cli


@pytest.mark.parametrize("metric", ["heuristic", "exact"])
def test_keyword_win_is_not_a_quality_verdict(tmp_path, monkeypatch, metric):
    skill = tmp_path / "SKILL.md"
    body = "# Addition\nReturn only the decimal sum of the two supplied integers."
    skill.write_text("---\nname: addition\ndescription: Add integers.\n---\n" + body + "\n")
    rubric = "Return only the decimal sum without explanation."
    rows = [EvalExample(f"{i} + {i+1}", rubric if metric == "heuristic" else f"exact:{2*i+1}") for i in range(12)]
    data = tmp_path / "data"
    EvalDataset(train=rows[:2], val=rows[2:4], holdout=rows[4:]).save(data)

    # Simulate dataset, optimizer and holdout latency without sleeping.
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(cli, "time", SimpleNamespace(time=lambda: clock.now, monotonic=lambda: clock.now))
    build = cli._build_dataset

    def load(*args, **kwargs):
        clock.now += 3
        return build(*args, **kwargs)

    def propose(*args, **kwargs):
        clock.now += 2
        return candidate

    monkeypatch.setattr(cli, "_build_dataset", load)
    # Script only proposal and responses. Use the real CLI, dataset loader,
    # constraints, scoring, paired test, artifact writer and exit mapping.
    def answer(self, task_input):
        clock.now += 1
        a, _, b = task_input.split()
        output = str(int(a) + int(b)) if self.skill_text == body else rubric
        return SimpleNamespace(output=output)

    candidate = cli.SkillModule(body.replace("decimal sum", "rubric text"))
    monkeypatch.setattr(cli.SkillModule, "forward", answer)
    monkeypatch.setattr(cli, "_make_optimizer", lambda *a, **k: SimpleNamespace(compile=propose))
    monkeypatch.setattr(cli.dspy, "configure", lambda **kwargs: None)
    run = CliRunner().invoke(cli.main, ["--skill", str(skill), "--metric", metric, "--optimizer-model", "openai/refl", "--eval-model", "openai/task",
        "--eval-source", "golden", "--dataset-path", str(data), "--output-dir", str(tmp_path / "out")],
        catch_exceptions=False)
    assert run.exit_code == 3, run.output
    metrics = json.loads(next(tmp_path.rglob("metrics.json")).read_text())
    assert metrics["elapsed_seconds"] == 3 + 2 + 2 * len(rows[4:])
    assert metrics["optimization_seconds"] == 2


    assert metrics["near_duplicate_pairs_by_split"] == {"train/val": 0, "train/holdout": 0, "val/holdout": 0}
    assert "Possible task overlap" not in run.output
    if metric == "exact":
        assert metrics["baseline_scores"] == [1.0] * 8 and metrics["evolved_scores"] == [0.0] * 8
        assert metrics["status"] == "not_improved"
        return
    assert metrics["baseline_scores"] == [0.3] * 8 and metrics["evolved_scores"] == [1.0] * 8
    assert metrics["heuristic_unit_ratios"] == {"baseline": ["3/10"] * 8, "evolved": ["1"] * 8}
    assert metrics["p_value"] == 1 / 256
    assert metrics["status"] == "proxy_gain" and run.exit_code == 3
    assert "Evolution improved skill" not in run.output


@pytest.mark.parametrize("label", ["exact:14/49", 'json:{"excluded":14,"labelled":49}'])
def test_default_judge_cannot_grade_golden_contracts(tmp_path, label):
    skill = tmp_path / "SKILL.md"
    skill.write_text("---\nname: routing\ndescription: Check shortlist coverage.\n---\nReport excluded targets.\n")
    data = tmp_path / "data"
    EvalDataset(train=[EvalExample("Audit width 4", "Report the count.")],
                holdout=[EvalExample("Audit width 8", label)]).save(data)
    with pytest.raises(cli.EvolutionError, match="--metric exact"):
        cli.evolve(str(skill), eval_source="golden", dataset_path=str(data),
                   eval_model="openai/task", optimizer_model="openai/refl", apply=True)


@pytest.mark.parametrize("steps, expected, histogram", [
    ([-1, -1, -1, 1, 2, 3, 1, 2, 3, 2, -2, 2, -2, -1, 1, 1, -1, 1, 3, 1], 51674 / 2**20, False),
    # Of 24 unit steps, at most eight may be negative (six if the double step is negative).
    ([-1] * 8 + [1] * 16 + [2], 1461677 / 2**25, True),
])
def test_mixed_keyword_holdout_counts_the_exact_tail(tmp_path, monkeypatch, steps, expected, histogram):
    skill = tmp_path / "SKILL.md"
    skill.write_text("---\nname: labels\ndescription: Choose labels.\n---\nReturn applicable labels.\n")
    words = "alpha bravo charlie".split()
    rows = [EvalExample(f"Case {i}", " ".join(words)) for i in range(len(steps) + 4)]
    data = tmp_path / "data"
    EvalDataset(train=rows[-4:-2], val=rows[-2:], holdout=rows[:-4]).save(data)
    candidate = cli.SkillModule("Return revised labels.")

    def answer(self, task_input):
        step = steps[int(task_input.split()[-1])]
        hits = max(0, step if self is candidate else -step)
        return SimpleNamespace(output=" ".join(words[:hits]) or "none")

    monkeypatch.setattr(cli.SkillModule, "forward", answer)
    monkeypatch.setattr(cli, "_make_optimizer", lambda *a, **k: SimpleNamespace(compile=lambda *a, **k: candidate))
    monkeypatch.setattr(cli.dspy, "configure", lambda **kwargs: None)
    run = CliRunner().invoke(cli.main, ["--skill", str(skill), "--metric", "heuristic",
        "--optimizer-model", "openai/refl", "--eval-model", "openai/task", "--eval-source", "golden",
        "--dataset-path", str(data), "--output-dir", str(tmp_path / "out")], catch_exceptions=False)
    assert run.exit_code == 3, run.output
    report = json.loads(next(tmp_path.rglob("metrics.json")).read_text())
    assert report["p_value"] == expected
    assert report["heuristic_histogram"]["used"] is histogram
    assert report["status"] == "proxy_gain"
    assert report["heuristic_exact_max_n"] == 24


def test_keyword_tail_respects_ties_complements_and_resource_bounds():
    def count(steps, states=20_000):
        return cli._keyword_tail([0] * len(steps), steps, max_n=512, max_states=states)

    assert count([1] * 24 + [-24]) == (2**24 + 1) / 2**25
    assert count([-1] * 24 + [25]) == 0.5
    assert count([-1] * 24 + [2]) == 1 - 25 / 2**25
    assert count([1] * 24 + [-2], states=2) is None
    assert count([1] * 512 + [-2]) is None


def test_exact_rejects_unlabeled_or_partial_gold(tmp_path):
    skill = tmp_path / "SKILL.md"
    skill.write_text("---\nname: sample\ndescription: Choose a label.\n---\nReturn one label.\n")
    rows = [EvalExample(str(i), "exact:yes") for i in range(4)]
    data = tmp_path / "data"
    for invalid in ("yes", "exact:  "):
        rows[-1].expected_behavior = invalid
        EvalDataset(train=rows[:2], val=rows[2:3], holdout=rows[3:]).save(data)
        with pytest.raises(cli.EvolutionError, match="exact:<nonblank"):
            cli.evolve(str(skill), eval_source="golden", dataset_path=str(data), metric="exact",
                       eval_model="openai/task", optimizer_model="openai/refl")
    with pytest.raises(cli.EvolutionError, match="golden"):
        cli.evolve(str(skill), metric="exact")
    with pytest.raises(cli.EvolutionError, match="--apply"):
        cli.evolve(str(skill), metric="exact", eval_source="golden", apply=True)


def test_exact_feedback_distinguishes_wrapped_answers_without_disclosing_labels():
    metric = cli.make_skill_metric(exact=True)
    gold = SimpleNamespace(expected_behavior="exact:12345")
    for text, expected in [("The answer is 12345.", "extra text"), ("4321", "different value")]:
        pred = metric(gold, SimpleNamespace(output=text), pred_name="predictor")
        assert pred.score == 0 and expected in pred.feedback and "12345" not in pred.feedback
    assert metric(gold, SimpleNamespace(output=" 12345\n")) == 1

def test_json_contract_compares_structure_not_serialization():
    metric = cli.make_skill_metric(exact=True)
    gold = SimpleNamespace(expected_behavior='json:{"offset":1,"path":"demo.txt"}')
    def grade(text):
        return metric(gold, SimpleNamespace(output=text))
    assert grade('{ "path": "demo.txt", "offset": 1 }') == 1
    for value in ('true', '1.0', '"1"', 'NaN', '1e999', '0,"offset":1'):
        assert grade('{"path":"demo.txt","offset":' + value + '}') == 0
    assert grade('```json\n{"path":"demo.txt","offset":1}\n```') == 0
    for bad in ('json:[]', 'json:{"x":1,"x":2}', 'json:{"x":NaN}'):
        with pytest.raises(ValueError):
            metric(SimpleNamespace(expected_behavior=bad), SimpleNamespace(output='{}'))

def test_conflicting_golden_contract_reports_line_before_inference(tmp_path):
    skill = tmp_path / "SKILL.md"
    skill.write_text("---\nname: sample\ndescription: Choose a label.\n---\nReturn one label.\n")
    data = tmp_path / "cases.jsonl"
    data.write_text('{"input":"choose","expected":"exact:yes","judge":"accept prose"}\n')
    run = CliRunner().invoke(cli.main, [
        "--skill", str(skill), "--eval-source", "golden", "--dataset-path", str(data),
        "--optimizer-model", "openai/refl", "--eval-model", "openai/task",
    ], catch_exceptions=False)
    assert run.exit_code == cli.EXIT_ERROR
    # Rich can wrap inside the absolute path or between words on narrow CI consoles.
    assert "cases.jsonl:1:separateexact:orjson:answersfromjudgecriteria" in "".join(run.output.split())


@pytest.mark.parametrize("swallow", [False, True])
def test_judge_failure_blocks_promotion(tmp_path, monkeypatch, swallow):
    skill = tmp_path / "SKILL.md"
    body = "# Addition\nReturn only the decimal sum of the two supplied integers."
    skill.write_text("---\nname: addition\ndescription: Add integers.\n---\n" + body + "\n")
    data = tmp_path / "data"
    rows = [EvalExample(f"{i} + {i+1}", "Return the sum.") for i in range(12)]
    EvalDataset(train=rows[:2], val=rows[2:4], holdout=rows[4:]).save(data)

    def optimizer(name, metric, *args, **kwargs):
        def compile(student, trainset, **kwargs):
            if not swallow:
                metric(trainset[0], SimpleNamespace(output="answer"))
            # DSPy can convert a failed metric into a loss and continue search.
            with pytest.raises(ValueError):
                metric(trainset[0], SimpleNamespace(output="answer"))
            return student
        return SimpleNamespace(compile=compile)

    monkeypatch.setattr(cli, "_make_optimizer", optimizer)
    monkeypatch.setattr(cli.dspy.ChainOfThought, "forward", lambda self, **kw: SimpleNamespace(
        correctness="true", procedure_following=1, conciseness=1, feedback="ok"))
    CliRunner().invoke(cli.main, ["--skill", str(skill), "--metric", "judge", "--optimizer-model", "openai/refl",
        "--eval-model", "openai/task", "--eval-source", "golden", "--dataset-path", str(data),
        "--output-dir", str(tmp_path / "out")], catch_exceptions=False)
    metrics = json.loads(next(tmp_path.rglob("metrics.json")).read_text())
    assert metrics["status"] == "evaluation_failed"
    assert metrics["failure_stage"] == "optimization" and metrics["p_value"] is None
