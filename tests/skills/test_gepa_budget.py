"""Run the installed DSPy and GEPA against the skill optimizer's budget. No model is used."""

import random

import dspy
import pytest
from click.testing import CliRunner

from evolution.core.config import EvolutionConfig
from evolution.core.dataset_builder import EvalDataset, EvalExample
from evolution.skills import evolve_skill as cli
from evolution.skills.gepa_budget import MERGE_SAMPLE, GepaBudget


class Rules(dspy.Module):
    """Task n passes when either instruction contains rule n % 5. Tasks in ``broken`` raise."""

    def __init__(self, broken=(), parts=1):
        super().__init__()
        self.a = dspy.Predict(dspy.Signature("task_input -> output", "start"))
        if parts == 2:
            self.b = dspy.Predict(dspy.Signature("task_input -> output, note", "start"))
        self.broken = broken

    def forward(self, task_input):
        n = int(task_input)
        if n in self.broken:
            raise RuntimeError("task failed")
        predictors = [p for _, p in self.named_predictors()]
        text = " ".join(p.signature.instructions for p in predictors)
        out = dspy.Prediction(output="yes" if f"rule{n % 5}" in text else "no", note="")
        if dspy.settings.trace is not None:
            dspy.settings.trace.extend((p, {"task_input": task_input}, out) for p in predictors)
        return out


def _examples(numbers):
    return [dspy.Example(task_input=str(n), expected_behavior="yes").with_inputs("task_input") for n in numbers]


def _run(tmp_path, n_train, n_val, iterations=1, *, limit=None, broken=(), parts=1, seed=0, metric=None, threads=1):
    budget = GepaBudget(iterations, n_train, n_val)
    if limit is not None:
        budget.limit = limit
    steps, events = [], []

    def score(gold, pred, trace=None, pred_name=None, pred_trace=None):
        value = float(pred.output == "yes")
        return dspy.Prediction(score=value, feedback="x") if pred_name else value

    rng = random.Random(seed)

    def propose(candidate, reflective_dataset, components_to_update):
        steps.append(1)
        if parts == 2:  # replacing rules creates sibling trade-offs, which GEPA can merge
            return {name: " ".join(f"rule{r}" for r in rng.sample(range(5), 2)) for name in components_to_update}
        rule = (seed + len(steps)) % 5
        return {name: f"{candidate[name]} rule{rule}" for name in components_to_update}

    class Events:
        def on_merge_attempted(self, event):
            events.append(("attempted", budget.report()["evaluations_charged"]))

        def on_merge_accepted(self, event):
            events.append(("accepted", budget.report()["evaluations_charged"]))

    config = EvolutionConfig(hermes_agent_path=tmp_path)
    config.iterations, config.seed, config.num_threads = iterations, seed, threads
    opt = cli._make_optimizer("gepa", metric or score, config, None, None, tmp_path / "logs",
                              proposer=propose, budget=budget)
    opt.gepa_kwargs["callbacks"] = [Events()]
    opt.compile(Rules(broken, parts), trainset=_examples(range(n_train)),
                valset=_examples(range(100, 100 + n_val)) or None)
    return budget, len(steps), events


@pytest.mark.parametrize("n_train, n_val", [(10, 5), (5, 20), (16, 16), (2, 2), (8, 0)])
@pytest.mark.parametrize("iterations", [2, 3, 10])
def test_search_stays_inside_the_unchanged_limit(tmp_path, n_train, n_val, iterations):
    budget, proposals, _ = _run(tmp_path, n_train, n_val, iterations)
    report = budget.report()
    assert report["evaluation_limit"] == iterations * (n_train + n_val)
    assert report["evaluations_charged"] <= report["evaluation_limit"]
    assert report["evaluations_charged"] == report["metric_calls"]["scoring"]  # no case failed here
    if budget.limit >= budget.minimum:
        assert proposals


@pytest.mark.parametrize("n_train, n_val", [(10, 5), (5, 20), (2, 2), (8, 0)])
def test_minimum_is_exactly_enough_for_one_proposal(tmp_path, n_train, n_val):
    minimum = GepaBudget(1, n_train, n_val).minimum
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    budget, proposals, _ = _run(tmp_path / "a", n_train, n_val, limit=minimum)
    assert proposals == 1 and budget.report()["evaluations_charged"] <= minimum
    budget, proposals, _ = _run(tmp_path / "b", n_train, n_val, limit=minimum - 1)
    assert proposals == 0 and budget.report()["evaluations_charged"] == (n_val or n_train)


@pytest.mark.parametrize("seed", [5, 7])  # seeds whose search really merges
def test_merge_fits_the_reserve_at_its_boundary(tmp_path, seed):
    def run(limit):
        path = tmp_path / str(limit)
        path.mkdir()
        budget, _, events = _run(path, 10, 10, limit=limit, parts=2, seed=seed)
        report = budget.report()
        assert report["evaluations_charged"] == report["metric_calls"]["scoring"] <= limit
        return budget, events

    budget, events = run(200)
    start = next(used for kind, used in events if kind == "accepted") - MERGE_SAMPLE - 10
    # Just enough for a whole iteration: the merge runs and stays inside.
    assert "accepted" in [kind for kind, _ in run(start + budget.reserve)[1]]
    # One fewer would still fit this merge, but not the edit GEPA may try instead.
    assert "accepted" not in [kind for kind, _ in run(start + budget.reserve - 1)[1]]


@pytest.mark.parametrize("threads", [1, 4])
def test_failed_tasks_are_charged_but_never_scored(tmp_path, threads):
    budget, _, _ = _run(tmp_path, 10, 5, 3, broken={100, 101}, threads=threads)
    report = budget.report()
    assert report["evaluations_charged"] <= report["evaluation_limit"]
    assert report["metric_calls"]["scoring"] < report["evaluations_charged"]
    assert report["metric_calls"]["feedback"] > 0  # repeats the limit does not cover


def test_raised_metric_calls_are_reported(tmp_path):
    def broken_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        raise ValueError("no score")

    budget, proposals, _ = _run(tmp_path, 10, 5, limit=16, metric=broken_metric)
    assert proposals == 0
    assert budget.report()["metric_calls"] == {"scoring": 8, "feedback": 0, "raised": 8}
    assert budget.report()["evaluations_charged"] == 8


def test_report_before_the_baseline_finishes():
    assert GepaBudget(2, 10, 5).report()["evaluations_charged"] is None


@pytest.mark.parametrize("optimizer, iterations, refused", [("gepa", 1, True), ("gepa", 2, False), ("mipro", 1, False)])
def test_cli_refuses_a_limit_without_room_for_one_edit(tmp_path, monkeypatch, optimizer, iterations, refused):
    skill = tmp_path / "SKILL.md"
    skill.write_text("---\nname: manual\ndescription: docs\n---\n\nFollow the instructions carefully.")
    rows = [EvalExample(f"case {i}", "ok") for i in range(12)]
    EvalDataset(train=rows[:4], val=rows[4:8], holdout=rows[8:]).save(tmp_path / "data")
    roles = []

    def stop(self, role):
        roles.append(role)
        raise cli.EvolutionError("reached optimizer setup")

    monkeypatch.setattr(cli.ModelFactory, "lm", stop)
    result = CliRunner().invoke(cli.main, [
        "--skill", str(skill), "--eval-source", "golden", "--dataset-path", str(tmp_path / "data"),
        "--iterations", str(iterations), "--optimizer", optimizer, "--output-dir", str(tmp_path / "out"),
        "--eval-model", "openai/task", "--optimizer-model", "openai/refl"], catch_exceptions=False)
    text = " ".join(result.output.split())
    assert result.exit_code == cli.EXIT_ERROR and not (tmp_path / "out").exists()
    assert roles == ([] if refused else ["task"])
    assert ("allows 8 logical GEPA slots, but GEPA needs 14" in text) == refused
    assert ("Use --iterations 2 or more" in text) == refused
