from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evolution.core.dataset_builder import EvalDataset, EvalExample
from evolution.core.fitness import make_skill_metric
from evolution.core.stats import paired_permutation_pvalue
from evolution.skills.evolve_skill import EvolutionError, _holdout_units, _means, _score_holdout


@pytest.mark.parametrize("last, expected_p", [((2, 3), 4 / 64), ((0, 2), 3 / 64)])
def test_keyword_holdout_counts_equal_gains_as_ties(last, expected_p):
    metric = make_skill_metric(holdout=True)
    gold = SimpleNamespace(expected_behavior="alpha bravo charlie")
    scores = [metric(gold, SimpleNamespace(output=text))
              for text in ("nothing", "alpha", "alpha bravo", "alpha bravo charlie")]
    pairs = [(0, 1), (0, 2), (0, 2), (0, 2), (1, 0), last]
    baseline, candidate = zip(*[(scores[a], scores[b]) for a, b in pairs])
    assert paired_permutation_pvalue(baseline, candidate) == expected_p


def test_grouped_binary_scores_keep_equal_thirds_tied():
    # One loss and five gains. Any of three one-hit changes can be the loss
    # without changing the total; the all-positive pattern also qualifies.
    pairs = [(0, 1), (0, 2), (0, 2), (0, 2), (1, 0), (2, 3)]
    units = [i for i in range(len(pairs)) for _ in range(3)]
    baseline, candidate = (
        _means(units, [float(j < pair[arm]) for pair in pairs for j in range(3)])
        for arm in (0, 1)
    )
    assert paired_permutation_pvalue(baseline, candidate) == 4 / 64


def test_holdout_pairs_calls_without_reordering_scores():
    from evolution.skills import evolve_skill as cli
    rows = [EvalExample(str(i), 'ok', group=str(i % 8)) for i in range(16)]
    units = _holdout_units(EvalDataset(holdout=rows))
    calls = []

    def arm(label):
        def predict(task_input):
            calls.append((label, int(task_input)))
            return SimpleNamespace(output=str((int(task_input) + label) / 16))
        return predict

    def metric(ex, pred):
        return float(pred.output)

    baseline, candidate, order = cli._score_pairs(arm(0), arm(1), rows, metric, units, seed=0)
    assert baseline == [i / 16 for i in range(16)]
    assert candidate == [(i+1) / 16 for i in range(16)]
    assert len(calls) == 32 and set(order) == {0, 1}
    for i, (a, b) in enumerate(zip(calls[::2], calls[1::2])):
        assert a == (order[i], i) and b == (1-order[i], i)
    assert order[:8] == order[8:]


def test_incomplete_evidence():
    example = EvalExample("invoice", "summary")
    with pytest.raises(EvolutionError, match="blank"):
        _score_holdout(lambda **kw: SimpleNamespace(output="  "), [example], make_skill_metric(None))


def test_duplicate_votes():
    rows = [EvalExample("Summarize my invoice" + suffix, "summary", group=str(i))
            for i, suffix in enumerate(("", "!", "?", ".", "..."))]
    with pytest.raises(EvolutionError, match="Repeated"):
        _holdout_units(EvalDataset(holdout=rows))


def test_invalid_scores():
    for value in [float("nan"), float("inf"), -float("inf")]:
        with pytest.raises(ValueError, match="finite"):
            paired_permutation_pvalue([0], [value])


def test_conversation_is_one_vote_not_six():
    ds = EvalDataset(holdout=[EvalExample(str(i), 'ok', group='session') for i in range(6)])
    units = _holdout_units(ds)
    assert paired_permutation_pvalue([0]*6, [1]*6) < 0.05
    assert paired_permutation_pvalue(_means(units, [0]*6), _means(units, [1]*6)) == 0.5
    ds.train.append(EvalExample('other', 'ok', group='session'))
    with pytest.raises(EvolutionError, match='conversation'):
        _holdout_units(ds)
    ds.train = [EvalExample('  1 ', 'different')]
    with pytest.raises(EvolutionError, match='Repeated'):
        _holdout_units(ds)


def test_partial_holdout_never_turns_into_a_zero_or_proxy():
    example = EvalExample('task', 'rubric')
    judge = Mock()
    judge.score.side_effect = TimeoutError
    metric = make_skill_metric(judge)
    for module in [Mock(side_effect=TimeoutError), Mock(return_value=SimpleNamespace(output='rubric'))]:
        with pytest.raises(TimeoutError):
            _score_holdout(module, [example], metric)


def test_judge_holdout_preserves_decimal_ties_through_grouping_and_sign_flips():
    from evolution.core.fitness import FitnessScore

    def scores(*rows):
        judge = Mock()
        judge.score.side_effect = [FitnessScore(*row) for row in rows]
        metric = make_skill_metric(judge, holdout=True)
        return _score_holdout(lambda **kw: SimpleNamespace(output="ok"),
                              [EvalExample(str(i), "rubric") for i in range(len(rows))], metric)

    # Both rubrics score 0.08. Four wins and a tie cannot reach p < 0.05.
    baseline = scores(*([(0.5,) * 3] * 4), (0, 0.2, 0.1))
    candidate = scores(*([(0.6,) * 3] * 4), (0, 0, 0.4))
    assert paired_permutation_pvalue(baseline, candidate) == 1 / 16
    # Five gains of 0.1 and one loss of 0.1, including one two-turn unit.
    units = [0, 0, 1, 2, 3, 4, 5]
    base = scores(*[(x,) * 3 for x in [0, 0.2, 0.1, 0.1, 0.1, 0.1, 0.3]])
    new = scores(*[(0.2,) * 3] * 7)
    assert paired_permutation_pvalue(_means(units, base), _means(units, new)) == 7 / 64
    assert scores((0, 0, 1e-16))[0] > 0


@pytest.mark.parametrize("overlap", [False, True])
def test_split_overlap_warning_is_private_and_advisory(tmp_path, capsys, overlap):
    from evolution.skills import evolve_skill as cli

    path = tmp_path / "SKILL.md"
    path.write_text("---\nname: manual\ndescription: docs\n---\n\nReview the saved records.")
    root = "private_marker review all archived deployment logs for the latest configuration change on staging"
    data = tmp_path / "data"
    # A small dataset stops after preflight, before any model call.
    EvalDataset(train=[EvalExample(root, "review")], val=[EvalExample(root + " please", "review")],
                holdout=[EvalExample(root + " now" if overlap else "unrelated task", "review")]).save(data)
    result = cli.evolve(str(path), eval_source="golden", dataset_path=str(data),
                        optimizer_model="openai/opt", eval_model="openai/task")
    assert result["status"] == "too_few_examples"
    output = capsys.readouterr().out
    assert "private_marker" not in output
    assert "train/val: 1" in output
    assert f"train/holdout: {int(overlap)}" in output
    assert "val/holdout: 0" in output
