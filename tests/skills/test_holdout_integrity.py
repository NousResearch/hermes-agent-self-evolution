from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evolution.core.dataset_builder import EvalDataset, EvalExample
from evolution.core.fitness import make_skill_metric
from evolution.core.stats import paired_permutation_pvalue
from evolution.skills.evolve_skill import EvolutionError, _holdout_units, _means, _score_holdout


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
