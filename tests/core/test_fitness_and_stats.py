"""Tests for the GEPA-compatible metric and the holdout significance test."""

import math

import dspy
import pytest

from evolution.core.fitness import _parse_score, make_skill_metric
from evolution.core.stats import paired_permutation_pvalue


def test_metric_returns_feedback_for_gepa_and_float_otherwise():
    metric = make_skill_metric()  # heuristic, no LLM
    gold = dspy.Example(task_input="t", expected_behavior="mentions rollback plan").with_inputs("task_input")
    pred = dspy.Prediction(output="Here is the rollback plan.")
    assert isinstance(metric(gold, pred), float)
    fb = metric(gold, pred, None, "predictor.predict", None)
    assert isinstance(fb, dspy.Prediction) and fb.score == metric(gold, pred) and fb.feedback


@pytest.mark.parametrize("raw,expected", [(0.7, 0.7), ("0.8", 0.8), ("8/10", 0.8), ("85%", 0.85), ("9", 0.9), ("n/a", 0.5)])
def test_parse_score_normalizes(raw, expected):
    assert _parse_score(raw) == pytest.approx(expected)


def test_pvalue_is_exact_and_honest():
    assert paired_permutation_pvalue([0.5] * 5, [0.6] * 5) == pytest.approx(1 / 32)
    assert paired_permutation_pvalue([0.5] * 3, [0.9] * 3) == pytest.approx(1 / 8)  # can't reach 0.05
    assert paired_permutation_pvalue([0.4, 0.6], [0.4, 0.6]) == 1.0  # identical => no evidence


def test_binary_gate_is_exact_at_the_decision_boundary():
    # 56 wins, 39 losses, two ties: the one-sided tail is just above .05.
    expected = sum(math.comb(95, k) for k in range(56, 96)) / 2**95
    assert expected > .05
    for seed in (0, 1, 2, 3):
        assert paired_permutation_pvalue(
            [0] * 56 + [1] * 39 + [0, 1], [1] * 56 + [0] * 39 + [0, 1], seed=seed
        ) == expected
