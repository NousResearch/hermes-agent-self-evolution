"""Tests for the GEPA-compatible metric and the holdout significance test."""

import math

import dspy
import numpy as np
import pytest

from evolution.core.fitness import _parse_score, make_skill_metric
from evolution.core.stats import paired_permutation_pvalue

@pytest.mark.parametrize("adapter", [dspy.ChatAdapter, dspy.JSONAdapter])
def test_judge_rejects_invalid_dimensions_before_numeric_coercion(adapter):
    import json

    from evolution.core.config import EvolutionConfig
    from evolution.core.fitness import JudgeSignature, LLMJudge

    judge = LLMJudge(EvolutionConfig(), lm=object())
    fields = dict(correctness=0, procedure_following=1, conciseness="0.75", feedback="ok")

    def predict(**kwargs):
        reply = (json.dumps(fields) if adapter is dspy.JSONAdapter else
                 "\n\n".join(f"[[ ## {k} ## ]]\n{v}" for k, v in fields.items()))
        parser = dspy.settings.adapter
        if adapter is dspy.ChatAdapter:
            parser = dspy.ChatAdapter()
        if adapter is dspy.JSONAdapter:
            parser = parser._make_json_adapter_fallback()
            reply = reply.replace('"RAW"', '1.00000000000000001')
        return dspy.Prediction(**parser.parse(JudgeSignature, reply))

    judge.judge = predict
    assert judge.score("task", "rubric", "answer").composite == pytest.approx(0.45)
    fields["conciseness"] = '"0.75"'
    assert judge.score("task", "rubric", "answer").composite == pytest.approx(0.45)
    for field in ("correctness", "procedure_following", "conciseness"):
        for bad in (True, False, "true", "false", "1.00000000000000001", "-1e-400", "NaN", "Infinity", "RAW"):
            prior = fields[field]
            fields[field] = bad
            with pytest.raises(ValueError):
                judge.score("task", "rubric", "answer")
            fields[field] = prior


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


@pytest.mark.parametrize("dtype, before, after", [
    (np.uint8, [1] * 5, [0] * 5),
    (np.int8, [127] * 5, [-128] * 5),
    (np.uint8, [0, 0, 2], [1, 1, 0]),
])
def test_paired_integer_arrays_match_python_scores(dtype, before, after):
    expected = paired_permutation_pvalue(before, after)
    with np.errstate(over="raise"):
        assert paired_permutation_pvalue(np.array(before, dtype), np.array(after, dtype)) == expected


def test_equal_family_effects_keep_the_same_exact_tail_at_half_scale():
    # One discordant task in each two-task family gives changes of +/-0.5.
    expected = sum(math.comb(37, k) for k in range(24, 38)) / 2**37
    assert expected < .05
    for seed in (0, 1):
        assert paired_permutation_pvalue(
            [0] * 24 + [.5] * 13 + [1], [.5] * 24 + [0] * 13 + [1], seed=seed
        ) == expected


def test_unanimous_unequal_gains_have_an_exact_tail_without_sampling():
    # Seventeen improvements cross the usual enumeration cutoff. Ties add no signs.
    base = [0] * 17 + [1]
    improved = [1 / 3, 2 / 3] * 8 + [1, 1]
    for seed in (0, 7):
        assert paired_permutation_pvalue(base, improved, seed=seed) == 2 ** -17
        assert paired_permutation_pvalue(improved, base, seed=seed) == 1.0
    assert paired_permutation_pvalue([0] * 1075, [1, 2] + [1] * 1073) == math.ulp(0.0)


def test_unequal_effects_still_use_their_magnitudes():
    # Two small wins cannot outweigh the one large loss in most flips.
    assert paired_permutation_pvalue([0, 0, 1], [.25, .25, 0]) == 5 / 8


def test_unequal_effects_keep_their_tail_when_units_change():
    baseline = [0] * 6
    gains = list(range(1, 7))
    tiny = [math.ldexp(x, -50) for x in gains]
    assert paired_permutation_pvalue(baseline, tiny) == 1 / 64
    opts = dict(exact_max_n=0, samples=251, seed=17)
    assert paired_permutation_pvalue(baseline, tiny, **opts) == paired_permutation_pvalue(
        baseline, gains, **opts
    )


def test_cancellation_keeps_a_small_win_distinct_from_a_tie():
    # Two large changes cancel. Only a positive middle term then reaches the observation.
    assert paired_permutation_pvalue([0, 0, 1], [1, 2.0**-54, 0]) == 4 / 8


def test_binary_gate_is_exact_at_the_decision_boundary():
    # 56 wins, 39 losses, two ties: the one-sided tail is just above .05.
    expected = sum(math.comb(95, k) for k in range(56, 96)) / 2**95
    assert expected > .05
    for seed in (0, 1, 2, 3):
        assert paired_permutation_pvalue(
            [0] * 56 + [1] * 39 + [0, 1], [1] * 56 + [0] * 39 + [0, 1], seed=seed
        ) == expected


def test_paired_tail_matches_all_short_binary_outcomes():
    from itertools import product

    # Independent oracle: enumerate the null outcomes, including tied pairs.
    for n in range(4):
        for changes in product((-1, 0, 1), repeat=n):
            baseline = [int(d < 0) for d in changes]
            evolved = [int(d > 0) for d in changes]
            hits = sum(sum(d * s for d, s in zip(changes, signs)) >= sum(changes)
                       for signs in product((-1, 1), repeat=n))
            assert paired_permutation_pvalue(baseline, evolved) == hits / 2**n, changes


def test_unequal_sign_tail_counts_repeated_sums_and_boundary_ties():
    from itertools import product

    # The two near-cancelling integers must not become a tie through float rounding.
    for weights in ((1, 1, 2, 3, 3), (2**54, 1, 2**54, 2), (2, 3, 5, 7, 11, 13)):
        outcomes = list(product(*[(w, -w) for w in weights]))
        totals = list(map(sum, outcomes))
        for changes in outcomes:
            expected = sum(t >= sum(changes) for t in totals) / len(totals)
            assert paired_permutation_pvalue([0] * len(changes), changes) == expected

    # One change outweighs the other 23 combined. The boundary includes ties.
    assert paired_permutation_pvalue([0] * 24, [24] + [-1] * 23, exact_max_n=24) == 0.5


def test_paired_tail_rejects_unpaired_inputs_and_never_rounds_to_zero():
    for left, right in (([0], []), ([], [0])):
        with pytest.raises(ValueError):
            paired_permutation_pvalue(left, right)
    # 2**-1075 rounds to zero without the documented floor.
    assert paired_permutation_pvalue([0] * 1075, [1] * 1075) == math.ulp(0.0)
