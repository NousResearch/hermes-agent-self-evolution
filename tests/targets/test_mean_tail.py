"""Exact and fallback paths for the paired scenario mean gate."""
import math
from fractions import Fraction
from itertools import product

from evolution.core.stats import paired_permutation_pvalue
from evolution.targets.gate import _mean_tail


def test_both_sides_of_the_cutoff():
    for partial, full, x, y in [(5, 52, 1, 33), (12, 46, 0, 32)]:
        changes = [1]*x + [-1]*(partial-x) + [2]*y + [-2]*(full-y)
        expected = sum(math.comb(partial, a) * math.comb(full, b)
                       for a in range(partial+1) for b in range(full+1) if a+2*b >= x+2*y) / 2**len(changes)
        for order in (changes, changes[::-1]):
            before = [Fraction(max(-v, 0), 2) for v in order]
            after = [Fraction(max(v, 0), 2) for v in order]
            assert _mean_tail(before, after) == expected


def test_ties_and_both_signs():
    for ds in product((-2, -1, 0, 1, 2), repeat=4):
        hits = sum(sum(i*j for i, j in zip(ds, signs)) >= sum(ds) for signs in product((-1, 1), repeat=4))
        assert _mean_tail([0]*4, [Fraction(d, 3) for d in ds]) == hits / 16


def test_improving_one_row_cannot_lose_significance_on_a_small_grid():
    deltas = [-7, 10, -10, 3, -1, 10, -7, 0, -1, 7, -1, 10, 10, 7, 10, -6, 10, 10]
    before = [Fraction(max(-d, 0), 10) for d in deltas]
    for wins, expected in [(0, 0.04961395263671875), (1, 0.047573089599609375)]:
        deltas[7] = wins
        after = [b + Fraction(d, 10) for b, d in zip(before, deltas)]
        assert _mean_tail(before, after) == _mean_tail(before[::-1], after[::-1]) == expected


def test_group_scale_and_direction_do_not_change_exact_eligibility():
    # Two blocks of 112 changes of magnitude 1 and 3. Count the short tail directly.
    from math import comb
    effects = [-3]*50 + [3]*62 + [-1]*46 + [1]*66
    for sign, limit in ((1, 196), (-1, 252)):
        expected = sum(comb(112, i) * comb(112, j) for i in range(113) for j in range(113)
                       if i + 3*j <= limit) / 2**224
        for unit in (Fraction(2, 11), Fraction(3, 11), Fraction(1, 4097)):
            ds = [sign * unit * d for d in effects]
            assert _mean_tail([0]*224, ds) == _mean_tail([0]*224, ds[::-1]) == expected


def test_other_magnitudes_keep_the_shared_grader():
    for ds in ([Fraction(4096, 4097), -1]*11, [1000, -999, 3]*100, [1]+[2]*260+[-2]*252):
        assert _mean_tail([0]*len(ds), ds) == paired_permutation_pvalue([0]*len(ds), ds)
