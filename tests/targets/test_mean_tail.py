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


def test_other_magnitudes_keep_the_shared_grader():
    for ds in ([1, -3]*11, [1, -2, 3]*7, [1]+[2]*260+[-2]*252):
        assert _mean_tail([0]*len(ds), ds) == paired_permutation_pvalue([0]*len(ds), ds)
