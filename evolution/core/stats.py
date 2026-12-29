"""Small, dependency-free statistics for comparing baseline vs evolved scores."""

import itertools
import math
import random
from bisect import bisect_right
from numbers import Integral
from typing import Sequence


def _subset_sums(weights: list[int]) -> list[int]:
    sums = [0]
    for weight in weights:
        sums += [s + weight for s in sums]
    return sums


def paired_permutation_pvalue(
    baseline: Sequence[float],
    evolved: Sequence[float],
    *,
    exact_max_n: int = 16,
    samples: int = 20_000,
    seed: int = 0,
) -> float:
    """One-sided p-value that ``evolved`` scores higher than ``baseline``.

    Paired sign-flip randomization test on per-example differences: under
    the null hypothesis each difference is equally likely to have either
    sign. Unanimous changes have an exact tail regardless of magnitude.
    For up to 8192 nonzero differences of equal magnitude, count
    the exact binomial tail (floored at the smallest positive float).
    Otherwise enumerate up to ``exact_max_n`` non-zero differences and use
    seeded Monte Carlo above that. Returns 1.0 when there is no evidence
    (no pairs, or every difference is zero).

    With tiny holdout sets the smallest attainable p-value is 2**-n, so a
    3-example holdout can never reach p < 0.05 — that is the honest answer,
    not a bug: grow the holdout set to make claims.
    """
    if len(baseline) != len(evolved):
        raise ValueError("baseline and evolved must be the same length")
    if not all(math.isfinite(v) for v in itertools.chain(baseline, evolved)):
        raise ValueError("paired scores must be finite")
    # Widen fixed-width integer scalars before subtracting. An unsigned
    # 1 -> 0 loss would otherwise wrap to a large positive change.
    diffs = []
    for b, e in zip(baseline, evolved):
        if isinstance(b, Integral) and isinstance(e, Integral):
            b, e = int(b), int(e)
        if e != b:
            diffs.append(e - b)
    if not diffs:
        return 1.0
    if not math.isfinite(sum(map(abs, diffs))):
        raise ValueError("paired score differences must have finite total magnitude")
    n = len(diffs)
    # The observed sum is an endpoint. Only the all-positive assignment
    # attains the maximum; every assignment reaches at least the minimum.
    if all(d > 0 for d in diffs):
        return max(math.ldexp(1.0, -n), math.ulp(0.0))
    if all(d < 0 for d in diffs):
        return 1.0
    magnitude = abs(diffs[0])
    if n <= 8192 and all(abs(d) == magnitude for d in diffs):
        # k wins score (2*k - n) * magnitude. Count the shorter tail by
        # recurrence, bounding bigint work and avoiding float underflow.
        wins = sum(d > 0 for d in diffs)
        total = 1 << n
        term = 1
        tail = 0
        for i in range(min(wins, n - wins + 1)):
            tail += term
            term = term * (n - i) // (i + 1)
        hits = tail if wins > n // 2 else total - tail
        return max(hits / total, math.ulp(0.0))

    # Compare represented changes exactly, even after cancellation. Binary floats
    # have power-of-two denominators; integer scalars need no conversion to float.
    ratios = [(int(d), 1) if isinstance(d, Integral) else d.as_integer_ratio() for d in diffs]
    scale = math.lcm(*(den for _, den in ratios))
    weights = [num * (scale // den) for num, den in ratios]
    observed = sum(weights)
    abs_diffs = [abs(w) for w in weights]

    if n <= exact_max_n:
        # Flipping a subset from all-positive subtracts twice its weight.
        # Count every subset (including ties) without enumerating its Cartesian
        # product. Bound the lists even if a caller raises the exact cutoff.
        if n <= 24:
            limit = (sum(abs_diffs) - observed) // 2
            mid = n // 2
            right = sorted(_subset_sums(abs_diffs[mid:]))
            hits = sum(bisect_right(right, limit - s) for s in _subset_sums(abs_diffs[:mid]))
            return hits / 2**n
        hits = 0
        for signs in itertools.product((1, -1), repeat=n):
            if sum(s * d for s, d in zip(signs, abs_diffs)) >= observed:
                hits += 1
        return hits / 2 ** n

    rng = random.Random(seed)
    hits = 0
    for _ in range(samples):
        total = sum(d if rng.random() < 0.5 else -d for d in abs_diffs)
        if total >= observed:
            hits += 1
    # +1 smoothing keeps a Monte Carlo estimate from ever reporting exactly 0.
    return (hits + 1) / (samples + 1)
