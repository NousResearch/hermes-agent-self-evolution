"""Run python -m tests.core.check_spending. Independent enumeration, no simulation."""
from itertools import product
from math import comb

from evolution.core.pair_gate import boundaries, tail


def operating_points(cuts, q):
    # Enumerate three independent 10-trial blocks, stop at first pass.
    probs = [comb(10, i) * q**i * (1-q)**(10-i) for i in range(11)]
    power = expected = 0.0
    for a, b, c in product(range(11), repeat=3):
        mass = probs[a] * probs[b] * probs[c]
        for n, wins, cutoff in zip((10, 20, 30), (a, a+b, a+b+c), cuts):
            expected += 10 * mass
            if wins >= cutoff:
                power += mass
                break
    return power, expected


if __name__ == '__main__':
    looks = [10, 20, 30]
    old = [next(k for k in range(n+1) if tail(n, k) <= .05/12) for n in looks]
    new = [k for k, _ in boundaries(looks, 4)]
    print(old, new)
    for q in (.5, .65, .7, .75, .8, .9):
        print(q, operating_points(old, q), operating_points(new, q))
    for mask in range(1, 1 << 10):
        looks = [i+1 for i in range(10) if mask & (1 << i)]
        for family in (1, 2, 4):
            cuts = list(boundaries(looks, family))
            for j, n in enumerate(looks, 1):
                count = sum(any(sum(bits[:m]) >= k for m, (k, _) in zip(looks[:j], cuts))
                            for bits in product((0, 1), repeat=n))
                assert count / 2**n == cuts[j-1][1]
                assert count * 20 * family * len(looks) <= j * 2**n
    print('All schedules through 10 clusters passed for family sizes 1, 2, 4.')
