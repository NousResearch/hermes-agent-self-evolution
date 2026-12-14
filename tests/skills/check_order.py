"""Stress the holdout schedule with a known zero-effect time trend."""
from types import SimpleNamespace
from math import comb

from evolution.core.dataset_builder import EvalExample
from evolution.core.stats import paired_permutation_pvalue
from evolution.skills.evolve_skill import _score_holdout, _score_pairs


def replay(n, seed, trend, blocked=False):
    rows = [EvalExample(str(i), 'ok') for i in range(n)]
    clock = iter(range(2*n))

    def same_arm(task_input):
        tick = next(clock)
        return SimpleNamespace(output=str(int(tick >= n) if trend == 'step' else tick % 2))

    def score(ex, pred):
        return int(pred.output)

    if blocked:
        a = _score_holdout(same_arm, rows, score)
        b = _score_holdout(same_arm, rows, score)
    else:
        a, b, _ = _score_pairs(same_arm, same_arm, rows, score, list(range(n)), seed)
    assert next(clock, None) is None
    return paired_permutation_pvalue(a, b)


if __name__ == '__main__':
    n, trials = 16, 10000
    for trend in ('step', 'alternating'):
        print(trend, 'blocked p', replay(n, 0, trend, True),
              'paired rejections', sum(replay(n, seed, trend) < .05 for seed in range(trials)), '/', trials)
    # Under a position-only effect, independent fair swaps imply Bin(n, 1/2).
    tails = [sum(comb(n, j) for j in range(k, n+1)) / 2**n for k in range(n+1)]
    print('exact alternating rejection probability', max(p for p in tails if p < .05))
