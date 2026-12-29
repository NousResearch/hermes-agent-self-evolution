"""Paired outcome audit. Reads only arrays of lengths, never session text.

Run against a frozen report from evolution.code.summary. Output is aggregate.
"""

import argparse
import json
import random
from pathlib import Path

from evolution.code.search import digest, synthesize
from evolution.code.summary import CASES, PROGRAMS, check, contract, run


def _verified_program(report):
    # Recompute the pinned winner once per replay, not once per share. No Lean invocation.
    pinned = Path(__file__).with_name('challenge.sha256').read_text(encoding="utf-8").strip()
    if (not isinstance(report, dict) or report.get('status') != 'model_proved_python_sampled'
            or report.get('challenge') != pinned or not isinstance(report.get('program'), (list, tuple))):
        raise ValueError('expected a matching verified search report')
    winner = synthesize(PROGRAMS, CASES, check, contract=contract(), expected=pinned, budget=20000)
    if winner['status'] != 'candidate' or digest(report['program']) != digest(winner['program']):
        raise ValueError('report does not match the frozen search winner')
    return winner['program']


def paired(report, batches, share, ceiling=24000, floor=2000):
    """Compare against equal shares on the same batches; fail on a regression."""
    return _paired(_verified_program(report), batches, share, ceiling, floor)


def _paired(program, batches, share, ceiling=24000, floor=2000):
    if not 0 < floor <= share <= ceiling:
        raise ValueError("invalid share")
    rescued = losses = ties = before = after = full = batches_helped = 0
    for xs in batches:
        if not xs or any(type(x) is not int or x < 1 for x in xs):
            raise ValueError("expected positive integer lengths")
        case = (share, max(share, min(ceiling, max(xs))), xs)
        if check(program, case) is not None:
            raise ValueError("failed replay obligation")
        cap = share if share == floor else run(program, case)
        batches_helped += any(share < x <= cap for x in xs)
        for x in xs:
            before += min(x, share)
            after += min(x, cap)
            full += x <= share
            rescued += share < x <= cap
            losses += cap < x <= share
            ties += (x <= share) == (x <= cap)
    if losses or not ties + rescued:
        raise ValueError("regression or empty replay")
    return dict(share=share, rescued=rescued, regressions=losses, ties=ties,
                batches_helped=batches_helped, original_full=full, before=before, after=after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--lengths', type=Path, help='trusted local JSON list of batches of positive lengths')
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding='utf-8'))
    program = _verified_program(report)
    rng = random.Random(2026)
    if args.lengths:
        batches = json.loads(args.lengths.read_text(encoding='utf-8'))
    else:
        batches = [[rng.randint(1, 30000) for _ in range(rng.randint(2, 15))] for _ in range(1000)]
    print(json.dumps([_paired(program, batches, s) for s in (2000, 2004, 3000, 4000, 6000, 8000, 12000, 24000)], indent=2))


if __name__ == '__main__':
    main()
