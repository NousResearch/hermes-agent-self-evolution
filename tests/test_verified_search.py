import shutil
import pytest

from evolution.code.search import synthesize
from evolution.code.summary import CASES, PROGRAMS, Path, certify, check, contract, run


def test_challenge_replay_and_failure_modes():
    pinned = Path(__file__).parents[1].joinpath('evolution/code/challenge.sha256').read_text().strip()
    args = dict(expected=pinned, contract=contract())
    with pytest.raises(ValueError, match='changed'):
        synthesize(PROGRAMS, CASES[1:], check, budget=20000, **args)
    assert synthesize(PROGRAMS, CASES, check, budget=1, **args)['status'] == 'exhausted'
    report = synthesize(PROGRAMS, CASES, check, budget=20000, **args)
    for failure in report['failures']:
        assert check(failure['program'], CASES[failure['case']]) == failure['reason']
    for s, u, xs in CASES:
        assert run(report['program'], (s, u, xs)) == max(
            c for c in range(s, u + 1) if sum(min(c, x) for x in xs) <= s * len(xs))


@pytest.mark.skipif(not shutil.which('lean'), reason='optional Lean 4.36 toolchain')
def test_kernel_and_python_disagreement():
    certify(PROGRAMS[-1], 'lean', CASES)
    with pytest.raises(ValueError, match='disagreement'):
        certify(PROGRAMS[0], 'lean', CASES)
