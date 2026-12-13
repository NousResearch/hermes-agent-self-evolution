import pytest
from evolution.factory import search, replay


def test_archive_and_budget():
    calls = []
    def grade(x, task):
        calls.append((x, task))
        return None if sum(x) > 4 else abs(sum(x) - task)
    config = dict(radices=(3, 3, 3), baseline=(0, 0, 0), tasks=(3, 4, 5), budget=48, seed=23)
    result = search(grade, **config)
    assert len(calls) == len(set(calls)) == result['calls'] <= 48
    assert sum(result['winner']) in (3, 4)
    assert any(row['status'] == 'refuted' for row in result['history'])
    replay(result, grade, **config)
    result['calls'] += 1
    with pytest.raises(ValueError):
        replay(result, grade, **config)


def test_failed_grade_never_becomes_a_win():
    cfg = dict(radices=(3,), baseline=(0,), tasks=(1, 2), budget=6, seed=3)
    for bad in (None, float('nan'), -1, True):
        with pytest.raises(ValueError):
            search(lambda x, t: bad, **cfg)
    result = search(lambda x, t: 1 if x == (0,) else None, **cfg)
    assert result['winner'] == [0] and result['calls'] == 4
    with pytest.raises(TimeoutError):
        search(lambda x, t: 1 if not x[0] else fail(), **cfg)


def fail():
    raise TimeoutError
