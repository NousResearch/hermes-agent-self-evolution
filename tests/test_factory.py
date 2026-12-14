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


def test_mean_rank_keeps_small_gains_and_finite_extremes():
    cfg = dict(radices=(2,), baseline=(0,), tasks=(0, 1), budget=4, seed=12)
    for original, better in [((1, 2**53), (0, 2**53)), ((1e308, 1e308), (1e308, 9e307)),
                             ((1.0, 2.0**-55), (1.0, 0.0)), ((2, 0), (1, 1))]:
        def grade(genes, task):
            return (original, better)[genes[0]][task]

        result = search(grade, **cfg)
        assert result['winner'] == [1]
        replay(result, grade, **cfg)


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

def test_sparse_search_exhausts_only_legal_neighbors():
    cfg = dict(radices=(1, 3, 4), baseline=(0, 2, 1), tasks=(1,), budget=99, seed=3)
    for method in ('random', 'hill', 'archive', 'walk'):
        result = search(lambda x, t: 1, **cfg, method=method, radius=1)
        assert result['stop'] == 'exhaustive' and result['calls'] == 6
        assert all(sum(a != b for a, b in zip(row['genes'], cfg['baseline'])) <= 1
                   for row in result['history'])
        with pytest.raises(ValueError, match='replay mismatch'):
            replay(result, lambda x, t: 1, **cfg, method=method, radius=2)
    for bad in (True, 0, -1, 1.5):
        with pytest.raises(ValueError):
            search(lambda x, t: 1, **cfg, radius=bad)

def test_catalog_tie_uses_counts_not_display_accuracy():
    from evolution.factory.catalog import _select_method, _paired

    # Public catalog, seeds 0–3: rounded rates spuriously favor archive.
    hits = dict(random=[30, 31, 31, 32], archive=[31] * 4, walk=[30] * 4, hill=[30] * 4)
    assert _select_method(hits) == 'random'
    assert _paired(hits['random'], hits['archive'], 52)['mean_diff'] == 0
    hits['archive'][0] += 1
    assert _select_method(hits) == 'archive'

@pytest.mark.parametrize('seeds', [[5, 5], [-5, 5], [True], []])
def test_reject_repeated_rng_streams_before_loading_routing(seeds):
    from evolution.factory.catalog import develop
    with pytest.raises(ValueError, match='seed'):
        develop(None, None, None, seeds=seeds, policies=2)
