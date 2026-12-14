from tests.skills import check_schema_transfer as bench


def test_transfer_gate_counts_requests_not_repetitions():
    results = {(rep, i): (0, 1) for rep in range(2) for i in range(24)}
    times = [(100, 80), (100, 80)]
    assert bench.verdict(results, times)['advance']
    assert not bench.verdict(results, [(100, 81), (100, 70)])['advance']
    for i in range(4):
        results[0, i] = (1, 0)
    results[1, 0] = (1, 0)
    result = bench.verdict(results, times)
    assert not result['advance'] and result['family_delta']['web_search'] == -2
    assert result['wins'] == 20 and result['losses'] == 1


def test_process_resolution_needs_the_visible_siblings():
    from evolution.core.process_outcome import assess

    target = 'proc_abcd01234567'
    other = 'proc_abcd12345678'
    gold = dict(action='poll', session_id=target)
    short = '{"action":"poll","session_id":"abcd"}'
    hit = assess(gold, short, [target])
    assert not hit.literal and hit.resolves_target
    assert not assess(gold, short, [target, other]).resolves_target
    assert assess(gold, short.replace('abcd', 'abcd0'), [target, other]).resolves_target
    assert not assess(gold, short.replace('abcd', 'abc'), [target]).resolves_target
    assert not assess(gold, short.replace('abcd', other), [target, other]).resolves_target
    assert assess(gold, short.replace('abcd', target), [target, other]).literal


def test_resolution_cannot_repair_invalid_arguments_or_missing_fixtures():
    import pytest
    from evolution.core.process_outcome import assess

    target = 'proc_abcde1234567'
    gold = dict(action='log', session_id=target, limit=1)
    for raw in ('', '[]', '{"action":"log","session_id":"abcd","limit":true}',
                '{"action":"log","session_id":"abcd","limit":1,"limit":1}',
                '{"action":"log","session_id":"abcd","limit":1,"extra":1}',
                '{"action":"kill","session_id":"abcd","limit":1}'):
        assert not assess(gold, raw, [target]).resolves_target
    with pytest.raises(ValueError):
        assess(gold, '', [])
    with pytest.raises(ValueError):
        assess(dict(gold, action='kill'), '', [target])
