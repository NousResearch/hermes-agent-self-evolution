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


def test_process_replay_preserves_both_arms_and_counts_ambiguous_handles():
    import hashlib
    import json
    import pytest
    from tests.skills.replay_process_handles import replay

    target = "proc_abcde0123456"
    gold = dict(action="poll", session_id=target)
    case = ("process_manage", "Poll " + target, gold, "prompt")
    digest = hashlib.sha256(json.dumps(case).encode()).hexdigest()
    rows = [dict(model="m", index=0, arm=arm, rep=0, sha=digest, verified=True, error=None,
                 calls=[dict(model="m", reason="stop")], output=json.dumps(dict(gold, session_id=sid)))
            for arm, sid in enumerate([target, "abcd"])]
    assert replay([case], [target], rows, "m")["direct"] == {"total": 1, "literal": 0, "resolved": 1}
    report = replay([case], [target, "proc_abcdffff1234"], rows, "m")
    assert report["baseline"] == {"total": 1, "literal": 1, "resolved": 1}
    assert report["direct"]["resolved"] == 0
    failed = [rows[0], dict(rows[1], error="parse")]
    assert replay([case], [target], failed, "m")["direct"] == {"total": 1, "literal": 0, "resolved": 0}
    for invalid in (rows[:1], rows + rows[:1], [rows[0], dict(rows[1], sha="wrong")],
                    [rows[0], dict(rows[1], output=None)], [rows[0], dict(rows[1], output=gold)],
                    [rows[0], dict(rows[1], rep=False)], [rows[0], dict(rows[1], calls=[{}])],
                    [rows[0], dict(rows[1], calls=[dict(model="other", reason="stop")])]):
        with pytest.raises(ValueError):
            replay([case], [target], invalid, "m")


def test_process_receipt_rejects_duplicate_metadata():
    import pytest
    from tests.skills.replay_process_handles import _receipt

    for line in ('{"verified":false,"verified":true}', '{"calls":[{"model":"other","model":"m"}]}'):
        with pytest.raises(ValueError, match="Duplicate"):
            _receipt(line)
