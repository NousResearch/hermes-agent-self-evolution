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
