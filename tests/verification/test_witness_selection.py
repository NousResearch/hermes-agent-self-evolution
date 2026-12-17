import pytest


def test_choose_distinct_faults_not_repeated_hits():
    from evolution.verification.witness_selection import select

    rows = {"a": [True, True, False], "b": [True, True, False], "c": [False, False, True]}
    assert select(rows, 2) == ["a", "c"]
    assert select(dict(reversed(list(rows.items()))), 1) == ["a"]
    assert select({"a": [False]}, 2) == []
    for bad in ({}, {"a": []}, {"a": [True], "b": [True, False]}, {"a": [1]}, {"a": [None]}):
        with pytest.raises(ValueError):
            select(bad, 1)
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            select(rows, bad)

def test_refine_preserves_every_observed_detection_not_just_the_count():
    from evolution.verification.witness_selection import refine

    rows = {"old": [True, False, False], "copy": [True, False, False],
            "more": [False, True, True]}
    assert refine(rows, ["old"]) == ["old"]
    assert refine(rows, ["old", "copy"]) == ["old", "more"]
    # The first swap turns a shared hit into an exclusive one. The second
    # candidate must not be allowed to discard it, even for a larger total.
    wide = {name: [i in indexes for i in range(129)] for name, indexes in {
        "a": {0, 65}, "b": {0, 127}, "c": {65, 128, 90}, "d": {127, 80},
    }.items()}
    assert refine(wide, ["a", "b"]) == ["c", "b"]
    for bad in ([], ["old", "old"], ["unknown"]):
        with pytest.raises(ValueError):
            refine(rows, bad)


def test_insertions_cross_existing_cases_without_permuting_the_seed():
    from evolution.verification.witness_selection import insertions

    seeds = [("batch", "reason"), ("call",), ("call",)]
    expected = {s[:i] + (event,) + s[i:] for s in seeds for i in range(len(s) + 1)
                for event in ("batch", "reason", "call")} - set(seeds)
    assert insertions(seeds, limit=len(expected)) == sorted(expected)
    assert insertions(seeds[::-1], limit=len(expected)) == sorted(expected)
    assert ("batch", "batch", "reason") in expected
    assert insertions([("a",), ("a", "a")], limit=1) == [("a", "a", "a")]


def test_insertions_refuse_partial_panels_and_malformed_cases():
    from evolution.verification.witness_selection import insertions

    for limit in (True, 0, 1, 1.5):
        with pytest.raises(ValueError):
            insertions([("a", "b")], limit=limit)
    for seeds in ([], [()], ["ab"], [(" ",)], [(None,)], [("a",), ([1],)]):
        with pytest.raises(ValueError):
            insertions(seeds, limit=10)
