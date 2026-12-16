import pytest

from evolution.verification.text_roundtrip import grade, roster


def test_identical_empty_outputs_are_failures_not_pair_agreement():
    rows = roster()
    assert len(rows) == len(set(rows)) == 1144
    results = {row: [] for row in rows}
    assert grade(results) == {"timestamp": 388, "file": 756}
    del results[rows[0]]
    with pytest.raises(ValueError):
        grade(results)
