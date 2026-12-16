import pytest

from evolution.verification.placement import separate


def test_select_minimal_outcome_witnesses_and_retain_indistinguishable_variants():
    rows = {k: {"a": str(i // 2), "b": str(i % 2), "c": str(i % 2)}
            for k, i in zip("ABCDE", [0, 1, 2, 3, 3])}
    assert separate(rows) == (("a", "b"), (("A",), ("B",), ("C",), ("D", "E")))
    with pytest.raises(ValueError):
        separate({**rows, "F": {"a": "0"}})


def test_preserve_required_consumer_even_if_its_signal_is_redundant():
    rows = {k: {"file": k, "folder": k, "history": "same"} for k in "AB"}
    assert separate(rows, required={"folder", "history"})[0] == ("folder", "history")
    with pytest.raises(ValueError):
        separate(rows, required={"unknown"})
