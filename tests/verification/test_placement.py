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


def test_failure_order_keeps_both_directions_even_with_pinned_probes():
    rows = {"parent": {"a": "F", "b": "P"}, "edit": {"a": "P", "b": "F"}}
    assert separate(rows)[0] == ("a",)  # distinguishes them but hides the regression
    assert separate(rows, required={"a"}, preserve_failures=True)[0] == ("a", "b")
    with pytest.raises(ValueError, match="P or F"):
        separate({**rows, "bad": {"a": "P", "b": "?"}}, preserve_failures=True)


def test_failure_order_keeps_a_shared_failure_and_consumer_coverage():
    rows = {k: {"a": "F", "b": "F", "c": "P"} for k in "AB"}
    coverage = {"a": set(), "b": set(), "c": {"folder"}}
    assert separate(rows, coverage=coverage, preserve_failures=True) == (("a", "c"), (("A", "B"),))
    assert separate({k: {"a": "P"} for k in "AB"}, preserve_failures=True)[0] == ()
