import pytest

from evolution.verification.placement import separate


def test_split_identical_calibration_signals_by_observed_call_context():
    rows = {k: {"a": k, "b": k, "c": "same", "d": k} for k in "12"}
    traces = {"a": {"site:file"}, "b": {"site:folder"}, "c": set(), "d": {"site:file"}}
    assert separate(rows, coverage=traces, required={"c"})[0] == ("c", "a", "b")
    assert separate(rows, coverage={**traces, "d": {"site:file", "site:folder"}})[0] == ("d",)
    with pytest.raises(ValueError):
        separate(rows, coverage={"a": {"site:file"}})


def test_preserve_both_stable_and_changed_examples_in_each_context():
    rows = {k: {"a": k, "b": "same", "c": k} for k in "12"}
    traces = {"a": {"file"}, "b": {"folder"}, "c": {"folder"}}
    assert separate(rows, coverage=traces, stratify=True)[0] == ("a", "b", "c")
    with pytest.raises(ValueError):
        separate(rows, stratify=True)
