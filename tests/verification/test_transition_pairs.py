import pytest

from evolution.verification.placement import transition_pairs


def test_pin_both_sides_without_crossing_domains_or_gaps():
    axis = {"a": ("number", 59), "b": ("number", 60), "c": ("text", 61), "d": ("text", 65)}
    values = {"a": "now", "b": "minute", "c": "minute", "d": "hour"}
    assert transition_pairs(axis, values) == {"a", "b"}
    with pytest.raises(ValueError):
        transition_pairs({**axis, "b": axis["a"]}, values)
    with pytest.raises(ValueError):
        transition_pairs(axis, {"a": "now"})
