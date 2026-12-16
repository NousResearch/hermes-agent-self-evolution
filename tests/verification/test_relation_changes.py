from evolution.verification.observed_relations import changes


def test_new_split_is_not_hidden_by_a_preexisting_difference():
    groups = (("a", "b", "c"),)
    before = {"a": "A", "b": "A", "c": "C"}
    after = {"a": "B", "b": "C", "c": "C"}
    assert changes(groups, before, after) == {
        ("a", "b"): "split", ("a", "c"): "persistent", ("b", "c"): "joined",
    }


def test_unavailable_is_not_a_recovery_and_equal_can_change_together():
    groups = (("base", "suffix", "trim"),)
    before = {"base": "0", "suffix": None, "trim": "0"}
    after = {"base": "1", "suffix": "1", "trim": "1"}
    assert changes(groups, before, after) == {
        ("base", "suffix"): "unknown", ("base", "trim"): "stable",
        ("suffix", "trim"): "unknown",
    }
