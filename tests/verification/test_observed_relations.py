import pytest

from evolution.verification.observed_relations import discover, inspect_row


def test_mine_varying_complete_columns_and_keep_abstentions():
    rows = {str(i): {"a": s, "b": s, "c": "constant", "d": "constant",
                     "e": s if i else None, "f": str(4-i)}
            for i, s in enumerate(["", "x", "y", "z"])}
    groups = discover(rows)
    assert groups == (("a", "b"),)
    assert inspect_row(groups, {"a": "", "b": "y"}) == {groups[0]: "different"}
    assert inspect_row(groups, {"a": "", "b": ""}) == {groups[0]: "equal"}
    assert inspect_row(groups, {"a": "", "b": None}) == {groups[0]: "unknown"}


def test_fail_closed_on_misalignment_or_invalid_observation():
    rows = {str(i): {"x": str(i), "y": str(i)} for i in range(4)}
    with pytest.raises(ValueError):
        discover({"one": rows["0"]})
    with pytest.raises(ValueError):
        discover({**rows, "extra": {"x": "o"}})
    with pytest.raises(ValueError):
        inspect_row(discover(rows), {"x": True, "y": 1})
