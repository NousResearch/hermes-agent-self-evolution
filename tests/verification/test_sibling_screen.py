import pytest

from evolution.verification.sibling_screen import calibrate, probes


def test_keep_only_parent_deletions_reproduced_by_both_replacements():
    rows = [("xKEY\n", "-KEY"), ("KEY\n", "-KEY")]
    batch = probes(rows)
    assert batch[:2] == rows
    replies = ["x\n", ""] + [s.replace("KEY", h.split("\n+")[1]) for s, h in batch[2:]]
    assert calibrate(rows, replies) == {0: "x\n"}
    replies[-2] = None
    assert calibrate(rows, replies) == {}
    with pytest.raises(ValueError):
        calibrate(rows, replies[:-1])


def test_reject_ambiguous_edits_and_collisions():
    for row in [("aaa", "-aa"), ("ab", "-a\n+b"), ("a SIBLING_8129", "-a")]:
        with pytest.raises(ValueError):
            probes([row])
