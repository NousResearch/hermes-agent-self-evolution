import pytest

from evolution.verification.deletion_boundary import expand, grade


def test_only_terminated_whole_rows_own_indentation_and_ending():
    cases = expand("top\r\n  FLAG\nnext\n", "-FLAG")
    expected = {text: result for text, hunk, result in cases if hunk == "-FLAG"}
    assert expected["top\r\n  FLAG\r\nnext\n"] == "top\r\nnext\n"
    assert expected["top\r\n  FLAG \nnext\n"] == "top\r\n   \nnext\n"
    assert expected["top\r\n  FLAG"] == "top\r\n  "
    assert expected["top\r\nxFLAG\nnext\n"] == "top\r\nx\nnext\n"
    assert len(expected) == len(cases)
    results = [case[2] for case in cases]
    assert all(grade(cases, results).values())
    results[0] = None
    assert not grade(cases, results)[0]
    with pytest.raises(ValueError):
        grade(cases, results[1:])


def test_no_invented_expectation_for_ambiguous_or_multiline_edits():
    for text, hunk in [("aaa", "-aa"), ("aaa", "-a\n+b"), ("x", "-z"), ("x", "-")]:
        with pytest.raises(ValueError):
            expand(text, hunk)
