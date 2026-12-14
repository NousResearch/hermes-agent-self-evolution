import pytest


def report(digest, failed):
    return dict(source_sha256=digest * 64, source_unchanged=True, exit=int(bool(failed)),
                nodes={n: [["call", "failed" if n in failed else "passed"]] for n in "abc"},
                covered=list("abc"), failed=list(failed))


def test_reordering_must_preserve_both_controls():
    from evolution.verification.order_equivalence import compare

    broken, fixed = report("a", "a"), report("b", "")
    assert compare(broken, fixed, broken, fixed)["equivalent"]
    # Same number of failures but a different failing test; fixed code now fails too.
    assert compare(broken, fixed, report("a", "b"), report("b", "bc")) == {
        "equivalent": False, "broken_changed": ["a", "b"], "fixed_changed": ["b", "c"],
        "broken_coverage_delta": [], "fixed_coverage_delta": [],
    }
    assert not compare(broken, fixed, broken, dict(fixed, covered=["a", "b"]))["equivalent"]
    # The evidence plugin omits failures outside the observed source from `failed`.
    clean = dict(fixed, covered=["a", "b"])
    unrelated = dict(report("b", "c"), covered=["a", "b"], failed=[])
    assert compare(broken, clean, broken, unrelated)["fixed_changed"] == ["c"]
    with pytest.raises(ValueError):
        compare(broken, unrelated, broken, unrelated)


def test_invalid_controls_and_partial_or_inconsistent_reports_are_not_evidence():
    from evolution.verification.order_equivalence import compare

    broken, fixed = report("a", "a"), report("b", "")
    for change in (dict(source_unchanged=1), dict(source_sha256="c" * 64),
                   dict(nodes={"a": [["call", "failed"]]}, covered=["a"]),
                   dict(failed=[]), dict(exit=True), dict(covered=["b", "c"]),
                   dict(covered=list("abcc")), dict(nodes=dict(broken["nodes"], b=[["setup", "failed"]]))):
        with pytest.raises(ValueError):
            compare(broken, fixed, dict(broken, **change), fixed)
    for red, green in [(fixed, fixed), (broken, broken), (report("a", ""), fixed),
                       (broken, report("b", "a")), (broken, dict(fixed, covered=["b", "c"]))]:
        with pytest.raises(ValueError):
            compare(red, green, red, green)
