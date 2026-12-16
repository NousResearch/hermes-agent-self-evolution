import pytest

from evolution.verification.deadline_templates import expand


def test_derive_epoch_from_instant_not_parser_and_preserve_ambiguity():
    templates = [
        {"pattern": "retry SCHEDULED_UNTIL={STAMP} then check", "expect": "deadline"},
        {"pattern": "called at {STAMP}", "expect": "absent"},
        {"pattern": "SCHEDULED_UNTIL={STAMP}oops", "expect": "reject"},
    ]
    panel = expand(templates, ["2028-02-29T00:03:22"])
    assert len(panel) == 27
    assert panel["retry SCHEDULED_UNTIL=2028-02-29T00:03:22,125+05:30 then check"] == 1835375602
    assert panel["called at 2028-02-29T00:03:22Z"] == "absent"
    assert panel["SCHEDULED_UNTIL=2028-02-29T00:03:22Zoops"] == "reject"


def test_fail_closed_on_invalid_templates_or_colliding_expectations():
    a = {"pattern": "{STAMP}", "expect": "absent"}
    for cases in ([], [a, dict(a, expect="reject")], [dict(a, pattern="{STAMP}{STAMP}")],
                  [dict(a, pattern="{STAMP.__class__}")], [dict(a, expect="arbitrary")]):
        with pytest.raises(ValueError):
            expand(cases, ["2028-02-29T00:03:22"])
