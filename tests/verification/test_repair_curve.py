import pytest

from evolution.verification.repair_curve import curve


def test_interruption_cannot_extrapolate_or_drop_the_last_charge():
    rows = [dict(request=1, usd_nano=2, state="pass"),
            dict(request=2, usd_nano=8, state="unknown")]
    a, b, c = curve(rows, completed=False, limits=[1, 2, 3])
    assert a["status"] == "prefix" and b["status"] == "interrupted"
    assert c["status"] == "censored" and c["requests"] == 2
    assert c["spent_nano"] == 10 and c["first_pass"] == 1
    assert c["verified_submission"] is None and c["first_loss"] is None
    for bad in [[], rows[::-1], rows * 2, rows[:1] + [dict(rows[1], usd_nano=True)],
                [dict(rows[0], state="unknown"), rows[1]]]:
        with pytest.raises(ValueError):
            curve(bad, completed=False)
    with pytest.raises(ValueError):
        curve(rows, completed=True)
    with pytest.raises(ValueError):
        curve(rows, completed=False, limits=[True])


def test_pass_regression_and_completion_are_distinct():
    rows = [dict(request=i, usd_nano=i, state=s) for i, s in enumerate(
        ["ineligible", "pass", "fail", "pass"], 1)]
    a, b, c, d = curve(rows, completed=True, limits=[1, 2, 3, 8])
    assert a["first_pass"] is None and a["spent_nano"] == 1
    assert b["first_pass"] == 2 and b["first_pass_nano"] == 3
    assert b["status"] == "prefix" and b["verified_submission"] is None
    assert c["state"] == "fail" and c["first_loss"] == 3
    assert d["status"] == "completed" and d["verified_submission"] is True
    assert d["requests"] == 4 and d["spent_nano"] == 10
    assert curve(rows[:3], completed=True, limits=[3])[0]["verified_submission"] is False
