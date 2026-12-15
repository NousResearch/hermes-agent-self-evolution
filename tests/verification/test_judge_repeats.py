import pytest

from evolution.verification import judge_repeats as audit


def panel():
    return dict(model="model", provider="provider", wires=["a" * 64, "b" * 64],
                rounds=3, threshold=.05, pairs=[[
                    dict(models=["model"], provider="provider", wire=key * 64,
                         finish=["stop"], prompt=10, output=2, cost=.01,
                         request_id=f"{i}-{key}", score=value)
                    for key, value in zip("ab", (.5 + margin, .5))]
                    for i, margin in enumerate([-.02, .12, .20])])


def test_near_tie_uses_second_pair_and_reports_all_billed_requests():
    result = audit.compare(**panel())
    assert result["first"] == "right" and result["unanimous"] is None
    assert result["adaptive"] == result["all"] == "left"
    assert result["used"] == 2 and result["replay_cost"] == .04
    assert result["billed"]["requests"] == 6 and result["billed"]["cost"] == .06

@pytest.mark.parametrize("change", [
    {"wire": "b" * 64}, {"provider": "other"}, {"models": ["other"]},
    {"finish": ["length"]}, {"request_id": "0-a"}, {"score": True},
    {"score": float("nan")}, {"cost": None},
])
def test_reject_bad_receipt_even_after_replay_would_stop(change):
    data = panel()
    data["pairs"][-1][0].update(change)
    with pytest.raises(ValueError):
        audit.compare(**data)


def test_missing_pair_and_exact_tie():
    data = panel()
    data["pairs"].pop()
    with pytest.raises(ValueError):
        audit.compare(**data)
    data["rounds"] = 2
    data["pairs"][1][0]["score"] = .52
    result = audit.compare(**data)
    assert result["adaptive"] is result["all"] is None
