import pytest


def block(prices, order="ABBA"):
    return [dict(id=str(i), arm=arm, verified=True,
                 receipts=[dict(models=["m"], prompt=100, output=20, cost=price)])
            for i, (arm, price) in enumerate(zip(order, prices))]


def test_period_drift_can_reverse_a_pooled_and_paired_win():
    from evolution.verification.crossover import screen

    result = screen("m", block([100, 70, 40, 50]), minimum=0.1)
    assert result["relative_saving"] == pytest.approx(1 - 110 / 150)
    assert result["paired_wins"] == 2
    assert result["position_wins"] == 1
    assert not result["advance"]
    assert screen("m", block([75, 100, 100, 75], "BAAB"), minimum=0.1)["advance"]

def test_failures_zero_spend_and_invalid_design_cannot_advance():
    from evolution.verification.crossover import screen

    runs = block([10, 9, 9, 10])
    assert screen("m", runs, minimum=0.1)["advance"]
    runs[1]["verified"] = False
    result = screen("m", runs, minimum=0.1)
    assert result["arms"]["B"]["cost_per_verified"] == 18
    assert result["relative_saving"] is None and not result["advance"]
    assert not screen("m", block([0] * 4), minimum=0.1)["advance"]
    for bad in (runs[:3], block([1] * 4, "ABAB"), [runs[0], *runs[1:3], runs[0]],
                [dict(runs[0], verified=1), *runs[1:]]):
        with pytest.raises(ValueError):
            screen("m", bad, minimum=0.1)
    with pytest.raises(ValueError):
        screen("m", runs, minimum=float("nan"))
