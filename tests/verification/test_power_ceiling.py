from fractions import Fraction
from math import comb

import pytest

from evolution.verification.content_placebo import ARMS, _contrast
from evolution.verification.power_ceiling import ceiling, main, origins_needed
from tests.verification.test_rival_confirmation import CONFIRM, camp, label  # noqa: F401


def ask(camp, *args, gain=10):
    return camp.call(main, camp.root, "--campaign-sha256", camp.pin, "--gain-points", gain, *args)


def panel(camp, families, **shared):
    """A confirmation panel of `families` families, each from its own origin unless named in `shared`."""
    extra = [f"g{i}" for i in range(families - len(CONFIRM))]
    camp.edit(lambda plan: plan["families"].update({f: {f"task-{f}": ["new"]} for f in extra}))
    label(camp, **shared)
    camp.origins["families"].update({f: shared.get(f, [f"repo-{f}"]) for f in extra})
    camp.seal()


def false_pass_rate(origins, gain, accepts):
    """Exact pass rate when each origin gains `gain` points or loses 100, with a mean of exactly zero."""
    good = Fraction(100, 100 + gain)
    assert good * gain == (1 - good) * 100
    return sum(comb(origins, bad) * good ** (origins - bad) * (1 - good) ** bad
               for bad in range(origins + 1) if accepts(bad))


def test_known_sizes():
    assert [origins_needed(g) for g in (10, 20, 30, 50)] == [32, 17, 12, 8]
    assert [origins_needed(g, 90) for g in (10, 20, 30, 50)] == [29, 15, 11, 7]


@pytest.mark.parametrize("loss", [100, 90, 7])
def test_limit_matches_integer_arithmetic(loss):
    for gain in range(1, 101):
        for n in range(5, 60):
            top, bottom = (loss + gain) ** n, 20 * loss ** n
            assert ceiling(n, gain, loss) == (1 if top >= bottom else Fraction(top, bottom))


def test_the_edge_is_one_origin(camp):
    panel(camp, 31)
    code, got = ask(camp)
    assert (code, got["decision"], got["mean_null"]["steady_gain_can_pass"]) == (1, "too_few_origins", False)
    assert 0.95 < got["mean_null"]["max_power"] < 1 and got["mean_null"]["origins_needed"] == 32


def test_enough_origins_are_not_ruled_out(camp):
    panel(camp, 32)
    code, got = ask(camp)
    assert (code, got["decision"], got["mean_null"]["max_power"]) == (0, "not_ruled_out", 1.0)


def test_siblings_count_once(camp):
    panel(camp, 33, f6=["a"], f7=["a", "b"], f8=["b"])
    code, got = ask(camp)
    assert (code, got["families"], got["independent_units"]) == (1, 33, 31)
    assert camp.do("check")[1]["independent_units"]["confirm"] == 31
    # Treating the 33 families as origins would have cleared the plan.
    assert ceiling(33, 10) == 1


def test_the_two_nulls_are_reported_apart(camp):
    label(camp)
    code, got = ask(camp)
    mean, flip = got["mean_null"], got["flip_null"]
    assert (code, mean["used_by_campaign"], flip["used_by_campaign"]) == (1, False, True)
    assert not mean["steady_gain_can_pass"] and flip == {
        "null": flip["null"], "used_by_campaign": True, "smallest_p_value": 2 ** -6, "steady_gain_passes": True}
    assert mean["null"] != flip["null"]
    assert not ask(camp, gain=9)[1]["flip_null"]["steady_gain_passes"]  # below the plan's minimum gain


def test_shipped_flip_rule_is_not_a_test_of_the_mean():
    def shown(bad, n=6):
        plan = {"families": {i: {10 * i + j: ["v"] for j in range(10)} for i in range(n)}, "repeats": 1, "min_gain_points": 10}
        score = {(a, t, "v", 0): (t // 10 >= bad and t % 10 == 0) if a == "learned" else t // 10 < bad
                 for a in ARMS for t in range(10 * n)}
        return all(_contrast(plan, score, c, exact=True)["shown"] for c in ARMS[1:])
    assert false_pass_rate(6, 10, shown) == Fraction(10, 11) ** 6 > Fraction(1, 2)


@pytest.mark.parametrize("real, counted, loss", [(16, 32, 100), (29, 29, 90)])
def test_wrong_counts_or_losses_would_clear_an_invalid_test(real, counted, loss):
    """If the plan is cleared, a yes/no test may pass whenever no origin loses. Check what that costs."""
    assert ceiling(counted, 10, loss) == 1 and ceiling(real, 10) < 1
    assert false_pass_rate(real, 10, lambda bad: bad == 0) > Fraction(1, 20)
    assert false_pass_rate(32, 10, lambda bad: bad == 0) < Fraction(1, 20)


def test_declared_loss_is_reported(camp):
    panel(camp, 29)
    assert ask(camp)[0] == 1
    code, got = ask(camp, "--max-loss-points", 90)
    assert (code, got["max_loss_points"]) == (0, 90)


def test_unusable_requests_are_refused(camp):
    assert "records no origins" in ask(camp)[1]
    label(camp)
    for args, gain in (((), 0), ((), 101), ((), -5), (("--max-loss-points", 0), 10), (("--max-loss-points", 101), 10)):
        code, err = ask(camp, *args, gain=gain)
        assert code == 2 and "whole points" in err
    camp.pin = "0" * 64
    assert "digest mismatch" in ask(camp)[1]


def test_nothing_is_written(camp):
    label(camp)
    before = {p: p.read_bytes() for p in camp.root.rglob("*") if p.is_file()}
    ask(camp)
    assert before == {p: p.read_bytes() for p in camp.root.rglob("*") if p.is_file()}
