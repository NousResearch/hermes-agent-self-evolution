import json
from fractions import Fraction as F
from itertools import product
from math import comb

import pytest

from evolution.verification.content_placebo import ARMS, _contrast
from evolution.verification.power_ceiling import ceiling, origins_needed
from tests.verification.test_power_ceiling import ask, false_pass_rate, panel
from tests.verification.test_rival_confirmation import camp, label  # noqa: F401


def scored(gains):
    """The shipped scorer on one origin per entry, in whole tenths; controls pass 5 of 10 tasks."""
    plan = {"families": {i: {10 * i + j: ["v"] for j in range(10)} for i in range(len(gains))}, "repeats": 1,
            "min_gain_points": 10}
    score = {(a, 10 * i + j, "v", 0): j < 5 + (g if a == "learned" else 0)
             for a in ARMS for i, g in enumerate(gains) for j in range(10)}
    return [_contrast(plan, score, c, exact=True) for c in ARMS[1:]]


def attempts(camp, m, **kw):
    code, got = ask(camp, "--promotion-attempts", m, **kw)
    return code, got, got["promotion_attempts"]


def test_default_report_is_unchanged(camp):
    label(camp)
    code, plain = ask(camp)
    assert set(plain) == {"scope", "stage", "families", "independent_units", "gain_points", "max_loss_points",
                          "mean_null", "flip_null", "decision"}
    for m in (1, 20):
        code_m, got, extra = attempts(camp, m)
        assert {k: v for k, v in got.items() if k != "promotion_attempts"} == plain and code_m == code
        assert (extra["declared"], extra["used_by_campaign"]) == (m, False)


def test_one_attempt_equals_the_default(camp):
    panel(camp, 32)
    code, got, extra = attempts(camp, 1)
    assert (code, extra["cutoff"], extra["mean_null"]["max_power_exact"]) == (0, "1/20", "1")
    for null in ("mean_null", "flip_null"):
        assert all(got[null][k] == v for k, v in extra[null].items() if k in got[null])


def test_limit_matches_integer_arithmetic(camp):
    for m, loss, gain, n in product((1, 2, 7, 20, 1000), (100, 90, 7), (1, 10, 83, 100), (5, 9, 24, 63, 200)):
        top, bottom = (loss + gain) ** n, 20 * m * loss ** n
        assert ceiling(n, gain, loss, m) == (1 if top >= bottom else F(top, bottom))
    label(camp)
    _, _, extra = attempts(camp, 20)
    assert F(extra["mean_null"]["max_power_exact"]) == F(11 ** 6, 400 * 10 ** 6)  # not the rounded decimal
    assert extra["cutoff"] == "1/400"


def test_documented_sizes():
    assert [origins_needed(10, 100, m) for m in (1, 5, 20, 100)] == [32, 49, 63, 80]


def test_enough_for_one_attempt_is_not_enough_for_twenty(camp):
    panel(camp, 32)
    assert ask(camp)[0] == 0
    code, got, extra = attempts(camp, 20)
    assert (code, got["decision"], got["mean_null"]["steady_gain_can_pass"]) == (1, "too_few_origins", True)
    assert (extra["mean_null"]["steady_gain_can_pass"], extra["mean_null"]["origins_needed"]) == (False, 63)


@pytest.mark.parametrize("families, passes", [(62, False), (63, True)])
def test_the_mean_edge_is_one_origin(camp, families, passes):
    panel(camp, families)
    code, _, extra = attempts(camp, 20)
    assert (code == 0, extra["mean_null"]["steady_gain_can_pass"]) == (passes, passes)


@pytest.mark.parametrize("m, needed", [(1, 5), (5, 7), (20, 9), (100, 11), (10_000, 18)])
def test_the_flip_edge_matches_the_scorer(camp, m, needed):
    for n in (max(needed - 1, 6), needed + (needed < 6)):
        panel(camp, n)
        flip = attempts(camp, m)[2]["flip_null"]
        real = scored([1] * n)
        assert all(c["gain_points"] == 10 and c["p_value"] == flip["smallest_p_value"] for c in real)
        assert flip["steady_gain_passes"] == all(c["p_value"] < F(1, 20 * m) for c in real) == (n >= needed)
        assert flip["origins_needed"] == needed
    assert not attempts(camp, m, gain=9)[2]["flip_null"]["steady_gain_passes"]  # below the plan's minimum gain


@pytest.mark.parametrize("n, m, passes", [(6, 1, True), (6, 2, False), (24, 1001, True), (25, 1000, True),
                                         (25, 1001, False), (40, 1001, False)])
def test_sampling_limit_matches_the_scorer(camp, n, m, passes):
    panel(camp, n)
    flip = attempts(camp, m)[2]["flip_null"]
    real = scored([2] * (n - 1) + [-1])
    assert {c["p_value"] for c in real} == {flip["no_ties_example_p_value"]}
    assert flip["no_ties_example_p_value"] == (2 / 2 ** n if n <= 24 else 1 / 20001)
    assert flip["no_ties_example_below_cutoff"] is passes


def test_tied_origins_do_not_force_sampling(camp):
    panel(camp, 25)
    flip = attempts(camp, 1001)[2]["flip_null"]
    assert "uneven_loss_can_pass" not in flip
    assert not flip["no_ties_example_below_cutoff"]
    assert all(c["p_value"] < F(1, 20020) for c in scored([2] * 15 + [-1] + [0] * 9))


def test_siblings_count_once(camp):
    panel(camp, 10, f6=["a"], f7=["a", "b"], f8=["b"])
    _, got, extra = attempts(camp, 20)
    assert (got["families"], got["independent_units"]) == (10, 8)
    assert not extra["flip_null"]["steady_gain_passes"]  # ten families would pass; eight origins do not


def flip_size(n, cutoff):
    """Largest exact pass rate of a panel of equal-sized changes when each sign is a fair coin."""
    return max(F(sum(comb(n, i) for i in range(w, n + 1)), 2 ** n) if
               F(sum(comb(n, i) for i in range(w, n + 1)), 2 ** n) < cutoff else F(0) for w in range(n + 1))


def test_repeated_attempts_share_the_error_but_controls_do_not():
    # Fresh origins: retrying one useless candidate and trying twenty of them carry the same risk.
    ever = lambda n, cutoff, m=20: 1 - (1 - flip_size(n, cutoff)) ** m  # noqa: E731
    assert F(46, 100) < ever(5, F(1, 20)) < F(48, 100)
    assert 0 < ever(9, F(1, 400)) < F(1, 20)
    # One candidate, three controls: all must pass, so the joint claim is no easier than any one of them.
    passed = [[c["p_value"] < 0.05 for c in scored(signs)] for signs in product((1, -1), repeat=5)]
    assert F(sum(map(all, passed)), 32) == F(1, 32) < F(1, 20)


def test_same_candidate_attempts_do_not_raise_the_ceiling():
    for m, n in product((2, 5, 20), (5, 9, 20)):
        assert m * ceiling(n, 10, 100, m) == ceiling(n, 10)


def test_sharing_does_not_repair_the_null():
    accepts = lambda bad: all(c["p_value"] < F(1, 400) for c in scored([1] * (9 - bad) + [-5] * bad))  # noqa: E731
    assert false_pass_rate(9, 10, accepts) == F(10, 11) ** 9 > F(2, 5)


@pytest.mark.parametrize("m", [0, -1, 10_001])
def test_unusable_counts_are_refused(camp, m):
    label(camp)
    code, err = ask(camp, "--promotion-attempts", m)
    assert code == 2 and "promotion attempts" in err


def test_validator_still_decides_first(camp):
    assert "records no origins" in ask(camp, "--promotion-attempts", 20)[1]
    label(camp)
    path = camp.root / "alpha" / "confirm.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "min_gain_points": 1}))
    code, err = ask(camp, "--promotion-attempts", 20)
    assert code == 2 and "digest mismatch" in err


def test_nothing_is_written(camp):
    label(camp)
    before = {p: p.read_bytes() for p in camp.root.rglob("*") if p.is_file()}
    attempts(camp, 20)
    assert before == {p: p.read_bytes() for p in camp.root.rglob("*") if p.is_file()}
