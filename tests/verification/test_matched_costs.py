"""A candidate that solves the most scenarios can still be the dearest way to solve one."""
from copy import deepcopy

import pytest

from tests.verification.test_matched_baselines import WIN, panel, run  # noqa: F401

ARMS = ("candidate", "current", "absent", "handwritten")


def bill(ids, cost, prompt=100, cached=0, model="m", provider="p"):
    return dict(id=f"r{next(ids)}", models=[model], provider=provider, prompt=prompt, output=5, cost=cost,
                cache={"cached_tokens": cached})


def costed(teach=3, uses=1, unsolved=None, price=lambda row: 1, done=WIN, **shape):
    """12 rows per arm at cost 1: no skill pays 12 for 4 scenarios, so 5 may cost at most 15."""
    ids = iter(range(10**6))
    plan, results, gate = deepcopy(panel(done))
    plan["costs"] = dict(model="m", provider="p", uses=uses, unsolved_cost=unsolved)
    for row in results["rows"]:
        row["receipts"] = [bill(ids, price(row), **shape.get(row["arm"], {}))]
    results["teaching"] = dict(candidate=[bill(ids, teach, model="teacher", provider="q")], current=[], handwritten=[])
    return plan, results, gate


def verdict(run, *data):  # noqa: F811
    code, got = run(*data)
    assert code == (got["decision"] != "clears")
    return got["decision"], got["reasons"]


def dearer(*arms):
    return "hold", [f"costs more per solved scenario than {a}" for a in arms]


def test_most_solved_but_dearest_per_solved_holds(run):  # noqa: F811
    code, got = run(*costed(teach=3))
    assert (code, got["decision"]) == (0, "clears")  # exact tie: 15 for 5 against 12 for 4
    assert got["cost_per_solved"] == dict(candidate=3, current=12, absent=3, handwritten=3)
    assert got["pays_from_unsolved_cost"] == dict(current=0.75, absent=3, handwritten=3)
    assert verdict(run, *costed(teach=3.01)) == dearer("absent", "handwritten")


def test_each_rival_is_compared(run):  # noqa: F811
    for arm in ("absent", "handwritten"):
        cheap = costed(teach=3, price=lambda row: 0.9 if row["arm"] == arm else 1)
        assert verdict(run, *cheap) == dearer(arm)
    assert verdict(run, *costed(price=lambda row: 0.1 if row["arm"] == "current" else 1)) == dearer("current")


def test_failed_and_partial_scenarios_are_charged(run):  # noqa: F811
    def lost(row):  # t5 fails for the candidate; its passing variant is not a solved scenario
        return 10 if (row["arm"], row["task"]) == ("candidate", "t5") else 0.5 if row["arm"] == "candidate" else 1

    assert verdict(run, *costed(teach=1, price=lost)) == dearer("absent", "handwritten")
    assert verdict(run, *costed(teach=1, price=lambda row: 0.5 if row["arm"] == "candidate" else 1))[0] == "clears"


def test_retries_are_charged(run):  # noqa: F811
    plan, results, gate = costed(teach=3)
    row = next(r for r in results["rows"] if r["arm"] == "candidate")
    row["receipts"].append(dict(row["receipts"][0], id="retry"))
    assert verdict(run, plan, results, gate) == dearer("absent", "handwritten")


def test_teaching_is_paid_once_and_spread_over_planned_uses(run):  # noqa: F811
    assert verdict(run, *costed(teach=30, uses=9)) == dearer("absent", "handwritten")
    assert verdict(run, *costed(teach=30, uses=10))[0] == "clears"  # 150 for 50 against 120 for 40
    assert verdict(run, *costed(teach=0, price=lambda r: 1.26 if r["arm"] == "candidate" else 1, uses=10**6))[0] == "hold"


def test_a_broken_cache_loses_despite_fewer_tokens(run):  # noqa: F811
    shapes = dict(candidate=dict(prompt=60, cached=0), absent=dict(prompt=100, cached=90))
    plan, results, gate = costed(teach=1, price=lambda r: 1.5 if r["arm"] == "candidate" else 1, **shapes)
    code, got = run(plan, results, gate)
    assert (got["costs"]["candidate"]["prompt"], got["costs"]["absent"]["prompt"]) == (720, 1200)
    assert (got["costs"]["candidate"]["cached"], got["costs"]["absent"]["cached"]) == (0, 1080)
    assert (code, got["decision"]) == (1, "hold")
    assert verdict(run, *costed(teach=1, **shapes))[0] == "clears"
    del results["rows"][0]["receipts"][0]["cache"]
    assert run(plan, results, gate)[1]["costs"][results["rows"][0]["arm"]]["cached"] is None


def test_a_price_for_unsolved_work_reverses_both_ways(run):  # noqa: F811
    assert verdict(run, *costed(teach=8)) == dearer("absent", "handwritten")
    assert verdict(run, *costed(teach=8, unsolved=8))[0] == "clears"  # 20 + 1*8 against 12 + 2*8
    finish = [f"costs more than {a} once unsolved scenarios are finished" for a in ("absent", "handwritten")]
    assert verdict(run, *costed(teach=8, unsolved=7.99)) == ("hold", finish)
    assert verdict(run, *costed(teach=3))[0] == "clears"
    assert verdict(run, *costed(teach=3, unsolved=2)) == ("hold", finish)
    assert verdict(run, *costed(teach=16, uses=2, unsolved=8))[0] == "clears"
    assert verdict(run, *costed(teach=16.1, uses=2, unsolved=8))[0] == "hold"


def test_decimal_ties_are_exact(run):  # noqa: F811
    assert verdict(run, *costed(teach=0.3, price=lambda r: 0.1))[0] == "clears"
    assert verdict(run, *costed(teach=0.9, price=lambda r: 0.3))[0] == "clears"  # binary 0.9 exceeds 3 * 0.3
    assert verdict(run, *costed(teach=0.3000000000000001, price=lambda r: 0.1))[0] == "hold"


def test_costs_never_rescue_a_refusal(run):  # noqa: F811
    cheap = dict(teach=0, price=lambda r: 0.01 if r["arm"] == "candidate" else 9)
    tie = costed(done={**WIN, "absent": 5}, **cheap)
    assert verdict(run, *tie) == ("hold", ["does not complete more scenarios than absent"])
    plan, results, gate = costed(**cheap)
    assert verdict(run, plan, results, {**gate, "status": "protected_veto"})[0] == "hold"
    row = results["rows"][0]
    row.update(passed=None, receipts=[])
    code, got = run(plan, results, gate)
    assert (code, got["decision"], "cost_per_solved" in got) == (1, "unknown", False)


def test_an_arm_that_solves_nothing_has_no_ratio(run):  # noqa: F811
    code, got = run(*costed(teach=99, done=dict(candidate=1, current=0, absent=0, handwritten=0)))
    assert code == 0 and got["cost_per_solved"]["absent"] is None and got["pays_from_unsolved_cost"]["absent"] == 99


def _receipt(**change):
    return lambda p, r: r["rows"][-1]["receipts"][0].update(change)


@pytest.mark.parametrize("edit", [
    lambda p, r: r["rows"][-1].update(receipts=[]), lambda p, r: r["rows"][-1].pop("receipts"),
    lambda p, r: r["rows"][-1].update(receipts=None), lambda p, r: r["rows"][-1]["receipts"].append(3),
    lambda p, r: r["rows"][-1]["receipts"].append(r["rows"][0]["receipts"][0]),
    lambda p, r: r["teaching"]["current"].extend(r["teaching"]["candidate"]),
    lambda p, r: r["teaching"].update(candidate=[]), lambda p, r: r["teaching"].pop("handwritten"),
    lambda p, r: r["teaching"].update(absent=[]), lambda p, r: r.pop("teaching"), lambda p, r: p.pop("costs"),
    _receipt(cost=None), _receipt(cost=-1), _receipt(cost=True), _receipt(models=["n"]), _receipt(models=[]),
    _receipt(provider="q"), _receipt(id=""), _receipt(prompt=-1), _receipt(cache={"cached_tokens": 101}),
    lambda p, r: r["teaching"]["candidate"][0].pop("provider"),
    lambda p, r: r["teaching"]["candidate"][0].update(cost="1"),
    lambda p, r: [x["receipts"][0].update(cost=0) for x in r["rows"] if x["arm"] == "absent"],
    lambda p, r: p["costs"].update(uses=0), lambda p, r: p["costs"].update(uses=True),
    lambda p, r: p["costs"].update(unsolved_cost=-1), lambda p, r: p["costs"].update(unsolved_cost=False),
    lambda p, r: p["costs"].update(model=""), lambda p, r: p["costs"].update(extra=1),
    lambda p, r: p["costs"].pop("unsolved_cost"), lambda p, r: p.update(costs=None),
])
def test_incomplete_costs_are_refused(run, edit):  # noqa: F811
    plan, results, gate = costed()
    edit(plan, results)
    assert run(plan, results, gate)[0] == 2
