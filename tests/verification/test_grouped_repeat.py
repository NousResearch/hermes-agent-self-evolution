"""Tasks that share luck within a run count as one draw when the plan groups them."""
import random
from copy import deepcopy
from fractions import Fraction
from itertools import product

import pytest

from evolution.verification.matched_baselines import _beyond_noise, _grouped
from tests.verification.test_old_repeat import again, call, made, names, paint  # noqa: F401

MORE = {"informative_groups", "smallest_p_value"}


def grouped(old, rep, new, groups):
    return _grouped(old, rep, new, groups, _beyond_noise(old, rep, new))


def draw(rng, groups):
    return [{t for t in groups if rng.random() < 0.5} for _ in range(3)]


def by_hand(runs, groups, side):
    """List every way to swap whole runs inside each group."""
    if side == "regressed":
        runs = [set(groups) - r for r in runs]
    lone = [[sum(groups[t] == g and [t in r for r in runs] == [i == j for i in range(3)] for t in groups) for j in range(3)]
            for g in sorted(set(groups.values()))]
    sums = [sum(pick) for pick in product(*lone)]
    return [Fraction(sum(s >= x for s in sums), len(sums)) for x in sums], sum(row[2] for row in lone), sums


def test_copied_scores_are_one_draw(call, made):  # noqa: F811
    plan, results, gate = made
    paint(results["rows"], "current", names())
    paint(results["rows"], "candidate", names(0, 1, 2, 3))
    repeat = again(results, names())
    alone = call(plan, results, gate, repeat)[1]["old_repeat"]["recovered"]
    assert (alone["p_value"], alone["beyond_noise"]) == (1 / 81, True)
    plan["groups"] = {t: "one" if t in names(0, 1, 2, 3) else t for t in plan["scenarios"]}
    got = call(plan, results, gate, repeat)[1]["old_repeat"]["recovered"]
    assert got == {**alone, "p_value": 1 / 3, "beyond_noise": False, "informative_groups": 1, "smallest_p_value": 1 / 3}


def test_exact_against_every_relabelling():
    rng = random.Random(213)
    for _ in range(150):
        groups = {(g, i): f"g{g}" for g in range(rng.randint(1, 5)) for i in range(rng.randint(1, 5))}
        runs = draw(rng, groups)
        got = grouped(*runs, groups)
        for side in ("recovered", "regressed"):
            tails, seen, sums = by_hand(runs, groups, side)
            assert got[side]["p_value"] == float(tails[sums.index(seen)])
            assert got[side]["smallest_p_value"] == float(min(tails))
            assert all(sum(p <= a for p in tails) <= a * len(tails) for a in tails)


def test_groups_of_one_match_the_ungrouped_test():
    rng = random.Random(214)
    for _ in range(100):
        tasks = {i: str(i) for i in range(rng.randint(1, 30))}
        runs = draw(rng, tasks)
        got, plain = grouped(*runs, tasks), _beyond_noise(*runs)
        assert {k: {f: v for f, v in got[k].items() if f not in MORE} if k != "old_runs_differ" else got[k] for k in got} == plain


@pytest.mark.parametrize("count, p", [(0, 1), (1, 1 / 3), (2, 1 / 9), (3, 1 / 27)])
def test_three_groups_are_the_least_that_can_show_a_change(count, p):
    groups = {(g, i): f"g{g}" for g in range(count or 1) for i in range(5)}
    got = grouped(set(), set(), set(groups) if count else set(), groups)["recovered"]
    assert (got["p_value"], got["smallest_p_value"], got["beyond_noise"]) == (p, p, count == 3)


def test_a_group_counts_by_its_changed_tasks():
    # One group of four goes to the edit, two single tasks go to the old repeat: only the big group can reach 4, one time in 3.
    groups = {**{i: "big" for i in range(4)}, 4: "x", 5: "y"}
    assert grouped(set(), {4, 5}, {0, 1, 2, 3}, groups)["recovered"]["p_value"] == 1 / 3
    # Groups that only the old runs moved still count as noise.
    assert grouped({3}, {4}, {0, 1, 2}, {i: str(i) for i in range(5)})["recovered"]["p_value"] == 51 / 243


@pytest.mark.parametrize("passed", [names(), names(0), names(0, 1, 2, 3, 4, 5)])
def test_groups_change_only_the_two_tests(call, made, passed):  # noqa: F811
    plan, results, gate = made
    repeat = again(results, passed)
    split = {**plan, "groups": {t: "ab"[int(t[1]) % 2] for t in plan["scenarios"]}}
    for extra in ((), (repeat,)):
        (code, plain), (more, got) = call(plan, results, gate, *extra), call(split, results, gate, *extra)
        assert plain.pop("plan_sha256") != got.pop("plan_sha256")
        for side in ("recovered", "regressed") if extra else ():
            assert MORE <= set(got["old_repeat"][side]) and not MORE & set(plain["old_repeat"][side])
            for field in {"p_value", "beyond_noise"} | MORE:
                got["old_repeat"][side].pop(field), plain["old_repeat"][side].pop(field, None)
        assert (more, got) == (code, plain)


def test_missing_scores_stay_unknown_with_groups(call, made):  # noqa: F811
    plan, results, gate = made
    plan["groups"] = dict.fromkeys(plan["scenarios"], "one")
    repeat = again(results, names(0))
    repeat["rows"][0]["passed"] = None
    assert call(plan, results, gate, repeat)[1]["old_repeat"]["recovered"] is None


@pytest.mark.parametrize("edit", [
    lambda g: g.pop("t0"), lambda g: g.update(t9="a"), lambda g: g.update(t0=""), lambda g: g.update(t0=None),
    lambda g: g.update(t0=["a"]), lambda g: g.clear(),
])
def test_groups_must_cover_the_roster(call, made, edit):  # noqa: F811
    plan, results, gate = deepcopy(made)
    plan["groups"] = dict.fromkeys(plan["scenarios"], "a")
    assert call(plan, results, gate)[0] == 0
    edit(plan["groups"])
    assert call(plan, results, gate)[0] == 2
