from itertools import combinations
import json
import random
import time

import pytest

from evolution.verification import transcript_ceiling as tc


def panel(rows):
    """rows: (visible, group, label); visible becomes the recorded outcomes."""
    views = {f"c{i}": dict(request={"q": 1}, outcomes=v) for i, (v, _, _) in enumerate(rows)}
    labels = {f"c{i}": dict(group=g, label=y) for i, (_, g, y) in enumerate(rows)}
    return views, labels


def score(rows, **kw):
    return tc.evaluate(*panel(rows), **kw)


def brute(rows, bad):
    """Every subset of visible inputs, scored straight from the rows."""
    names = sorted({v for v, _, _ in rows})
    by_harm, by_group = {}, {}
    for size in range(len(names) + 1):
        for chosen in combinations(names, size):
            taken = [(g, y) for v, g, y in rows if v in chosen]
            gain = sum(y == "gain" for _, y in taken)
            hurt = [g for g, y in taken if y in bad]
            by_harm[len(hurt)] = max(by_harm.get(len(hurt), 0), gain)
            by_group[len(set(hurt))] = max(by_group.get(len(set(hurt)), 0), gain)

    def pareto(best):
        out = []
        for used in sorted(best):
            if not out or best[used] > out[-1][1]:
                out.append([used, best[used]])
        return out
    return pareto(by_harm), pareto(by_group)


def random_rows(rng):
    inputs, groups = rng.randint(1, 8), rng.randint(1, 6)
    return [(rng.randrange(inputs), f"g{rng.randrange(groups)}", rng.choice(["gain", "gain", "harm", "neutral"]))
            for _ in range(rng.randint(1, 26))]


@pytest.mark.parametrize("strict", [False, True])
def test_matches_brute_force(strict):
    rng = random.Random(136 + strict)
    for _ in range(400):
        rows = random_rows(rng)
        by_harm, by_group = brute(rows, ("harm", "neutral") if strict else ("harm",))
        target = rng.randint(0, 20)
        got = score(rows, neutral_is_harm=strict, target=target)
        assert got["harm_frontier"] == by_harm
        assert got["groups_exact"] and got["group_frontier"] == [[k, g, g] for k, g in by_group]
        need = next((h for h, g in by_harm if g >= target), None)
        units = next((k for k, g in by_group if g >= target), None)
        assert got["target"] == dict(gains=target, attainable=need is not None,
                                     min_harms=need, min_groups=[units, units])


def test_capped_bounds_bracket_brute_force(monkeypatch):
    monkeypatch.setattr(tc, "_STATES", 1)
    rng, loose = random.Random(7), 0
    for _ in range(400):
        rows = random_rows(rng)
        truth = brute(rows, ("harm",))[1]
        got = score(rows, target=6)
        loose += not got["groups_exact"]

        def at(points, k, col):
            return max(p[col] for p in points if p[0] <= k)
        for k in range(7):
            assert at(got["group_frontier"], k, 1) <= at(truth, k, 1) <= at(got["group_frontier"], k, 2)
        need = next((k for k, g in truth if g >= 6), None)
        low, high = got["target"]["min_groups"]
        assert (low is high is None) if need is None else low <= need <= high
    assert loose  # Some panels must actually exercise the gap.


@pytest.mark.parametrize("a, b", [
    (1, True), (1, 1.0), (0, False), (0.0, -0.0), (None, "None;"), (1, "1"), ([], {}),
    ([1, 2], [2, 1]), ([[1], 2], [[1, 2]]), (["a", "b"], ["ab", ""]), ("e\u0301", "\u00e9"),
    ({"a": 1, "b": 2}, {"b": 2, "a": 1}), ({"a": None}, {}), ("a\r\n", "a\n"), (10**400, 10**400 + 1)])
def test_distinct_inputs_stay_apart(a, b):
    assert score([(a, "g", "gain"), (b, "g", "harm")])["zero_harm_gains"] == 1
    assert score([(a, "g", "gain"), (a, "g", "harm")])["zero_harm_gains"] == 0


def test_request_and_outcomes_both_count_without_running_together():
    views = {"a": dict(request=[1], outcomes=2), "b": dict(request=1, outcomes=[2]), "c": dict(request=[1], outcomes=3),
             "d": dict(request=[2], outcomes=2), "e": dict(request=[1], outcomes=2)}
    assert tc.partition(views) == [["a", "e"], ["b"], ["c"], ["d"]]


def test_mapping_order_is_explicit_and_lists_always_count():
    rows = [({"o": {"a": 1, "b": 2}}, "g", "gain"), ({"o": {"b": 2, "a": 1}}, "g", "harm")]
    assert score(rows)["classes"] == 2
    assert score(rows, mapping_order=False)["classes"] == 1
    assert score([([1, 2], "g", "gain"), ([2, 1], "g", "harm")], mapping_order=False)["classes"] == 2


def test_hidden_fields_never_split_a_class():
    # Keying on the group would report one free gain that no selector could collect.
    rows = [("same", "a", "gain"), ("same", "b", "harm")]
    got = score(rows)
    assert (got["classes"], got["cross_group_classes"], got["zero_harm_gains"]) == (1, 1, 0)
    assert got["harm_frontier"] == [[0, 0], [1, 1]]
    leaked = score([([g, v], g, y) for v, g, y in rows])
    assert (leaked["zero_harm_gains"], leaked["cross_group_classes"]) == (1, 0)


def test_labels_and_ids_do_not_move_the_partition():
    rng = random.Random(3)
    rows = random_rows(rng)
    views, labels = panel(rows)
    shape = tc.partition(views)
    for _ in range(20):
        values = list(labels.values())
        rng.shuffle(values)
        got = tc.evaluate(views, dict(zip(labels, values)))
        assert (got["classes"], got["cases"]) == (len(shape), len(rows))
    order = list(views)
    rng.shuffle(order)
    assert tc.evaluate({k: views[k] for k in order}, labels) == tc.evaluate(views, labels)


def test_greedy_ratio_misses_the_integer_frontier():
    # Best ratio first takes 6/1, leaving no room for the 10 available at two harms.
    rows = [("x", "g", "gain")] * 6 + [("x", "g", "harm")]
    for name in "yz":
        rows += [(name, "g", "gain")] * 10 + [(name, "g", "harm")] * 2
    assert score(rows)["harm_frontier"] == [[0, 0], [1, 6], [2, 10], [3, 16], [4, 20], [5, 26]]


def test_unattainable_midpoints_are_not_interpolated():
    rows = [("x", "g", "gain")] * 3 + [("x", "g", "harm")] * 2
    got = score(rows, target=1)
    assert got["harm_frontier"] == [[0, 0], [2, 3]]
    assert got["target"]["min_harms"] == 2


def test_fewest_harms_and_fewest_groups_can_need_different_choices():
    rows = [("x", "a", "gain")] * 2 + [("x", "a", "harm")] * 3
    rows += [("y", "a", "gain")] * 2 + [("y", "b", "harm"), ("y", "c", "harm")]
    goal = score(rows, target=2)["target"]
    assert (goal["min_harms"], goal["min_groups"]) == (2, [1, 1])


def test_harming_one_group_twice_counts_once():
    rows = [(v, "a", y) for v in "xy" for y in ("gain", "harm")]
    got = score(rows, target=2)
    assert got["target"] == dict(gains=2, attainable=True, min_harms=2, min_groups=[1, 1])


def test_summing_gains_by_group_is_wrong_for_linked_groups():
    # Each group touches two gains, yet accepting any one class harms two groups.
    rows = [(v, g, y) for v, pair in (("x", "ab"), ("y", "bc"), ("z", "ca"))
            for g, y in ((pair[0], "gain"), (pair[0], "harm"), (pair[1], "harm"))]
    assert score(rows)["group_frontier"] == [[0, 0, 0], [2, 1, 1], [3, 3, 3]]


def test_neutral_is_reported_only_when_requested():
    rows = [("x", "g", "gain"), ("x", "g", "neutral")]
    assert score(rows)["zero_harm_gains"] == 1
    assert score(rows, neutral_is_harm=True)["harm_frontier"] == [[0, 0], [1, 1]]


def test_unreachable_target():
    goal = score([("x", "g", "gain")], target=2)["target"]
    assert goal == dict(gains=2, attainable=False, min_harms=None, min_groups=[None, None])


def test_large_linked_panel_stays_bounded():
    # Each 60-group ring has over a trillion harmed-group unions.
    rows = [((r, i), f"r{r}g{(i + d) % 60}", y) for r in range(10) for i in range(60)
            for d, y in ((0, "gain"), (0, "harm"), (1, "harm"))]
    rows = [(list(v), g, y) for v, g, y in rows]
    start = time.process_time()
    got = score(rows, target=30)
    assert time.process_time() - start < 20
    assert not got["groups_exact"]
    assert got["group_frontier"][-1] == [600, 600, 600]
    low, high = got["target"]["min_groups"]
    assert low <= 31 <= high  # A 31-group arc is the cheapest way to 30 gains.
    assert high - low <= 1
    json.dumps(got, allow_nan=False)


def test_nested_shared_and_cyclic_inputs():
    deep = []
    for _ in range(5000):
        deep = [deep]
    assert score([(deep, "g", "gain")])["classes"] == 1
    twin = [1]
    assert score([([twin, twin], "g", "gain"), ([[1], [1]], "g", "harm")])["classes"] == 1
    loop = []
    loop.append(loop)
    with pytest.raises(ValueError, match="cyclic"):
        score([(loop, "g", "gain")])


class Text(str):
    pass


@pytest.mark.parametrize("value", [float("nan"), float("inf"), (1,), {1: 2}, {1}, b"x", Text("x")])
def test_non_json_inputs_are_refused(value):
    with pytest.raises(ValueError):
        score([(value, "g", "gain")])


def test_cycles_rejected_before_expansion_but_shared_lists_allowed(monkeypatch):
    monkeypatch.setattr(tc, "_NODES", 100)
    loop = []
    loop.extend([loop] * 16)
    with pytest.raises(ValueError, match="cyclic container"):
        score([(loop, "g", "gain")])
    shared = [1]
    assert score([([shared, shared], "g", "gain"), ([[1], [1]], "h", "harm")])["classes"] == 1


def test_non_string_equality_cannot_assign_a_label():
    from unittest.mock import ANY
    with pytest.raises(ValueError):
        score([("x", "g", ANY)])


def test_malformed_panels_are_refused():
    views, labels = panel([("x", "g", "gain"), ("y", "g", "harm")])
    bad = [({}, {}), (views, {"c0": labels["c0"]}), (views, {**labels, "c9": labels["c0"]}),
           ({**views, "c1": {**views["c1"], "group": "g"}}, labels),
           (views, {**labels, "c1": dict(group="g", label="loss")}),
           (views, {**labels, "c1": dict(group=" ", label="harm")})]
    for pair in bad:
        with pytest.raises(ValueError):
            tc.evaluate(*pair)
    for kw in (dict(target=True), dict(target=-1), dict(neutral_is_harm=1), dict(mapping_order=0)):
        with pytest.raises(ValueError):
            tc.evaluate(views, labels, **kw)
