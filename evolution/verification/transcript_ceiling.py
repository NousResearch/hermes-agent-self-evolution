"""Hindsight accept/hold ceiling for a selector that sees only a request and its outcomes.

A deterministic, stateless selector must give one verdict to every case whose
visible input is identical, so equal inputs form one all-or-nothing class.
``partition`` builds those classes from ``views`` alone; IDs, groups and labels
are joined afterwards and can never split a class.

Equivalence is exact and typed: ``True``, ``1`` and ``1.0`` differ, as do ``0.0``
and ``-0.0``, and strings are not normalised. List order always counts. Mapping
order counts by default because a selector can iterate a dict or read its JSON
text; pass ``mapping_order=False`` only if the real input sorts its keys.
Splitting too finely merely loosens the ceiling; merging inputs the selector can
tell apart makes it wrong. Shared references are compared by value.

The result bounds this panel in hindsight. It is not a policy, a prediction or a
promotion decision. State, case order, extra inputs and randomised verdicts are
outside it (randomising can raise *expected* gains at a nonzero harm budget, but
not at zero harm). Cases that never reached the selector must be left out.

Gains against harmed cases is a knapsack solved exactly in O(classes * harms).
Gains against harmed groups is NP-hard once a class harms several groups
(densest-k-subgraph), so linked groups are solved exactly up to ``_STATES``
partial unions and otherwise reported as certified lower and upper bounds.
"""
from collections import defaultdict
from fractions import Fraction
import math

_STATES = 4096
_NODES = 1_000_000


def _key(value, mapping_order):
    """Injective text encoding of a JSON value; iterative, so depth cannot overflow."""
    out, stack, left = [], [(False, value)], _NODES
    active = set()
    while stack:
        done, item = stack.pop()
        if done is None:
            active.remove(item)
            continue
        if done:
            out.append(item)
            continue
        left -= 1
        if left < 0:
            raise ValueError("input is cyclic or too large")
        kind = type(item)
        if kind is dict or kind is list:
            if id(item) in active:
                raise ValueError("cyclic container")
            if len(item) > left:
                raise ValueError("input is too large")
            active.add(id(item))
            stack.append((None, id(item)))
        if item is None or kind is bool:
            out.append(f"{item};")
        elif kind is int:
            out.append(f"i{item:x};")
        elif kind is float and math.isfinite(item):
            out.append(f"f{item.hex()};")
        elif kind is str:
            out.append(f"s{len(item)}:{item}")
        elif kind is list:
            out.append(f"l{len(item)}:")
            stack.extend((False, child) for child in reversed(item))
        elif kind is dict:
            if any(type(name) is not str for name in item):
                raise ValueError("expected string mapping keys")
            out.append(f"d{len(item)}:")
            for name in reversed(item if mapping_order else sorted(item)):
                stack.append((False, item[name]))
                stack.append((True, f"s{len(name)}:{name}"))
        else:
            raise ValueError("expected finite JSON values of exact built-in types")
    return "".join(out)


def partition(views, *, mapping_order=True):
    """Group case IDs by exact visible input. Takes no groups or labels by design."""
    if type(views) is not dict or not views or type(mapping_order) is not bool:
        raise ValueError("expected nonempty views keyed by case ID and a boolean mapping_order")
    classes = defaultdict(list)
    for case, view in views.items():
        if type(case) is not str or not case.strip():
            raise ValueError("expected nonblank string case IDs")
        if type(view) is not dict or view.keys() != {"request", "outcomes"}:
            raise ValueError("expected exactly request and outcomes")
        classes[tuple(_key(view[k], mapping_order) for k in ("request", "outcomes"))].append(case)
    return list(classes.values())


def _harm_frontier(items):
    """Undominated attainable [harms, gains] points; each item is all-or-nothing."""
    best = [0]
    for gain, harm in items:
        grown = best + [-1] * harm
        for used, total in enumerate(best):
            if total >= 0:
                grown[used + harm] = max(grown[used + harm], total + gain)
        best = grown
    points = []
    for used, total in enumerate(best):
        if total >= 0 and (not points or total > points[-1][1]):
            points.append([used, total])
    return points


def _components(sets):
    """Split {harmed groups: gain} into independent parts sharing no group."""
    parent = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for groups in sets:
        first, *rest = groups
        parent.setdefault(first, first)
        for group in rest:
            parent.setdefault(group, group)
            parent[find(group)] = find(first)
    parts = defaultdict(dict)
    for groups, gain in sets.items():
        parts[find(next(iter(groups)))][groups] = gain
    return parts.values()


def _solve(sets):
    """Best gain with at most k harmed groups, as (lower, upper) lists over k."""
    names = set().union(*sets)
    unions = {frozenset(): 0}
    for groups, gain in sets.items():
        grown = dict(unions)
        for union, total in unions.items():
            joined = union | groups
            grown[joined] = max(grown.get(joined, 0), total + gain)
        unions = grown
        if len(unions) > _STATES:
            return _peel(sets, names), _share(sets, names)
    best = [0] * (len(names) + 1)
    for union, total in unions.items():
        best[len(union)] = max(best[len(union)], total)
    best = _climb(best)
    return best, best


def _climb(values):
    for k in range(1, len(values)):
        values[k] = max(values[k], values[k - 1])
    return values


def _peel(sets, names):
    """Attainable: repeatedly drop the group carrying the least remaining gain."""
    low = [0] * (len(names) + 1)
    for groups, gain in sets.items():
        low[len(groups)] = max(low[len(groups)], gain)
    member, weight = defaultdict(list), dict.fromkeys(names, 0)
    for groups, gain in sets.items():
        for group in groups:
            member[group].append(groups)
            weight[group] += gain
    alive, total = set(sets), sum(sets.values())
    while weight:
        low[len(weight)] = max(low[len(weight)], total)
        worst = min(weight, key=lambda g: (weight[g], g))
        for groups in member[worst]:
            if groups in alive:
                alive.remove(groups)
                total -= sets[groups]
                for group in groups:
                    weight[group] -= sets[groups]
        del weight[worst]
    return _climb(low)


def _share(sets, names):
    """Unbeatable: split each gain evenly over its groups, then take the top k groups.

    An accepted class has all its groups harmed, so it is fully paid for. A class
    harming more than k groups cannot be accepted with k and is not counted.
    """
    sized = defaultdict(list)
    for groups, gain in sets.items():
        sized[len(groups)].append((groups, gain))
    share, high = dict.fromkeys(names, Fraction(0)), [0]
    ranked = []
    for k in range(1, len(names) + 1):
        if k in sized:
            for groups, gain in sized[k]:
                for group in groups:
                    share[group] += Fraction(gain, k)
            ranked = sorted(share.values(), reverse=True)
            running = sum(ranked[:k], Fraction(0))
        elif ranked:
            running += ranked[k - 1]
        else:
            running = Fraction(0)
        high.append(math.floor(running))
    return high


def _join(left, right):
    """Max-plus convolution: spend k groups across two independent parts."""
    out = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            if a + b > out[i + j]:
                out[i + j] = a + b
    return out


def _group_frontier(free, sets):
    low = high = [free]
    for part in _components(sets):
        lower, upper = _solve(part)
        same = low is high and lower is upper
        low = _join(low, lower)
        high = low if same else _join(high, upper)
    return low, high


def evaluate(views, labels, *, neutral_is_harm=False, target=None, mapping_order=True):
    """Bound accepted gains by harmed cases and by harmed groups.

    ``views`` maps case ID to the selector's exact ``request`` and ``outcomes``.
    These are separate arguments: the outer wrapper and its key order are not visible.
    ``labels`` maps the same IDs to a hidden ``group`` and a ``label`` of gain,
    harm or neutral. ``target`` asks for the least harm reaching that many gains.
    """
    if type(neutral_is_harm) is not bool or target is not None and (type(target) is not int or target < 0):
        raise ValueError("expected a boolean neutral_is_harm and a nonnegative integer target")
    classes = partition(views, mapping_order=mapping_order)
    if type(labels) is not dict or labels.keys() != views.keys():
        raise ValueError("expected one label for every view and no others")
    for row in labels.values():
        if (type(row) is not dict or row.keys() != {"group", "label"}
                or type(row["group"]) is not str or not row["group"].strip()
                or type(row["label"]) is not str or row["label"] not in ("gain", "harm", "neutral")):
            raise ValueError("expected a nonblank group and a gain, harm or neutral label")
    bad = ("harm", "neutral") if neutral_is_harm else ("harm",)
    free = crossing = 0
    mixed, sets = [], defaultdict(int)
    for members in classes:
        rows = [labels[case] for case in members]
        crossing += len({row["group"] for row in rows}) > 1
        gain = sum(row["label"] == "gain" for row in rows)
        harmed = [row["group"] for row in rows if row["label"] in bad]
        if gain and harmed:
            mixed.append((gain, len(harmed)))
            sets[frozenset(harmed)] += gain
        else:
            free += gain  # A class without gains is never worth accepting.
    harms = [[used, free + total] for used, total in _harm_frontier(mixed)]
    low, high = _group_frontier(free, sets)
    report = dict(
        cases=len(views), classes=len(classes), mixed_classes=len(mixed),
        cross_group_classes=crossing, gains=free + sum(g for g, _ in mixed),
        zero_harm_gains=free, harm_frontier=harms, groups_exact=low == high,
        # [harmed groups, attained gains, gains that cannot be exceeded]
        group_frontier=[[k, a, b] for k, (a, b) in enumerate(zip(low, high))
                        if not k or a > low[k - 1] or b > high[k - 1]])
    if target is not None:
        def first(values):
            return next((k for k, total in enumerate(values) if total >= target), None)
        report["target"] = dict(
            gains=target, attainable=target <= report["gains"],
            min_harms=next((used for used, total in harms if total >= target), None),
            min_groups=[first(high), first(low)])
    return report
