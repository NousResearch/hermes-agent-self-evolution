"""Would the queue comparison change if proposals had arrived in another order?

``queue_outcome`` replays one recorded order. Here the order is random: each next proposal is
drawn from those left with probability proportional to its weight (Plackett-Luce), and both
gates see the same draw. Results are exact fractions, not samples. The walk only needs to know
how many proposals of each interchangeable kind have gone by, not in which order, so it visits
at most 2**n sets rather than n! orders, and far fewer when the budget is small.

This reuses each recorded decision at every position. It is wrong for a gate whose verdict or
cost depends on what it saw before.
"""
from collections import Counter, defaultdict
from fractions import Fraction

from .queue_outcome import ARMS, evaluate, need

ENDS = ("solved", "harmed", "abstained")
MAX_STATES = 100_000
MAX_STATE_SLOTS = 1_600_000
MAX_BITS = 4096


def _bounded(value):
    need(value.denominator.bit_length() <= MAX_BITS, "exact order fraction is too large")
    return value


def walk(items, budget):
    """Exact joint outcome of one queue.

    ``items`` holds ``(weight, label, (accepted, checks), (accepted, checks))`` with the control
    decision first. Returns {(control end, treatment end): probability} and expected checks per arm.
    """
    kinds = list(Counter(items).items())
    limit = min(MAX_STATES, MAX_STATE_SLOTS // len(kinds)) if kinds else MAX_STATES
    total = sum(weight * n for (weight, *_), n in kinds)
    # A state is (proposals of each kind gone by, control end, treatment end); None is still running.
    layer, done, checks, seen = {((0,) * len(kinds), None, None): Fraction(1)}, defaultdict(Fraction), [Fraction(0)] * 2, 0
    for _ in items:
        following = defaultdict(Fraction)
        for (gone, *ends), p in layer.items():
            left = total - sum(n * kind[0] for n, (kind, _) in zip(gone, kinds))
            spent = [sum(n * kind[2 + arm][1] for n, (kind, _) in zip(gone, kinds)) for arm in (0, 1)]
            for i, ((weight, label, *steps), size) in enumerate(kinds):
                if gone[i] == size:
                    continue
                q, after = p * Fraction(weight * (size - gone[i]), left), list(ends)
                for arm, (accepted, cost) in enumerate(steps):
                    if ends[arm] is not None:
                        continue
                    if spent[arm] + cost > budget:
                        after[arm] = "abstained"
                        continue
                    checks[arm] = _bounded(checks[arm] + q * cost)
                    if accepted:
                        after[arm] = label
                if None in after:
                    key = ((*gone[:i], gone[i] + 1, *gone[i + 1:]), *after)
                    if key not in following:
                        need(seen < limit, "queue has too many distinct proposals for an exact order analysis")
                        seen += 1
                    following[key] = _bounded(following[key] + q)
                else:
                    done[tuple(after)] = _bounded(done[tuple(after)] + q)
        layer = following
    for (_, *ends), p in layer.items():
        done[tuple(end or "abstained" for end in ends)] += p
    return dict(done), checks


def check_weights(weights, proposals):
    need(type(weights) is dict and weights and "equal" not in weights
         and all(type(name) is str and name.strip() for name in weights),
         'expected named weight scenarios; "equal" is always reported')
    for table in weights.values():
        need(type(table) is dict and table.keys() == proposals, "each scenario must weigh exactly the planned proposals")
        need(all(type(w) is int and w > 0 for w in table.values()), "weights must be positive whole numbers")


def order_sensitivity(plan, traces, labels, weights):
    """Expected paired changes under each weight scenario, and their range over every order.

    Points are treatment minus control, averaged within a workflow and then over workflows.
    """
    evaluate(plan, traces, labels)  # Refuse everything the recorded replay refuses.
    check_weights(weights, labels.keys())
    episodes, budget = plan["episodes"], plan["budget"]
    rows = [traces[arm]["decisions"] for arm in ARMS]
    need(all(step is not None for arm in rows for steps in arm.values() for step in steps),
         "another order can reach every proposal, so every decision must be recorded")
    size = Counter(row["workflow"] for row in episodes.values())
    memo = {}

    def solve(table):
        points, checks, bounds = Counter(), Counter(), defaultdict(Counter)
        for key, row in episodes.items():
            items = tuple(sorted((table[c[0]], labels[c[0]], tuple(c[1:]), tuple(t[1:]))
                                 for c, t in zip(rows[0][key], rows[1][key])))
            if items not in memo:
                memo[items] = walk(items, budget)
            joint, spent = memo[items]
            share = Fraction(100, size[row["workflow"]] * len(size))
            for end in ENDS:
                gained = sum(p for (c, t), p in joint.items() if c != end == t)
                lost = sum(p for (c, t), p in joint.items() if c == end != t)
                points[end] += share * (gained - lost)
                if end == "solved":
                    points["gained"] += share * gained
                    points["lost"] += share * lost
                # Weights are positive, so every possible pair of ends is present here.
                change = [(t == end) - (c == end) for c, t in joint]
                bounds[end]["lowest"] += share * min(change)
                bounds[end]["highest"] += share * max(change)
            for arm, n in zip(ARMS, spent):
                checks[arm] += n
        change = {end: float(points[end]) for end in ENDS}
        return (dict(change=change, solved_gained=float(points["gained"]), solved_lost=float(points["lost"]),
                     expected_checks={arm: float(checks[arm]) for arm in ARMS}),
                {end: {k: float(v) for k, v in b.items()} for end, b in bounds.items()})

    equal, any_order = solve(dict.fromkeys(labels, 1))
    return dict(scope="same recorded decisions in other orders; not permission to apply",
                scenarios={"equal": equal, **{name: solve(table)[0] for name, table in weights.items()}},
                any_order=any_order)
