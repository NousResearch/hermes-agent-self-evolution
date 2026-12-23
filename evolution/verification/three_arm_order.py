"""Preflight three-arm experiments for confounding by order, not statistical power.

One triple per (case, route), in execution order. Within a route assume additive case,
position and direct arm effects plus an unrestricted ordered predecessor/current effect
at positions 2 and 3. No carry across triples. Subtract each triple's first observation.
The only way to eliminate the AB interaction is to observe both ABC and CAB: subtract
these differences to get C - A plus the common position gap. Three rotations give all
three equations; summing recovers the gap. Without a complete cycle each orientation
can provide at most one equation, insufficient for two contrasts and the gap.
Thus breaking identification costs the fewest copies of one rotation per orientation.
This is a design check, not evidence of an effect, independent cases or random dropout.
"""
from collections import Counter


def audit(panel):
    if not isinstance(panel, dict) or set(panel) != {"rows", "losses"}:
        raise ValueError("expected rows and losses")
    rows, losses = panel["rows"], panel["losses"]
    if type(losses) is not int or losses < 0:
        raise ValueError("losses must be a nonnegative number of whole cases")
    if not isinstance(rows, list) or not rows or len(rows) % 3:
        raise ValueError("expected consecutive triples of [case, route, arm]")
    routes, arms = {}, None
    for i in range(0, len(rows), 3):
        block = rows[i:i + 3]
        if any(not isinstance(r, list) or len(r) != 3 or not all(isinstance(x, str) and x.strip() for x in r)
               for r in block):
            raise ValueError("each row needs three nonempty strings")
        case, route, _ = block[0]
        order = tuple(r[2] for r in block)
        if arms is None:
            arms = sorted(order)
        if len(set(order)) != 3 or sorted(order) != arms or any(r[:2] != [case, route] for r in block):
            raise ValueError("each block needs the same three distinct arms on one case and route")
        cases = routes.setdefault(route, {})
        if case in cases:
            raise ValueError("repeated case on route")
        cases[case] = order
    a, b, c = arms
    result = {}
    for route, cases in routes.items():
        if cases.keys() != next(iter(routes.values())).keys():
            raise ValueError("routes must cover the same cases")
        counts = Counter(cases.values())
        distance = sum(min(counts[t[j:] + t[:j]] for j in range(3)) for t in [(a, b, c), (a, c, b)])
        result[route] = {"blocks": len(cases), "distance": distance}
    weakest = min(r["distance"] for r in result.values())
    return {"routes": result, "losses": losses, "identified": weakest > 0, "robust": weakest > losses}
