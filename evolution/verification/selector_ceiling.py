"""Free hindsight choice on recorded pairs; never a deployment decision."""
from decimal import Decimal
from fractions import Fraction
import re

from .futility import _measure, _settings

_LIMIT = 4096
_UNSET = object()


def _classify(rows):
    frontier = [(0, 0)]
    for choices in rows:
        # A dominated partial assignment cannot win with a suffix its dominator loses.
        points = sorted(((x + a, y + b) for x, y in frontier for a, b in choices), reverse=True)
        frontier = []
        for x, y in points:
            if not frontier or y > frontier[-1][1]:
                frontier.append((x, y))
                if len(frontier) > _LIMIT:
                    return "unresolved"
    return "possible" if any(x >= 0 and y >= 0 for x, y in frontier) else "impossible"


def screen(*, model, provider, pairs, min_saving_pct, observations=_UNSET, selector_cost=0, selector_ns=0):
    if (type(selector_cost) not in (int, Decimal) or selector_cost < 0
            or isinstance(selector_cost, Decimal) and (not selector_cost.is_finite() or abs(selector_cost.adjusted()) > 1000)
            or type(selector_ns) is not int or selector_ns < 0):
        raise ValueError("expected nonnegative per-case overhead")
    fee = Fraction(selector_cost)
    _settings(model, provider, min_saving_pct)
    if not isinstance(pairs, list) or not pairs or not min_saving_pct:
        raise ValueError("expected nonempty pairs and positive target")
    ids, receipts, data = set(), set(), []
    for pair in pairs:
        if pair.keys() != {"id", "control", "variant"} or pair["id"] in ids:
            raise ValueError("expected unique paired cases")
        key = pair["id"]
        ids.add(key)
        choices = []
        for name in ("control", "variant"):
            arm = pair[name]
            if arm.keys() != {"verified", "receipts", "elapsed_ns"}:
                raise ValueError("invalid arm")
            ns = arm["elapsed_ns"]
            if type(ns) is not int or ns <= 0:
                raise ValueError("expected positive elapsed nanoseconds")
            case = {k: arm[k] for k in ("verified", "receipts")}
            spend, wins = _measure({key: case}, model, provider, receipts)
            if not choices or wins or not choices[0][2]:
                choices.append((spend, ns, len(wins)))
        data.append(choices)
    cost, elapsed, hits = (sum(row[0][i] for row in data) for i in range(3))
    if not cost or not hits:
        raise ValueError("need positive control cost and successes")
    # Cross-multiply each per-success target; both differences must be nonnegative.
    keep = 100 - min_saving_pct
    rows = [[(keep * cost * win - 100 * hits * (c + fee), keep * elapsed * win - 100 * hits * (t + selector_ns))
             for c, t, win in choices] for choices in data]
    if observations is not _UNSET:
        if (not isinstance(observations, dict) or observations.keys() != ids
                or not all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for v in observations.values())):
            raise ValueError("expected one observation SHA-256 per case")
        grouped = {}
        for pair, options in zip(pairs, rows):
            key = observations[pair["id"]]
            # A lost pass removes the variant for this entire group, regardless of order.
            prior = grouped.get(key, [(0, 0), (0, 0)])
            grouped[key] = [(x + a, y + b) for (x, y), (a, b) in zip(prior, options)]
        rows = list(grouped.values())
    money, time = (sum(max(item[i] for item in row) for row in rows) >= 0 for i in range(2))
    decision = _classify(rows) if money and time else "impossible"
    report = dict(decision=decision, cost_possible=money, time_possible=time, cases=len(data))
    if observations is not _UNSET:
        report["observations"] = len(rows)
    return report