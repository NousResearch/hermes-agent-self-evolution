"""Bound a shortlist's success advantage without dropping ungraded proposals."""
from fractions import Fraction


def bounds(plan, observed, *, suggest=False):
    if not isinstance(plan, dict) or not plan or not isinstance(observed, dict):
        raise ValueError("expected a nonempty roster and an outcome map")
    weights = {}
    for group, roster in plan.items():
        if not group.strip() or not isinstance(roster, dict) or not any(roster.values()):
            raise ValueError("each decision needs at least one selected proposal")
        selected = sum(v is True for v in roster.values())
        for key, pick in roster.items():
            if not key.strip() or key in weights or type(pick) is not bool:
                raise ValueError("expected globally unique proposal IDs and boolean selections")
            # Both policies see the SAME outcome, including for missing proposals.
            share = Fraction(1, selected) if pick else 0
            weights[key] = (share - Fraction(1, len(roster))) / len(plan)
    if observed.keys() - weights.keys() or any(type(v) is not bool for v in observed.values()):
        raise ValueError("expected boolean outcomes for planned proposals only")

    known = sum((weights[k] for k, passed in observed.items() if passed), Fraction())
    missing = [v for k, v in weights.items() if k not in observed]
    lower = known + sum(v for v in missing if v < 0)
    upper = known + sum(v for v in missing if v > 0)
    result = {"decisions": len(plan), "proposals": len(weights), "unknown": len(missing),
              "lower": str(lower), "upper": str(upper), "hold": lower <= 0}
    if suggest:
        # Resolving a grade removes its entire interval, regardless of the answer.
        key = None
        if lower <= 0 < upper:
            key = min(weights.keys() - observed.keys(), key=lambda k: (-abs(weights[k]), k))
        result["next"] = key
        result["width_drop"] = str(abs(weights[key])) if key is not None else "0"
    return result
