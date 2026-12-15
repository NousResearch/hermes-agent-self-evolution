"""Fixed-panel feasibility, not an interim effect estimate or funding authorization."""
from decimal import Decimal
from fractions import Fraction


def screen(*, model, provider, control, candidate, min_saving_pct):
    if not isinstance(model, str) or not model.strip():
        raise ValueError("expected one model")
    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("expected one provider")
    if type(min_saving_pct) is not int or not 0 <= min_saving_pct <= 100:
        raise ValueError("expected integer saving percentage from 0 to 100")
    if not isinstance(control, dict) or not isinstance(candidate, dict) or candidate.keys() - control.keys():
        raise ValueError("candidate must be a subset of the control panel")
    seen = set()

    def measure(arm):
        paid = Fraction(0)
        verified = set()
        for key, case in arm.items():
            if case.keys() != {"verified", "receipts"} or type(case["verified"]) is not bool:
                raise ValueError("expected boolean verdict and receipts")
            if case["verified"]:
                verified.add(key)
            rows = case["receipts"]
            if not isinstance(key, str) or not key.strip() or not isinstance(rows, list) or not rows:
                raise ValueError("each attempt needs an ID and at least one receipt")
            for row in rows:
                if not isinstance(row, dict) or row.get("models") != [model]:
                    raise ValueError("missing or mismatched request model")
                rid, cost = row["id"], row["cost"]
                if not isinstance(rid, str) or not rid.strip() or rid in seen or row["provider"] != provider:
                    raise ValueError("missing, duplicate or mismatched receipt")
                seen.add(rid)
                if type(cost) not in (int, Decimal) or not 0 <= cost < Decimal("Infinity"):
                    raise ValueError("expected finite nonnegative decimal cost")
                if isinstance(cost, Decimal) and abs(cost.adjusted()) > 1000:
                    raise ValueError("unsupported receipt precision")
                cache = row.get("cache", {})
                if not isinstance(cache, dict):
                    raise ValueError("invalid cache details")
                reads = cache.get("cached_tokens", 0)
                writes = cache.get("cache_write_tokens", 0)
                counters = (row["prompt"], row["output"], reads, writes)
                if any(type(n) is not int or n < 0 for n in counters) or reads + writes > row["prompt"]:
                    raise ValueError("invalid token counts")
                paid += Fraction(cost)
        return paid, verified

    baseline, passes = measure(control)
    spent, wins = measure(candidate)
    if not passes or not baseline:
        raise ValueError("need positive control spend and verified successes")
    remaining = len(control) - len(candidate)
    lost = passes.intersection(candidate) - wins
    # Give the candidate every remaining success at zero additional cost.
    if lost:
        decision = "stop_regression"
    elif spent * len(passes) * 100 > baseline * (100 - min_saving_pct) * (len(wins) + remaining):
        decision = "stop_cost"
    else:
        decision = "continue" if remaining else "met"
    return dict(decision=decision, remaining=remaining, lost=sorted(lost),
                control_verified=len(passes), candidate_verified=len(wins))
