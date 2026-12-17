"""Fixed-panel feasibility, not an interim effect estimate or funding authorization."""
from decimal import Decimal
from fractions import Fraction


def _settings(model, provider, min_saving_pct):
    if not isinstance(model, str) or not model.strip():
        raise ValueError("expected one model")
    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("expected one provider")
    if type(min_saving_pct) is not int or not 0 <= min_saving_pct <= 100:
        raise ValueError("expected integer saving percentage from 0 to 100")


def _measure(arm, model, provider, seen):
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


def screen(*, model, provider, control, candidate, min_saving_pct):
    _settings(model, provider, min_saving_pct)
    if not isinstance(control, dict) or not isinstance(candidate, dict) or candidate.keys() - control.keys():
        raise ValueError("candidate must be a subset of the control panel")
    seen = set()

    baseline, passes = _measure(control, model, provider, seen)
    spent, wins = _measure(candidate, model, provider, seen)
    return _decide(baseline, passes, spent, wins, candidate, len(control), min_saving_pct)


def _decide(baseline, passes, spent, wins, candidate, total, min_saving_pct):
    if not passes or not baseline:
        raise ValueError("need positive control spend and verified successes")
    remaining = total - len(candidate)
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

def all_routes(plan, evidence, commitment):
    """No early promotion. A lost paired pass alone can already disqualify a route."""
    if not isinstance(plan, dict) or plan.keys() != {"provider", "models", "tasks", "min_saving_pct"}:
        raise ValueError("invalid all-routes plan")
    models, tasks = plan["models"], plan["tasks"]
    for names in (models, tasks):
        if (not isinstance(names, list) or not names or len(set(names)) != len(names)
                or not all(isinstance(k, str) and k and k.strip() == k for k in names)):
            raise ValueError("expected unique nonempty names")
    if (len(models) < 2 or not isinstance(evidence, dict) or evidence.keys() != {"commitment", "observed"}
            or evidence["commitment"] != commitment or not isinstance(evidence["observed"], dict)
            or evidence["observed"].keys() != set(models)):
        raise ValueError("expected all planned models")
    provider, target = plan["provider"], plan["min_saving_pct"]
    seen, routes = set(), {}
    for model, arms in evidence["observed"].items():
        _settings(model, provider, target)
        if (not isinstance(arms, dict) or arms.keys() != {"control", "candidate"}
                or any(not isinstance(a, dict) or a.keys() - set(tasks) for a in arms.values())):
            raise ValueError("unexpected arm or task")
        control, candidate = arms["control"], arms["candidate"]
        baseline, passes = _measure(control, model, provider, seen)
        spent, wins = _measure(candidate, model, provider, seen)
        routes[model] = _progress(control, candidate, baseline, passes, spent, wins, len(tasks), target)
    return dict(decision=_joint(routes), routes=routes)


def _progress(control, candidate, baseline, passes, spent, wins, total, target):
    if len(control) == total:
        return _decide(baseline, passes, spent, wins, candidate, total, target)["decision"]
    if passes.intersection(candidate) - wins:
        return "stop_regression"
    return "continue" if control or candidate else "unrun"


def _joint(routes):
    if any(v.startswith("stop_") for v in routes.values()):
        return "stop_joint"
    return "met" if set(routes.values()) == {"met"} else "continue"
