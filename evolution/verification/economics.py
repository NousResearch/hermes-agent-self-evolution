"""Descriptive economics for one model, provider and experimental arm."""

import math
from fractions import Fraction


def summarize(model: str, attempts: dict[str, list[dict]], verified: set[str]) -> dict:
    """Charge every metered attempt; verification comes from an external grader.

    Each attempt contains one normalized row per request, including retries.
    Use inclusive prompts with disjoint cache reads/writes. No rate-card inference.
    """
    if not isinstance(model, str) or not model.strip():
        raise ValueError("expected one model")
    if not isinstance(attempts, dict) or not attempts:
        raise ValueError("expected metered attempts")
    if not isinstance(verified, (set, frozenset)) or not verified.issubset(attempts):
        raise ValueError("verified IDs must be a subset of attempt IDs")
    prompt = output = cached = reports = writes = write_reports = 0
    costs = []
    for key, rows in attempts.items():
        if not isinstance(key, str) or not key.strip() or not isinstance(rows, list) or not rows:
            raise ValueError("each attempt needs an ID and at least one receipt")
        for row in rows:
            if not isinstance(row, dict) or row.get("models") != [model]:
                raise ValueError("missing or mismatched request model")
            for field in ("prompt", "output"):
                if type(row.get(field)) is not int or row[field] < 0:
                    raise ValueError("invalid token count")
            price = row.get("cost")
            if type(price) not in (int, float) or price < 0 or not math.isfinite(price):
                raise ValueError("invalid reported cost")
            prompt += row["prompt"]
            output += row["output"]
            costs.append(price)
            cache = row.get("cache", {})
            if not isinstance(cache, dict):
                raise ValueError("invalid cache details")
            if "cached_tokens" in cache:
                count = cache["cached_tokens"]
                if type(count) is not int or not 0 <= count <= row["prompt"]:
                    raise ValueError("invalid cached prompt count")
                reports += 1
                cached += count
            if "cache_write_tokens" in cache:
                written = cache["cache_write_tokens"]
                if (type(written) is not int or written < 0
                        or written + cache.get("cached_tokens", 0) > row["prompt"]):
                    raise ValueError("invalid cache writes")
                write_reports += 1
                writes += written
    cost = math.fsum(costs)
    complete = reports == len(costs)
    return {
        "model": model, "attempts": len(attempts), "verified": len(verified),
        "requests": len(costs), "prompt": prompt, "output": output, "cost": cost,
        "cost_per_verified": cost / len(verified) if verified else None,
        "cache_reports": reports, "cached": cached if complete else None,
        "prompt_minus_cached": prompt - cached if complete else None,
        "cache_write_reports": write_reports,
        "cache_writes": writes if write_reports == len(costs) else None,
    }

def generation_budget(*, model, provider, attempts, verified, objective, uses,
                      saving_fraction, generation_cost, per_use_cost):
    """Project a scenario; never authorize spend or infer a quality improvement."""
    if not isinstance(verified, list) or not verified or len(set(verified)) != len(verified):
        raise ValueError("expected distinct verified attempt IDs")
    if type(uses) is not int or uses < 1 or objective not in ("efficiency", "quality", "research"):
        raise ValueError("invalid horizon or objective")
    for value in (generation_cost, per_use_cost, saving_fraction):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("expected finite nonnegative scenario inputs")
    if saving_fraction > 1:
        raise ValueError("saving fraction exceeds one")
    summarize(model, attempts, set(verified))
    rows = [row for group in attempts.values() for row in group]
    if (not isinstance(provider, str) or not provider.strip()
            or any(row.get("provider") != provider for row in rows)):
        raise ValueError("missing or mismatched baseline provider")
    baseline = sum(Fraction(str(row["cost"])) for row in rows) / len(verified)
    fixed = Fraction(str(generation_cost))
    marginal = Fraction(str(per_use_cost))
    gain = baseline * Fraction(str(saving_fraction)) - marginal
    net = uses * gain - fixed
    decision = "feasible" if net > 0 else "reject"
    return dict(decision=decision if objective == "efficiency" else "review",
                baseline_per_verified=float(baseline), net_saving=float(net),
                minimum_uses=fixed // gain + 1 if gain > 0 else None,
                possible_at_full_saving=uses * (baseline - marginal) > fixed)

def cache_sensitivity(*, model, provider, control, variant, residual_tokens,
                      write_premium_per_million):
    """Bound variant minus control cost under independent loss of excess reads."""
    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("expected one provider")
    if type(residual_tokens) is not int or residual_tokens < 0:
        raise ValueError("expected a nonnegative token offset")
    if (type(write_premium_per_million) not in (int, float)
            or not 0 < write_premium_per_million < math.inf):
        raise ValueError("expected a positive write minus read price")
    summarize(model, {"control": control, "variant": variant}, set())
    premium = Fraction(str(write_premium_per_million)) / 1_000_000

    def arm(rows):
        previous = excess = 0
        for row in rows:
            current = row["prompt"] - residual_tokens
            reads = row["cache"]["cached_tokens"]
            writes = row["cache"]["cache_write_tokens"]
            if (row.get("provider") != provider or type(writes) is not int or writes < 0
                    or reads + writes != current or current < previous):
                raise ValueError("expected one route and growing, fully accounted prompts")
            excess += max(0, reads - previous)
            previous = current
        return sum(Fraction(str(row["cost"])) for row in rows), excess

    a, left = arm(control)
    b, right = arm(variant)
    delta = b - a
    low, high = delta - premium * left, delta + premium * right
    decision = "variant" if high < 0 else "control" if low > 0 else "replicate"
    return dict(decision=decision, control_excess=left, variant_excess=right,
                observed_delta=float(delta), both_adjusted_delta=float(delta + premium * (right - left)),
                minimum_delta=float(low), maximum_delta=float(high))
