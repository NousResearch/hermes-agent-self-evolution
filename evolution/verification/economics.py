"""Descriptive economics for one model, provider and experimental arm."""

import math


def summarize(model: str, attempts: dict[str, list[dict]], verified: set[str]) -> dict:
    """Charge every metered attempt; verification comes from an external grader.

    Each attempt contains one normalized row per request, including retries.
    Use only counters where prompt includes cache reads. No rate-card inference.
    """
    if not isinstance(model, str) or not model.strip():
        raise ValueError("expected one model")
    if not isinstance(attempts, dict) or not attempts:
        raise ValueError("expected metered attempts")
    if not isinstance(verified, (set, frozenset)) or not verified.issubset(attempts):
        raise ValueError("verified IDs must be a subset of attempt IDs")
    prompt = output = cached = reports = 0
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
    cost = math.fsum(costs)
    complete = reports == len(costs)
    return {
        "model": model, "attempts": len(attempts), "verified": len(verified),
        "requests": len(costs), "prompt": prompt, "output": output, "cost": cost,
        "cost_per_verified": cost / len(verified) if verified else None,
        "cache_reports": reports, "cached": cached if complete else None,
        "prompt_minus_cached": prompt - cached if complete else None,
    }