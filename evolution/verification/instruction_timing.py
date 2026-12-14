"""Offline prerequisite timing screen; no authority to remove instructions."""


def _name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty label")
    return value


def _count(value, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError("invalid token or batch count")
    return value


def screen(*, model, provider, minimum_percent, required, cases):
    _name(model)
    _name(provider)
    if _count(minimum_percent) > 100:
        raise ValueError("minimum_percent must be in 1..100")
    if not isinstance(required, list) or not required or len({_name(k) for k in required}) != len(required):
        raise ValueError("expected distinct prerequisite names")
    if not isinstance(cases, list) or not cases:
        raise ValueError("expected cases")
    seen = set()
    total = initial = extra = late = observed = 0
    missed = set()
    for case in cases:
        if case["model"] != model or case["provider"] != provider:
            raise ValueError("mismatched route")
        _name(case["family"])
        if _name(case["id"]) in seen:
            raise ValueError("duplicate case")
        seen.add(case["id"])
        if not isinstance(case["rules"], dict) or case["rules"].keys() != set(required):
            raise ValueError("incomplete prerequisite inventory")
        if not isinstance(case["deliveries"], list):
            raise ValueError("expected delivery receipts")
        batches = set()
        total += _count(case["baseline"])
        initial += _count(case["initial"], 0)
        for item in case["deliveries"]:
            batches.add(_count(item["batch"]))
            extra += _count(item["tokens"])
        for rule in required:
            timing = case["rules"][rule]
            first, ready = timing["first"], timing["ready"]
            if ready == 0 and not case["initial"]:
                raise ValueError("initial rule without initial context")
            if ready is not None and _count(ready, 0) and ready not in batches:
                raise ValueError("missing delivery receipt for batch")
            if first is not None:
                _count(first)
                observed += 1
                if ready is None or ready >= first:
                    late += 1
                    missed.add(case["family"])
    saved = total - initial - extra
    ok = observed and not late and saved * 100 >= minimum_percent * total
    return dict(decision="screen_only" if ok else "hold", cases=len(cases),
                baseline=total, initial=initial, extra=extra, saved=saved,
                observed=observed, late=late, missed_families=len(missed))