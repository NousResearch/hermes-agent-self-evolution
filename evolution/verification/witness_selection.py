"""Select equal-cost fixture transformations on development faults only."""


def _coverage(rows):
    if not isinstance(rows, dict) or not rows:
        raise ValueError("expected a nonempty panel")
    remaining = {}
    width = None
    for name, hits in rows.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("expected named transformations")
        if not isinstance(hits, list) or not hits or any(type(h) is not bool for h in hits):
            raise ValueError("expected complete boolean observations")
        if width is not None and len(hits) != width:
            raise ValueError("inconsistent fault count")
        width = len(hits)
        remaining[name] = {i for i, hit in enumerate(hits) if hit}
    return remaining


def select(rows: dict[str, list[bool]], budget: int) -> list[str]:
    """Greedily cover new fault columns; ties go to the lexically first name.

    Each column must represent the same case and fault across all rows. A true
    cell means an observed behavioral difference, not a failed tool request.
    This is a shortlist; rerun combined fixtures against independent faults.
    """
    if type(budget) is not int or budget < 1:
        raise ValueError("expected a positive budget")
    remaining = _coverage(rows)
    chosen = []
    covered = set()
    while remaining and len(chosen) < budget:
        best = min(remaining, key=lambda name: (-len(remaining[name] - covered), name))
        if remaining[best] <= covered:
            break
        covered.update(remaining.pop(best))
        chosen.append(best)
    return chosen

def refine(rows: dict[str, list[bool]], baseline: list[str]) -> list[str]:
    """Swap one template at a time, keeping all hits and gaining at least one.

    Stop at a local optimum. Break equal gains by incoming then outgoing name.
    """
    hits = _coverage(rows)
    if (not isinstance(baseline, list) or not baseline
            or any(not isinstance(k, str) or k not in hits for k in baseline)
            or len(set(baseline)) != len(baseline)):
        raise ValueError("expected distinct baseline names from the panel")
    chosen = baseline.copy()
    while True:
        covered = set().union(*(hits[k] for k in chosen))
        swaps = []
        for old in chosen:
            keep = set().union(*(hits[k] for k in chosen if k != old))
            required = covered - keep
            for new in hits.keys() - set(chosen):
                gain = len(hits[new] - covered)
                if gain and required <= hits[new]:
                    swaps.append((-gain, new, old))
        if not swaps:
            return chosen
        _, new, old = min(swaps)
        chosen[chosen.index(old)] = new
