"""Select equal-cost fixture transformations on development faults only."""


def insertions(seeds: list[tuple[str, ...]], *, limit: int) -> list[tuple[str, ...]]:
    """Insert one observed event at every gap, including repeats and both ends.

    Use short, trusted fixture sequences. The limit bounds distinct new cases,
    not seed size or CPU. Never return a partial panel on overflow.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("expected a positive case limit")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("expected a nonempty list of fixtures")
    for seed in seeds:
        if not isinstance(seed, tuple) or not seed or not all(isinstance(e, str) and e.strip() for e in seed):
            raise ValueError("expected nonempty tuples of event names")
    original = set(seeds)
    events = {event for seed in original for event in seed}
    panel = set()
    for seed in original:
        for event in events:
            for i in range(len(seed) + 1):
                if i and seed[i - 1] == event:  # same insertion as before this event
                    continue
                case = seed[:i] + (event,) + seed[i:]
                if case not in original:
                    panel.add(case)
                    if len(panel) > limit:
                        raise ValueError("insertion panel exceeds case limit")
    return sorted(panel)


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
        # Every validated bool contributes one independent low bit per byte.
        remaining[name] = int.from_bytes(bytes(hits), "little")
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
    covered = 0
    while remaining and len(chosen) < budget:
        best = min(remaining, key=lambda name: (-(remaining[name] & ~covered).bit_count(), name))
        if not remaining[best] & ~covered:
            break
        covered |= remaining.pop(best)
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
        # A replacement must retain the outgoing row's exclusive hits. Its
        # gain over the current union is independent of which row it replaces.
        covered = shared = 0
        for name in chosen:
            shared |= covered & hits[name]
            covered |= hits[name]
        best = None
        for new in hits.keys() - set(chosen):
            gain = (hits[new] & ~covered).bit_count()
            if not gain:
                continue
            for old in chosen:
                if not hits[old] & ~shared & ~hits[new]:
                    swap = (-gain, new, old)
                    if best is None or swap < best:
                        best = swap
        if best is None:
            return chosen
        _, new, old = best
        chosen[chosen.index(old)] = new
