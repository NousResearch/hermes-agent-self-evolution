"""Select a minimum diagnostic panel for a small, already observed patch family."""

from itertools import combinations


def separate(rows, *, required=()):
    """Return probe IDs and all full-panel equivalence classes, not a patch winner.

    Each row maps the same probe IDs to canonical strings. Collapse identical
    pair splits before exact set cover. Refuse a large search rather than
    returning an unmarked approximation.
    """
    if not isinstance(rows, dict) or not 2 <= len(rows) <= 64:
        raise ValueError("expected 2–64 variants")
    if not all(isinstance(k, str) and k for k in rows):
        raise ValueError("invalid variant ID")
    keys = sorted(rows)
    first = rows[keys[0]]
    if not isinstance(first, dict) or not 1 <= len(first) <= 512:
        raise ValueError("expected 1–512 probes")
    if not all(isinstance(k, str) and k for k in first):
        raise ValueError("invalid probe ID")
    groups = {}
    probes = sorted(first)
    for key in keys:
        row = rows[key]
        if not isinstance(row, dict) or row.keys() != first.keys():
            raise ValueError("unaligned observations")
        if not all(isinstance(v, str) for v in row.values()):
            raise ValueError("expected canonical strings")
        groups.setdefault(tuple(row[p] for p in probes), []).append(key)
    classes = tuple(tuple(g) for g in groups.values())
    if not isinstance(required, (tuple, set, frozenset)) or not set(required) <= first.keys():
        raise ValueError("unknown required probes")
    pinned = tuple(sorted(set(required)))
    indices = [probes.index(k) for k in pinned]
    pairs = [(a, b) for a, b in combinations(groups, 2) if all(a[i] == b[i] for i in indices)]
    if not pairs:
        return pinned, classes
    splits = {}
    for i, probe in enumerate(probes):
        mask = sum(1 << j for j, (a, b) in enumerate(pairs) if a[i] != b[i])
        if mask:
            splits.setdefault(mask, probe)
    if len(splits) > 16:
        raise ValueError("more than 16 distinct splits")
    full = (1 << len(pairs)) - 1
    for count in range(1, len(splits) + 1):
        for subset in combinations(splits, count):
            covered = 0
            for mask in subset:
                covered |= mask
            if covered == full:
                return pinned + tuple(splits[m] for m in subset), classes
    raise AssertionError("incomplete union of full-panel splits")
