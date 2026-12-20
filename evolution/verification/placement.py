"""Select a minimum diagnostic panel for a small, already observed patch family."""

from itertools import combinations, permutations


def transition_pairs(axis, baseline):
    """Pin adjacent integer inputs with distinct baseline observations per domain."""
    if not isinstance(axis, dict) or not isinstance(baseline, dict) or not axis or axis.keys() != baseline.keys():
        raise ValueError("unaligned transition panel")
    lookup = {}
    for probe, point in axis.items():
        if (not isinstance(probe, str) or not probe or not isinstance(baseline[probe], str)
                or not isinstance(point, tuple) or len(point) != 2
                or not isinstance(point[0], str) or not point[0] or type(point[1]) is not int):
            raise ValueError("expected probe ID, (domain, integer), and canonical observation")
        if point in lookup:
            raise ValueError("duplicate coordinate")
        lookup[point] = probe
    required = set()
    for (domain, x), left in lookup.items():
        right = lookup.get((domain, x + 1))
        if right is not None and baseline[left] != baseline[right]:
            required.update((left, right))
    return required


def separate(rows, *, required=(), coverage=None, stratify=False, preserve_failures=False):
    """Return probe IDs and all full-panel equivalence classes, not a patch winner.

    Each row maps the same probe IDs to canonical strings. Collapse identical
    pair splits before exact set cover. Refuse a large search rather than
    returning an unmarked approximation. For P/F matrices, preserve_failures
    preserves failure-set inclusion and clean status on the observed rows.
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
    if type(preserve_failures) is not bool:
        raise ValueError("expected boolean preserve_failures")
    if preserve_failures:
        if any(value not in ("P", "F") for row in groups for value in row):
            raise ValueError("expected P or F for every probe")
        # A lost pass disproves failure-set inclusion. The all-pass comparator
        # keeps shared failures visible even if no observed revision is clean.
        clean = ("P",) * len(probes)
        comparisons = permutations(dict.fromkeys([*groups, clean]), 2)
        pairs = [(a, b) for a, b in comparisons if not any(a[i] == "P" and b[i] == "F" for i in indices)]
    else:
        pairs = [(a, b) for a, b in combinations(groups, 2) if all(a[i] == b[i] for i in indices)]
    # Give each observed consumer an obligation bit alongside the pair bits.
    extra = dict.fromkeys(probes, 0)
    if stratify and coverage is None:
        raise ValueError("stratification requires coverage")
    if coverage is not None:
        if not isinstance(coverage, dict) or coverage.keys() != first.keys():
            raise ValueError("unaligned coverage")
        for features in coverage.values():
            if not isinstance(features, (set, frozenset)) or not all(
                isinstance(f, str) and f for f in features
            ):
                raise ValueError("expected sets of nonempty context IDs")
        if stratify:
            varying = {p: len({row[p] for row in rows.values()}) > 1 for p in probes}
            coverage = {p: {(f, varying[p]) for f in coverage[p]} for p in probes}
        uncovered = set().union(*coverage.values()).difference(*(coverage[p] for p in pinned))
        if len(uncovered) > 512:
            raise ValueError("too many uncovered contexts")
        bits = {f: 1 << i for i, f in enumerate(sorted(uncovered), len(pairs))}
        extra = {p: sum(bits[f] for f in coverage[p] & uncovered) for p in probes}
    if not pairs and not any(extra.values()):
        return pinned, classes
    splits = {}
    for i, probe in enumerate(probes):
        mask = extra[probe] | sum(1 << j for j, (a, b) in enumerate(pairs)
                                  if a[i] != b[i] and (not preserve_failures or a[i] == "P"))
        if mask:
            splits.setdefault(mask, probe)
    if len(splits) > 16:
        raise ValueError("more than 16 distinct splits")
    # A directed comparison may have no loss anywhere on the full panel.
    if not splits:
        return pinned, classes
    full = 0
    for mask in splits:
        full |= mask
    for count in range(1, len(splits) + 1):
        for subset in combinations(splits, count):
            covered = 0
            for mask in subset:
                covered |= mask
            if covered == full:
                return pinned + tuple(splits[m] for m in subset), classes
    raise AssertionError("incomplete union of full-panel splits")
