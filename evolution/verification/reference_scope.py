"""Preflight an edit benchmark against an independently declared write scope."""
import math


def _valid(value):
    return (value is None or type(value) in (str, int, bool)
            or (type(value) is float and math.isfinite(value)))


def _different(a, b):
    return type(a) is not type(b) or a != b


def audit(before, reference, candidate, *, editable):
    """Compare three complete flat snapshots without returning their contents.

    A reference changing a protected field holds the whole case for human review,
    even when a candidate copies that change. Never infer scope from a reference.
    """
    for snapshot in (before, reference, candidate):
        if not isinstance(snapshot, dict) or not snapshot or snapshot.keys() != before.keys():
            raise ValueError("expected identical nonempty snapshot inventories")
        if not all(isinstance(k, str) and k.strip() and _valid(v) for k, v in snapshot.items()):
            raise ValueError("expected named fields with finite scalar values")
    if not isinstance(editable, (list, tuple)) or not editable or not all(
        isinstance(k, str) and k in before for k in editable
    ) or len(set(editable)) != len(editable):
        raise ValueError("expected a nonempty list of distinct editable fields in the inventory")
    protected = before.keys() - set(editable)
    ref = sum(_different(before[k], reference[k]) for k in protected)
    changed = sum(_different(before[k], candidate[k]) for k in protected)
    missed = sum(_different(reference[k], candidate[k]) for k in editable)
    return {"decision": "hold" if ref else "different" if changed or missed else "match",
            "reference_outside": ref, "candidate_outside": changed, "target_mismatches": missed}
