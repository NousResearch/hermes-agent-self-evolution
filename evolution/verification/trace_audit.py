"""Retrospective only: matching function reach need not imply outcome parity."""
from collections import Counter
from fractions import Fraction


def _indices(values, size, *, distinct=True):
    if not isinstance(values, list) or any(type(i) is not int or not 0 <= i < size for i in values):
        raise ValueError("expected in-range zero-based indices")
    if distinct and len(set(values)) != len(values):
        raise ValueError("duplicate case index")


def audit(*, profiles, events, failed, selected):
    if not isinstance(profiles, list) or not profiles:
        raise ValueError("expected trace profiles")
    signatures = set()
    for row in profiles:
        if not isinstance(row, list) or not row or any(not isinstance(t, str) or not t.strip() for t in row):
            raise ValueError("expected nonempty lists of target identifiers")
        signature = frozenset(row)
        if len(signature) != len(row) or signature in signatures:
            raise ValueError("duplicate target or equivalent profile")
        signatures.add(signature)
    _indices(events, len(profiles), distinct=False)
    _indices(failed, len(events))
    _indices(selected, len(events))
    if not selected or len(set(events)) != len(profiles):
        raise ValueError("need selected cases and no unused profiles")

    totals = Counter(events)
    losses = Counter(events[i] for i in failed)
    chosen = {events[i] for i in selected}
    covered = {t for i in chosen for t in profiles[i]}
    full = all(signature <= covered for signature in signatures)
    missed = len(set(failed).difference(selected))
    floor = 0
    miss = Fraction(1)
    for i, count in totals.items():
        passing = count - losses[i]
        floor += min(passing, losses[i])
        # Independent uniform selection of one case per profile, not one per target.
        miss *= Fraction(passing, count)
    return dict(decision="hold" if not full or missed or floor else "screen_only",
                full_union=full, missing_profiles=len(profiles) - len(chosen),
                missed_failures=missed, profile_error_floor=floor,
                random_miss=[miss.numerator, miss.denominator] if failed else None)
