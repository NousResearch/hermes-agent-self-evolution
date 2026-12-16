"""Optimistic in-panel bound for a policy seeing only the supplied observation."""
from collections import Counter, defaultdict
from itertools import combinations
import re


def screen(*, cases, context=None):
    if not isinstance(cases, list) or not cases:
        raise ValueError("expected nonempty case list")
    seen = set()
    for row in cases:
        observation = row["observation"]
        key, actions = row["id"], row["accepts"]
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError("expected unique nonempty case IDs")
        seen.add(key)
        if not re.fullmatch("[0-9a-f]{64}", observation):
            raise ValueError("expected lowercase observation SHA-256")
        if (not isinstance(actions, list) or not actions
                or any(not isinstance(a, str) or not a.strip() for a in actions)
                or len(set(actions)) != len(actions)):
            raise ValueError("expected distinct nonempty accepted actions")
    if context is None:
        return _bound(cases)
    if not isinstance(context, dict) or context.keys() != seen:
        raise ValueError("expected context keyed by every case ID")
    first = context[cases[0]["id"]]
    if not isinstance(first, dict) or not 1 <= len(first) <= 10 or len(cases) > 512:
        raise ValueError("expected 1–10 context fields and at most 512 cases")
    for fields in context.values():
        if (not isinstance(fields, dict) or fields.keys() != first.keys()
                or not all(isinstance(s, str) and s.strip() for pair in fields.items() for s in pair)):
            raise ValueError("expected aligned nonempty string context names and values")

    names = sorted(first)
    base = _bound(cases)
    full = _bound(cases, context, names)
    # Refining a group cannot increase its minimum error. The full panel
    # therefore gives the target even when no field set resolves every conflict.
    for size in range(len(names) + 1):
        ties = [list(keys) for keys in combinations(names, size)
                if _bound(cases, context, keys)["min_errors"] == full["min_errors"]]
        if ties:
            return dict(full, base_min_errors=base["min_errors"], minimum_sets=ties)


def _bound(cases, context=None, keys=()):
    votes = defaultdict(Counter)
    sizes = Counter()
    for row in cases:
        group = (row["observation"], *(context[row["id"]][key] for key in keys))
        votes[group].update(row["accepts"])
        sizes[group] += 1
    conflicts = affected = errors = 0
    for observation, size in sizes.items():
        missed = size - max(votes[observation].values())
        if missed:
            conflicts += 1
            affected += size
            errors += missed
    return dict(decision="hold" if errors else "screen_only", cases=len(cases),
                observations=len(sizes), conflict_groups=conflicts, affected_cases=affected,
                max_correct=len(cases) - errors, min_errors=errors)