"""Optimistic in-panel bound for a policy seeing only the supplied observation."""
from collections import Counter, defaultdict
import re


def screen(*, cases):
    if not isinstance(cases, list) or not cases:
        raise ValueError("expected nonempty case list")
    seen = set()
    votes = defaultdict(Counter)
    sizes = Counter()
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
        votes[observation].update(actions)
        sizes[observation] += 1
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