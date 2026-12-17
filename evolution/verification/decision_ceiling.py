"""Optimistic in-panel bound for a policy seeing only the supplied observation."""
from collections import Counter, defaultdict
from itertools import combinations
import re


def _shape(value):
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (list, dict, str)):
        return type(value).__name__ + (":filled" if value else ":empty")
    if value is None or isinstance(value, (int, float)):
        return type(value).__name__
    raise ValueError("expected JSON field values")


def discover(records):
    """Project varying top-level JSON shapes without consulting labels."""
    if not isinstance(records, dict) or not 1 <= len(records) <= 512:
        raise ValueError("expected 1–512 records")
    fields = set()
    for row in records.values():
        if not isinstance(row, dict) or not all(isinstance(k, str) and k.strip() for k in row):
            raise ValueError("expected objects with nonblank field names")
        fields.update(row)
        if len(fields) > 128:
            raise ValueError("too many input fields")
    context = {key: {} for key in records}
    for field in sorted(fields):
        column = {key: _shape(row[field]) if field in row else "absent"
                  for key, row in records.items()}
        if len(set(column.values())) > 1:
            for key, value in column.items():
                context[key][field] = value
    return context


_UNSET = object()


def screen(*, cases, context=None, records=None, recheck=None, max_rechecks=_UNSET):
    if max_rechecks is not _UNSET and (recheck is None or type(max_rechecks) is not int or max_rechecks < 0):
        raise ValueError("max_rechecks requires a recheck action and a nonnegative integer budget")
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
        if recheck is not None and recheck not in actions:
            raise ValueError("recheck must be an accepted action for every case")

    def bound(keys=()):
        result = _bound(cases, context, keys, recheck)
        if max_rechecks is not _UNSET:
            result["max_rechecks"] = max_rechecks
            if result["min_rechecks"] > max_rechecks:
                result["decision"] = "hold"
        return result

    metric = "min_errors" if recheck is None else "min_rechecks"
    if records is not None:
        if context is not None:
            raise ValueError("supply context or records, not both")
        context = discover(records)
        if context.keys() != seen:
            raise ValueError("expected records keyed by every case ID")
        if not any(context.values()):
            base = bound()
            return _comparison(base, base, [[]])
    if context is None:
        return bound()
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
    base = bound()
    full = bound(names)
    # Refinement cannot increase either floor: each subgroup can reuse
    # its parent’s action, including a shared fallback.
    for size in range(len(names) + 1):
        ties = [list(keys) for keys in combinations(names, size)
                if bound(keys)[metric] == full[metric]]
        if ties:
            return _comparison(base, full, ties)


def _comparison(base, full, ties):
    result = dict(full, base_min_errors=base["min_errors"], minimum_sets=ties)
    if "min_rechecks" in base:
        result["base_min_rechecks"] = base["min_rechecks"]
    return result


def _bound(cases, context, keys, recheck):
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
    extra = {}
    if recheck is not None:
        # If no direct action works for every member, the entire group must
        # recheck. Counting only the minority would assume access to labels.
        extra["min_rechecks"] = sum(
            size for group, size in sizes.items()
            if not any(a != recheck and count == size for a, count in votes[group].items())
        )
    return dict(decision="hold" if errors else "screen_only", cases=len(cases),
                observations=len(sizes), conflict_groups=conflicts, affected_cases=affected,
                max_correct=len(cases) - errors, min_errors=errors, **extra)
