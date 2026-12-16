"""Compare which unequal-outcome pairs become indistinguishable, without enumerating pairs."""
from collections import Counter
import re


def _pairs(rows, *fields):
    # Charge each unordered pair once, at its later row. The empty key pools all rows.
    groups, labels = Counter(), Counter()
    count = 0
    for row in rows:
        key = tuple(row[f] for f in fields)
        label = (key, row["outcome"])
        count += groups[key] - labels[label]
        groups[key] += 1
        labels[label] += 1
    return count


def compare(*, cases):
    if not isinstance(cases, list) or not cases:
        raise ValueError("expected nonempty paired cases")
    seen = set()
    for row in cases:
        if not isinstance(row, dict) or set(row) != {"id", "outcome", "control", "candidate"}:
            raise ValueError("expected exactly id, outcome, control and candidate")
        if any(not isinstance(v, str) or not v.strip() for v in row.values()) or row["id"] in seen:
            raise ValueError("expected nonempty strings and distinct case IDs")
        seen.add(row["id"])
        if any(not re.fullmatch("[0-9a-f]{64}", row[k]) for k in ("control", "candidate")):
            raise ValueError("expected lowercase observation SHA-256")
    different = _pairs(cases)
    if not different:
        raise ValueError("need at least two distinct outcomes")
    before = _pairs(cases, "control")
    after = _pairs(cases, "candidate")
    both = _pairs(cases, "control", "candidate")
    return dict(decision="hold" if after else "screen_only", cases=len(cases),
                different_outcomes=different, resolved=before - both,
                introduced=after - both, remaining=both)
