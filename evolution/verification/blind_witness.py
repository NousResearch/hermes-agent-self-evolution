"""Choose two probes for independent review from output equality alone."""
import re


def select(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty observation matrix")
    seen = {}
    eligible = [[], []]
    for row in rows:
        if (not isinstance(row, list) or len(row) != 8
                or any(not isinstance(h, str) or not re.fullmatch("[a-f0-9]{64}", h) for h in row)):
            raise ValueError("expected input and seven output SHA-256 digests")
        key, base, x, xl, xr, y, yl, yr = row
        if key in seen:
            if seen[key] != row:
                raise ValueError("inconsistent observations for repeated input")
            continue
        seen[key] = row
        if x == y:
            continue
        # Both donors must reproduce their intact output with the target
        # component alone, and leave the baseline unchanged with its peer.
        if xl == x and yl == y and xr == yr == base:
            eligible[0].append(key)
        if xr == x and yr == y and xl == yl == base:
            eligible[1].append(key)
    picked = [min(group) for group in eligible] if all(eligible) else None
    return dict(decision="review_only" if picked else "hold", selected=picked,
                eligible=list(map(len, eligible)), distinct=len(seen))
