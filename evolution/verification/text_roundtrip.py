"""Frozen punctuation transfer panel. Use only synthetic text; never expand paths."""

from .prose_contrast import contrasts

EPOCH = 1835395402


def roster():
    """Return distinct (consumer, text) keys in deterministic order."""
    rows = {}
    for word in ("then", "check", "review", "attach"):
        for pair in contrasts("{STAMP} " + word + " notes"):
            for template in pair:
                body = template.removeprefix("{STAMP} ")
                rows["timestamp", body] = None
                if "/" not in body:
                    for name in (body, body.replace(" ", "")):
                        rows["file", f"/board/{name}.txt"] = None
    return tuple(rows)


def grade(observed):
    """Check absolute outcomes. Agreement alone can mask two empty parses."""
    if set(observed) != set(roster()):
        raise ValueError("missing or unexpected round-trip keys")
    failures = {"timestamp": 0, "file": 0}
    for (kind, text), result in observed.items():
        if kind == "timestamp":
            ok = result == [text, EPOCH, True] and result[-1] is True
        else:
            ok = result == [[kind, text, True, True, True]] and all(
                flag is True for flag in result[0][2:]
            )
        failures[kind] += not ok
    return failures
