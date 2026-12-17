"""Propose matched prose perturbations, not parser-derived expectations."""

import re
import string


def contrasts(pattern: str) -> tuple[tuple[str, str], ...]:
    """Cross the initial after a single timestamp slot with a neutral control."""
    if (not isinstance(pattern, str) or len(pattern) > 400
            or pattern.count("{STAMP}") != 1 or not pattern.isprintable()):
        return ()
    prefix, suffix = pattern.split("{STAMP}")
    match = re.fullmatch(r"( +)([a-zA-Z])([a-zA-Z]+)( .*)?", suffix)
    if not match:
        return ()
    space, initial, rest, tail = match.groups()
    stem = prefix + "{STAMP}" + space
    control = "q" if initial.lower() != "q" else "r"
    pairs = []
    for letter in (initial.lower(), initial.upper()):
        peer = control.upper() if letter.isupper() else control
        for ending in (rest, "é" + rest[1:], "-" + rest, "—", "’s", *string.punctuation):
            end = ending + (tail or "")
            pairs.append((stem + letter + end, stem + peer + end))
    return tuple(pairs)
