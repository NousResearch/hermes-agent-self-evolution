"""Host-side byte-preservation cases for single exact V4A row deletions."""
from itertools import product


def _unique(text, token):
    start = text.find(token)
    return start >= 0 and text.find(token, start + 1) < 0


def expand(text: str, hunk: str) -> list[tuple[str, str, str]]:
    """Return (input, hunk, expected) triples. Keep expectations off workers."""
    token = hunk.removeprefix("-")
    if (not hunk.startswith("-") or not token.strip() or len(token.splitlines()) != 1
            or "\r" in token or "\n" in token or not _unique(text, token)
            or "\r" in text.replace("\r\n", "")):
        raise ValueError("expected one unambiguous single-line deletion")
    left, _, right = text.partition(token)
    before, sep, prefix = left.rpartition("\n")
    before += sep
    suffix, _, after = right.partition("\n")
    suffix = suffix.removesuffix("\r")
    cases = {}
    for head, tail, ending in product((prefix, "", "  ", "\t", "x"),
                                     (suffix, "", " ", "\t", " y"), ("\n", "\r\n", "")):
        rest = ending + after if ending else ""
        sample = before + head + token + tail + rest
        if not _unique(sample, token):
            continue
        # Only a terminated whole row consumes its indentation and newline.
        whole = ending and not tail and not head.strip(" \t")
        cases[sample] = before + (after if whole else head + tail + rest)
    return [(sample, hunk, expected) for sample, expected in cases.items()]


def grade(cases, outputs):
    """Map aligned results to controller case IDs; a refused edit is a failure."""
    return {i: type(value) is str and value == case[2]
            for i, (case, value) in enumerate(zip(cases, outputs, strict=True))}
