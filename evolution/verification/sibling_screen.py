"""Suggest preservation checks from baseline V4A deletion and replacement runs."""

_MARKERS = ("SIBLING_8129", "Z_48e")


def probes(rows):
    """Build an ordered baseline batch from synthetic (text, deletion hunk) pairs."""
    rows = list(rows)
    for text, hunk in rows:
        token = hunk.removeprefix("-")
        if (not hunk.startswith("-") or not token.strip() or "\n" in token or "\r" in token
                or text.find(token) < 0 or text.find(token) != text.rfind(token)
                or any(marker in text for marker in _MARKERS)):
            raise ValueError("expected a unique one-line deletion and unused markers")
    return rows + [(text, hunk + "\n+" + marker)
                   for marker in _MARKERS for text, hunk in rows]


def calibrate(rows, outputs):
    """Keep only baseline deletions matching both marker projections, by row index."""
    rows = list(rows)
    outputs = list(outputs)
    if len(outputs) != len(probes(rows)):
        raise ValueError("incomplete or extra baseline outputs")
    n = len(rows)
    keep = {}
    for i, value in enumerate(outputs[:n]):
        if type(value) is not str:
            continue
        for marker, reply in zip(_MARKERS, outputs[n + i::n], strict=True):
            if (type(reply) is not str or reply.count(marker) != 1
                    or reply.replace(marker, "") != value):
                break
        else:
            keep[i] = value
    return keep
