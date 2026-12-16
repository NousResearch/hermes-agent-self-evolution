"""Paired controls for Hermes' accepted reasoning levels and max-effort clamp."""

import json
from itertools import permutations

_LEVELS = ("low", "medium", "high", "xhigh", "max")


def cases():
    """Return case IDs and synthetic rejection messages; send only messages to workers."""
    panel = {}
    for size in (1, 2):
        for labels in permutations(_LEVELS, size):
            panel["structured", labels] = json.dumps({"error": {"supported": labels}})
            panel["prose", labels] = "supported levels: " + ", ".join(labels)
            panel["refused", labels] = "reasoning_effort values not supported: " + repr(list(labels))
            panel["unsupported", labels] = "unsupported levels: " + ", ".join(labels)
            panel["compound", labels] = json.dumps({
                "error": {"supported": [label + "-latency" for label in labels]}
            })
    return panel


def grade(outputs):
    """Check ordered parsed levels and clamp_effort('max', parsed) on the host."""
    if not isinstance(outputs, dict) or outputs.keys() != cases().keys():
        raise ValueError("expected the complete effort contrast panel")
    results = {}
    for key, pair in outputs.items():
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("expected parsed levels and clamped effort")
        parsed, effort = pair
        if (not isinstance(parsed, (tuple, list)) or not all(type(x) is str for x in parsed)
                or type(effort) is not str):
            raise ValueError("invalid effort worker result")
        kind, labels = key
        accepted = labels if kind in ("structured", "prose") else ()
        expected = max(accepted, key=_LEVELS.index, default="max")
        results[key] = tuple(parsed) == accepted and effort == expected
    return results
