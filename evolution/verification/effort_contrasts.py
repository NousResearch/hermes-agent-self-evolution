"""Paired controls for Hermes' accepted reasoning levels and max-effort clamp."""

import ast
import json
import re
from itertools import permutations

_LEVELS = ("low", "medium", "high", "xhigh", "max")


_KEY = re.compile(r"""(?:'supported'|"supported")\s*:\s*""", re.I)
_ARRAY = re.compile(r"""\[\s*(?:'[a-z]+'|"[a-z]+")(?:\s*,\s*(?:'[a-z]+'|"[a-z]+"))*\s*\]""", re.I)


def _fixtures(source):
    for node in ast.parse(source).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Constant):
            if isinstance(node.value.value, str):
                yield node.value.value


def mine(before, after):
    """Suggest contrasts from new literal fixtures. Review before freezing as requirements."""
    panel = {}
    for text in sorted(set(_fixtures(after)) - set(_fixtures(before))):
        keys = list(_KEY.finditer(text))
        if len(keys) != 1 or re.search(r"\bsupported levels?\s*:", text, re.I):
            continue
        match = _ARRAY.match(text, keys[0].end(), keys[0].end() + 256)
        if not match:
            continue
        labels = tuple(dict.fromkeys(s.lower() for s in ast.literal_eval(match[0])))
        if not set(labels) <= {"none", "minimal", *_LEVELS}:
            continue
        panel[text] = labels
        for group in [labels] + [(s,) for s in labels]:
            panel[json.dumps({"supported": [s.upper() for s in group]})] = group
            panel["values not supported: " + repr(list(group))] = ()
            panel[json.dumps({"unsupported": group})] = ()
            panel[json.dumps({"supported": [s + "-variant" for s in group]})] = ()
    return panel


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
    expected = {key: key[1] if key[0] in ("structured", "prose") else () for key in outputs}
    return grade_panel(expected, outputs)


def grade_panel(panel, outputs):
    """Score a reviewed, frozen mapping of case IDs to accepted levels."""
    if not panel or not isinstance(outputs, dict) or outputs.keys() != panel.keys():
        raise ValueError("expected all reviewed cases")
    ladder = ("minimal", *_LEVELS)
    results = {}
    for key, pair in outputs.items():
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("expected parsed levels and clamped effort")
        parsed, effort = pair
        if (not isinstance(parsed, (tuple, list)) or not all(type(x) is str for x in parsed)
                or type(effort) is not str):
            raise ValueError("invalid effort worker result")
        accepted = panel[key]
        if not isinstance(accepted, tuple) or any(s not in ("none", *ladder) for s in accepted):
            raise ValueError("invalid expected levels")
        # An enabled request must not fall back to disabling reasoning.
        expected = max((s for s in accepted if s != "none"), key=ladder.index, default="max")
        results[key] = tuple(parsed) == accepted and effort == expected
    return results
