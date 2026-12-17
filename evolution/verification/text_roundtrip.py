"""Frozen punctuation transfer panel. Use only synthetic text; never expand paths."""

import ast
import json
import string
from itertools import permutations

from .prose_contrast import contrasts

EPOCH = 1835395402


def filename_boundaries():
    """Separate POSIX spelling challenge; do not silently enlarge the frozen panel."""
    mixed = [f"/board/é ({a} notes {b}).txt" for a, b in permutations("`\"'", 2)]
    endings = [f"/board/{stem}{mark}" for stem in ("é notes", "notes")
               for mark in string.punctuation if mark != "/"]
    return tuple(mixed + endings)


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


def history_support(kind, rows):
    """Count variation on one fixed ordered panel of (module source, output list)."""
    names = {
        "file": {"format_reference_value", "parse_context_references"},
        "timestamp": {"render_user_content_with_timestamp", "strip_leading_message_timestamps"},
    }
    if kind not in names:
        raise ValueError("unknown consumer")
    seen = {}
    signatures = set()
    width = None
    for source, outputs in rows:
        if not isinstance(source, str) or not isinstance(outputs, list) or not outputs:
            raise ValueError("need module text and nonempty observations")
        if width is not None and len(outputs) != width:
            raise ValueError("panel width changed")
        width = len(outputs)
        vector = json.dumps(outputs, sort_keys=True, allow_nan=False)
        if source in seen:
            if seen[source] != vector:
                raise ValueError("same source produced conflicting observations")
            continue
        seen[source] = vector
        functions = {}
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef) and node.name in names[kind]:
                if node.name in functions:
                    raise ValueError("duplicate entry point")
                if ast.get_docstring(node) is not None:
                    node.body.pop(0)
                functions[node.name] = ast.dump(node)
        if functions.keys() != names[kind]:
            raise ValueError("missing entry point")
        signatures.add(tuple(sorted(functions.items())))
    if not seen:
        raise ValueError("empty history")
    return {"modules": len(seen), "entry_points": len(signatures), "behaviors": len(set(seen.values()))}
