"""Aggregate one ordered Hermes session without exporting tool content."""

import json
from collections import Counter
from collections.abc import Iterable


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def _receipt(row):
    if row.get("tool_name") not in (None, "execute_code"):
        return None
    try:
        obj = json.loads(row.get("content"), object_pairs_hook=_unique)
    except (TypeError, ValueError, RecursionError):
        return None
    if not isinstance(obj, dict) or obj.get("status") not in ("success", "error", "timeout", "interrupted"):
        return None
    count = obj.get("tool_calls_made")
    if type(count) is not int or count < 0:
        return None
    return count, obj["status"]


def summarize(messages: Iterable[dict]) -> dict[str, int]:
    """Count tool-bearing assistant messages, outer requests and reported RPCs.

    Input: one deduplicated session, decoded tool_calls and JSON result strings.
    A cell may dispatch multiple operations even if the cell ultimately fails.
    Neither dispatches nor tool-bearing messages are evidence of task success.
    """
    stats = dict(tool_turns=0, outer_calls=0, code_calls=0, unknown=0,
                 reported_dispatches=0, multi_dispatch_cells=0,
                 non_success_cells=0, non_success_dispatches=0)
    requests = Counter()
    results = Counter()
    cells = {}
    for row in messages:
        if row["role"] == "assistant" and row.get("tool_calls"):
            stats["tool_turns"] += 1
            for call in row["tool_calls"]:
                stats["outer_calls"] += 1
                key = call.get("id")
                valid = isinstance(key, str) and key.strip()
                if valid:
                    requests[key] += 1
                if call["function"]["name"] == "execute_code":
                    stats["code_calls"] += 1
                    if valid:
                        cells[key] = None
        elif row["role"] == "tool":
            key = row.get("tool_call_id")
            if isinstance(key, str):
                results[key] += 1
                if key in cells:
                    cells[key] = _receipt(row)

    stats["unknown"] = stats["code_calls"]
    for key, receipt in cells.items():
        if requests[key] != 1 or results[key] != 1 or receipt is None:
            continue
        count, status = receipt
        stats["unknown"] -= 1
        stats["reported_dispatches"] += count
        stats["multi_dispatch_cells"] += count > 1
        if status != "success":
            stats["non_success_cells"] += 1
            stats["non_success_dispatches"] += count
    return stats
