"""Screen a pytest ordering on both broken and corrected historical sources."""

import re


def _validate(row):
    if not isinstance(row, dict) or row.get("source_unchanged") is not True:
        raise ValueError("missing or modified source")
    digest = row.get("source_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid source digest")
    nodes = row.get("nodes")
    if not isinstance(nodes, dict) or not nodes:
        raise ValueError("missing node results")
    failures = set()
    for name, events in nodes.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("missing node ID")
        if events == [["call", "failed"]]:
            failures.add(name)
        elif events != [["call", "passed"]]:
            raise ValueError("expected one ordinary call outcome per node")
    for key in ("covered", "failed"):
        ids = row.get(key)
        if (not isinstance(ids, list) or not all(isinstance(n, str) and n in nodes for n in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("invalid node list")
    if failures.intersection(row["covered"]) != set(row["failed"]):
        raise ValueError("inconsistent covered failures")
    if type(row.get("exit")) is not int or row["exit"] != int(bool(failures)):
        raise ValueError("inconsistent pytest exit")
    return failures


def compare(broken, fixed, reordered_broken, reordered_fixed):
    """Compare full reports from trusted single-process pytest_evidence runs."""
    failures = _validate(broken)
    for row in (fixed, reordered_broken, reordered_fixed):
        _validate(row)
        if row["nodes"].keys() != broken["nodes"].keys():
            raise ValueError("test population changed")
    if (not failures or fixed["exit"] != 0
            or not failures.issubset(broken["covered"])
            or not failures.issubset(fixed["covered"])
            or broken["source_sha256"] == fixed["source_sha256"]):
        raise ValueError("expected a covered regression and a distinct passing fix")
    result = {}
    for side, before, after in (("broken", broken, reordered_broken),
                                ("fixed", fixed, reordered_fixed)):
        if before["source_sha256"] != after["source_sha256"]:
            raise ValueError("source changed between orders")
        # The plugin's failed list only includes nodes that entered the source.
        result[side + "_changed"] = sorted(
            n for n, events in before["nodes"].items() if after["nodes"][n] != events
        )
        result[side + "_coverage_delta"] = sorted(set(before["covered"]) ^ set(after["covered"]))
    result["equivalent"] = not any(result.values())
    return result