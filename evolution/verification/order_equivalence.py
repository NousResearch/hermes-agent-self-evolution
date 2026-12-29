"""Screen a pytest ordering on both broken and corrected historical sources."""

import re
from itertools import combinations


SKIPPED = [["setup", "skipped"]]


def _skipped(row):
    return {name for name, events in row["nodes"].items() if events == SKIPPED}


def _validate(row, skips=False):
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
        elif events != [["call", "passed"]] and not (skips and events == SKIPPED):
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
    if "failure_sites" in row:
        sites = row["failure_sites"]
        if not isinstance(sites, dict) or sites.keys() != failures or not all(
            isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in sites.values()
        ):
            raise ValueError("invalid failure sites")
    return failures


def _check_fixtures(before, after):
    # Earlier observers emitted conftest bindings before tracking local imports.
    for key in ("conftest_sha256", "imports_sha256"):
        if key == "imports_sha256" and all(key in row and _digest_map(row.get("imports")) for row in (before, after)):
            # Changed source can import different modules at collection, or the same one later:
            # compare every local module both runs loaded, whenever each loaded it.
            digests = [row.get(key) for row in (before, after)]
            if (not all(isinstance(d, str) and re.fullmatch("[0-9a-f]{64}", d) for d in digests)
                    or (before["imports"].keys() == after["imports"].keys() and digests[0] != digests[1])):
                raise ValueError("fixture bindings differ or are invalid; freeze fixtures and recollect both runs")
            maps = [{**(row["runtime_imports"] if _digest_map(row.get("runtime_imports")) else {}), **row["imports"]}
                    for row in (before, after)]
            if any(maps[0][k] != maps[1][k] for k in maps[0].keys() & maps[1].keys()):
                raise ValueError("local modules both runs loaded differ; declare helpers via --evidence-input")
            continue
        if key in before or key in after:
            digest = before.get(key)
            if (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
                    or digest != after.get(key)):
                raise ValueError("fixture bindings differ or are invalid; freeze fixtures and recollect both runs")
    if "environment_reads" in before or "environment_reads" in after:
        reads = [row.get("environment_reads") for row in (before, after)]
        if not all(isinstance(r, dict) and all(
                isinstance(k, str) and isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", k)
                and re.fullmatch("[0-9a-f]{64}", v) for k, v in r.items()) for r in reads):
            raise ValueError("missing or invalid environment reads; recollect both runs")
        # Compare variables both runs read; one-sided reads follow changed code paths.
        if any(reads[0][k] != reads[1][k] for k in reads[0].keys() & reads[1].keys()):
            raise ValueError("environment variables read by both runs differ; pin the environment and recollect")
    if any("imports_sha256" in row or "unbound_runtime_imports" in row for row in (before, after)):
        for row in (before, after):
            count = row.get("unbound_runtime_imports")
            if "conftest_sha256" not in row or "imports_sha256" not in row:
                raise ValueError("missing fixture bindings; recollect both runs")
            if type(count) is not int or count < 0:
                raise ValueError("invalid runtime import count; recollect both runs")
        # Two full runs can bind modules first imported during test calls by
        # their bytes at session end; a collect-only snapshot cannot (freshness).
        counts = [row["unbound_runtime_imports"] for row in (before, after)]
        late = [row.get("runtime_imports_sha256") for row in (before, after)]
        maps = [row.get("runtime_imports") for row in (before, after)]
        if any(counts) and all(_digest_map(m) for m in maps):
            # A red run often stops before lazy imports a green run reaches. Modules
            # both runs loaded must match; one-sided ones follow the changed path.
            if len(maps[0]) != counts[0] or len(maps[1]) != counts[1]:
                raise ValueError("runtime import map does not match its count; recollect both runs")
            if any(maps[0][k] != maps[1][k] for k in maps[0].keys() & maps[1].keys()):
                raise ValueError("runtime imports both runs loaded differ; declare helpers via --evidence-input")
        elif any(counts) and not (all(isinstance(d, str) and re.fullmatch("[0-9a-f]{64}", d) for d in late)
                                  and late[0] == late[1] and counts[0] == counts[1]):
            raise ValueError("unbound runtime imports; declare helpers via --evidence-input on both runs")


def _digest_map(value):
    return isinstance(value, dict) and all(
        isinstance(k, str) and isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", k) and re.fullmatch("[0-9a-f]{64}", v)
        for k, v in value.items())


def _check_inventory(full, *others):
    # Single-report callers (notably freshness) handle late imports separately.
    rows = (full, *others)
    # A dependency shared by two later runs may be absent from the first.
    for before, after in combinations(rows, 2):
        _check_fixtures(before, after)
    if any("inputs_sha256" in row for row in rows):
        digest = full.get("inputs_sha256")
        if (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
                or any(row.get("inputs_sha256") != digest for row in others)):
            raise ValueError("missing, invalid or mismatched evidence inputs")
    # Legacy panels predate runtime/test_files. Never mix them with modern reports.
    if not any("runtime" in r or "test_files" in r for r in rows):
        return
    runtime, files = full.get("runtime"), full.get("test_files")
    if (not isinstance(runtime, dict)
            or runtime.keys() != {"implementation", "python", "platform", "machine", "pytest"}
            or not all(isinstance(v, str) and v.strip() for v in runtime.values())
            or not isinstance(files, dict) or files.keys() != full["nodes"].keys()
            or not all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in files.values())):
        raise ValueError("expected complete runtime and collected test inventory")
    # Even -x runs collect the full suite before executing a prefix.
    if any(r.get("runtime") != runtime or r.get("test_files") != files for r in others):
        raise ValueError("runtime or collected tests changed across runs")


def compare(broken, fixed, reordered_broken, reordered_fixed, *, require_sites=False):
    """Compare full reports from trusted single-process pytest_evidence runs."""
    failures = _validate(broken)
    signed = "failure_sites" in broken
    if require_sites and not signed:
        raise ValueError("missing failure sites")
    for row in (fixed, reordered_broken, reordered_fixed):
        _validate(row)
        if ("failure_sites" in row) != signed:
            raise ValueError("mixed failure site evidence")
        if row["nodes"].keys() != broken["nodes"].keys():
            raise ValueError("test population changed")
    _check_inventory(broken, fixed, reordered_broken, reordered_fixed)
    rows = (broken, fixed, reordered_broken, reordered_fixed)
    if any("execution_order" in r for r in rows):
        for r in rows:
            order = r.get("execution_order")
            if (not isinstance(order, list) or not all(isinstance(n, str) for n in order)
                    or len(order) != len(r["nodes"]) or set(order) != r["nodes"].keys()):
                raise ValueError("execution order must list each test exactly once")
        if (broken["execution_order"] != fixed["execution_order"]
                or reordered_broken["execution_order"] != reordered_fixed["execution_order"]):
            raise ValueError("broken and fixed controls ran different orders")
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
        if signed:
            left, right = before["failure_sites"], after["failure_sites"]
            result[side + "_site_changes"] = sorted(
                n for n in left.keys() & right.keys() if left[n] != right[n]
            )
        result[side + "_coverage_delta"] = sorted(set(before["covered"]) ^ set(after["covered"]))
    result["equivalent"] = not any(result.values())
    return result