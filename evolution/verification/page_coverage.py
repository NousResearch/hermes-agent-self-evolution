"""Reconcile trusted read receipts against an independent, immutable page inventory."""
import re


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("expected lowercase SHA-256")
    return value


def _page(row):
    if not isinstance(row, list) or len(row) != 3:
        raise ValueError("expected [source ID, offset, digest or null]")
    source, offset, digest = row
    if (not isinstance(source, str) or not source.strip()
            or type(offset) is not int or offset < 1):
        raise ValueError("invalid source or offset")
    return (source, offset), digest


def check(*, snapshot, required, cells):
    _digest(snapshot)
    if not isinstance(required, list) or not required or not isinstance(cells, list):
        raise ValueError("expected a nonempty inventory and a cell list")
    expected = {}
    for row in required:
        key, digest = _page(row)
        if key in expected:
            raise ValueError("duplicate required page")
        expected[key] = _digest(digest)

    seen, conflicts = set(), set()
    failed = duplicates = 0
    for cell in cells:
        if (not isinstance(cell, dict) or set(cell) != {"snapshot", "dispatched", "reads"}
                or cell["snapshot"] != snapshot or not isinstance(cell["reads"], list)
                or type(cell["dispatched"]) is not int or cell["dispatched"] != len(cell["reads"])):
            raise ValueError("invalid cell, snapshot or dispatch count")
        for row in cell["reads"]:
            key, digest = _page(row)
            if key not in expected:
                raise ValueError("read outside inventory")
            if digest is None:
                failed += 1
            elif _digest(digest) != expected[key]:
                conflicts.add(key)
            elif key in seen:
                duplicates += 1
            else:
                seen.add(key)
    missing = sorted(expected.keys() - seen)
    return dict(decision="hold" if missing or conflicts else "coverage_only",
                missing=missing, conflicts=sorted(conflicts), duplicates=duplicates, failed=failed)
