"""Mine candidate equivalences from synthetic, aligned observations only."""

from collections import defaultdict


def _value(value):
    if value is not None and type(value) is not str:
        raise ValueError("serialize observations as strings; use None for unavailable")
    return value


def discover(rows):
    """Group operations with identical, complete, nonconstant calibration outputs."""
    if len(rows) < 4:
        raise ValueError("supply at least four calibration contexts")
    names = next(iter(rows.values())).keys()
    if not names or not all(type(name) is str and name for name in names):
        raise ValueError("expected named operations")
    if any(row.keys() != names for row in rows.values()):
        raise ValueError("misaligned calibration operations")
    groups = defaultdict(list)
    for name in sorted(names):
        column = tuple(_value(row[name]) for row in rows.values())
        if None not in column and len(set(column)) > 1:
            groups[column].append(name)
    return tuple(tuple(group) for group in groups.values() if len(group) > 1)


def inspect_row(groups, row):
    """Report observed contrasts without assigning blame or returning a grade."""
    result = {}
    for group in groups:
        values = {_value(row.get(name)) for name in group}
        if None in values:
            result[group] = "unknown"
        else:
            result[group] = "equal" if len(values) == 1 else "different"
    return result
