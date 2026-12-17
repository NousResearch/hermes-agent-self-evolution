"""Mine candidate equivalences from synthetic, aligned observations only."""

from collections import defaultdict
from itertools import combinations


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


def transfer(panels, *, target):
    """Intersect peer equivalences without reading the named target's observations."""
    if target not in panels or len(panels) < 3:
        raise ValueError("name the target and supply at least two peer panels")
    peers = [panels[key] for key in panels if key != target]
    groups = discover(peers[0])
    names = next(iter(peers[0].values())).keys()
    for peer in peers[1:]:
        other = discover(peer)
        if peer.keys() != peers[0].keys() or next(iter(peer.values())).keys() != names:
            raise ValueError("peers must share context and operation IDs")
        membership = {name: i for i, group in enumerate(other) for name in group}
        pieces = defaultdict(list)
        for i, group in enumerate(groups):
            for name in group:
                if name in membership:
                    pieces[i, membership[name]].append(name)
        groups = tuple(tuple(part) for part in pieces.values() if len(part) > 1)
    return tuple(sorted(groups))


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


def changes(groups, before, after):
    """Compare frozen pairs across revisions. Labels describe equality, not correctness."""
    transitions = {
        (True, True): "stable", (True, False): "split",
        (False, True): "joined", (False, False): "persistent",
    }
    result = {}
    for group in groups:
        for a, b in combinations(group, 2):
            x, y = _value(before.get(a)), _value(before.get(b))
            u, v = _value(after.get(a)), _value(after.get(b))
            result[a, b] = ("unknown" if None in (x, y, u, v)
                            else transitions[x == y, u == v])
    return result
