"""Shortlist a pytest order for timing, never for final grading."""

from .order_equivalence import compare


def _prefix(red):
    return next(i for i, node in enumerate(red["execution_order"], 1)
                if node in red["failure_sites"])


def _check_panel(panel, control):
    if not isinstance(panel, dict) or not panel or panel.keys() != control.keys():
        raise ValueError("expected the complete control case roster")
    for case, pair in panel.items():
        if not case.strip() or not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("expected a named [broken, fixed] pair")
        for row in pair:
            order = row["execution_order"]
            if (not isinstance(order, list) or len(order) != len(row["nodes"])
                    or set(order) != row["nodes"].keys()):
                raise ValueError("execution order must list each test exactly once")


def select(control, candidates):
    _check_panel(control, control)
    if not isinstance(candidates, dict) or not candidates or not all(k.strip() for k in candidates):
        raise ValueError("expected named candidate panels")
    for pair in control.values():
        compare(*pair, *pair, require_sites=True)
    baseline = sum(_prefix(red) for red, _ in control.values())
    best, selected, rejected = baseline, None, {}
    for name, panel in sorted(candidates.items()):
        _check_panel(panel, control)
        bad = []
        for case, pair in control.items():
            if not compare(*pair, *panel[case], require_sites=True)["equivalent"]:
                bad.append(case)
        if bad:
            rejected[name] = sorted(bad)
            continue
        total = sum(_prefix(red) for red, _ in panel.values())
        if total < best:
            best, selected = total, name
    return dict(selected=selected, control_nodes=baseline, prefix_nodes=best, rejected=rejected)