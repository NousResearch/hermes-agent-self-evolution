"""Shortlist a pytest order for timing, never for final grading."""

from fractions import Fraction

from .order_equivalence import _validate, compare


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

def _seconds(value, *, allow_zero=False):
    if type(value) not in (int, float) or not 0 <= value < float("inf") or (not value and not allow_zero):
        raise ValueError("invalid duration")
    return Fraction(str(value))


def _timed_prefix(run, full):
    _validate(run)
    prefix = full["execution_order"][:_prefix(full)]
    last = prefix[-1]
    if (run["source_sha256"] != full["source_sha256"] or run["execution_order"] != prefix
            or run["nodes"] != {n: full["nodes"][n] for n in prefix}
            or set(run["covered"]) != set(prefix).intersection(full["covered"])
            or run["failure_sites"] != {last: full["failure_sites"][last]}):
        raise ValueError("timed run does not reproduce full-run prefix")
    return _seconds(run["seconds"])


def payback(control, candidates, timings, extra_seconds, timed_candidate, *, sweeps):
    """Charge discovery once; project only future failure reproductions."""
    name = select(control, candidates)["selected"]
    if name is None or name != timed_candidate:
        raise ValueError("no eligible shortlist to time")
    if type(sweeps) is not int or sweeps < 0 or timings.keys() != control.keys():
        raise ValueError("invalid sweep count or timing roster")
    investment = _seconds(extra_seconds, allow_zero=True)
    for panel in [control, *candidates.values()]:
        for pair in panel.values():
            investment += sum(_seconds(row["seconds"]) for row in pair)
    saving = Fraction(0)
    for case, runs in timings.items():
        if (not isinstance(runs, list) or len(runs) != 4
                or [r["arm"] for r in runs] not in (list("ABBA"), list("BAAB"))):
            raise ValueError("expected chronological ABBA or BAAB timing reports")
        full = {"A": control[case][0], "B": candidates[name][case][0]}
        times = [_timed_prefix(row, full[row["arm"]]) for row in runs]
        investment += sum(times)
        sign = 1 if runs[0]["arm"] == "A" else -1
        saving += min(sign * (times[0] - times[2]), sign * (times[3] - times[1]))
    threshold = investment // saving + 1 if saving > 0 else None
    return dict(selected=name if threshold and sweeps >= threshold else None,
                break_even=threshold, investment_seconds=float(investment),
                saving_per_sweep=float(saving), net_seconds=float(sweeps * saving - investment))