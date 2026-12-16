"""Screen control-side reach without selecting on treatment or deleting bypass costs."""


def _rows(rows, width, labels):
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected nonempty roster")
    for row in rows:
        if (not isinstance(row, list) or len(row) != width
                or any(not isinstance(v, str) or not v or v.strip() != v for v in row[:labels])):
            raise ValueError("unexpected row shape or label")
        yield row


def _arm(arm):
    if (not isinstance(arm, list) or len(arm) != 5 or any(type(v) is not bool for v in arm[:4])
            or type(arm[4]) is not int or arm[4] < 0):
        raise ValueError("expected visible, dispatched, compliant, verified and metered nanodollars")
    visible, dispatched, compliant, verified, cost = arm
    return visible and dispatched and compliant, compliant and verified, cost


def _route(provider, model, cases, runs, floor):
    families = set()
    choice, forced = [0, 0], [0, 0]
    invisible, bypass, violations = [0, 0], [0, 0], [0, 0]
    both = left = right = neither = lost = gained = 0
    for case, (family, mode) in cases.items():
        control, candidate = runs[case]
        a, old, base_cost = _arm(control)
        b, new, test_cost = _arm(candidate)
        costs = choice if mode == "choice" else forced
        costs[0] += base_cost
        costs[1] += test_cost
        if mode == "forced":
            continue
        for i, arm in enumerate((control, candidate)):
            invisible[i] += int(not arm[0])
            bypass[i] += int(arm[0] and not arm[1])
            violations[i] += int(not arm[2])
        if a:
            families.add(family)
        both += int(a and b)
        left += int(a and not b)
        right += int(b and not a)
        neither += int(not a and not b)
        lost += int(old and not new)
        gained += int(new and not old)
    return dict(provider=provider, model=model, control_families=len(families),
                both=both, control_only=left, candidate_only=right, neither=neither,
                invisible=invisible, bypass=bypass, violations=violations,
                lost=lost, gained=gained, choice_cost_nusd=choice, forced_cost_nusd=forced,
                hold=len(families) < floor or bool(lost))


def screen(*, routes, cases, pairs, min_families):
    if type(min_families) is not int or min_families < 1:
        raise ValueError("expected a positive independent family floor")
    runs = {tuple(route): {} for route in _rows(routes, 2, 2)}
    roster = {key: (family, mode) for key, family, mode in _rows(cases, 3, 3)}
    if len(runs) != len(routes) or len(roster) != len(cases):
        raise ValueError("duplicate route or case")
    if any(mode not in ("forced", "choice") for _, mode in roster.values()):
        raise ValueError("unknown action space")
    for key, provider, model, control, candidate in _rows(pairs, 5, 3):
        route = runs.get((provider, model))
        if route is None or key not in roster or key in route:
            raise ValueError("unplanned or duplicate pair")
        route[key] = control, candidate
    if any(len(route) != len(roster) for route in runs.values()):
        raise ValueError("incomplete route by case roster")
    reports = [_route(p, m, roster, route, min_families) for (p, m), route in runs.items()]
    return dict(hold=any(r["hold"] for r in reports), routes=reports)
