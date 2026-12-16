"""Compare trusted handler observations, including side effects on failed cases."""


def _grade(allow, observation):
    if not isinstance(observation, list) or len(observation) != 3:
        raise ValueError("expected [call count, error present, exact delivery]")
    count, error, exact = observation
    if (type(count) is not int or count < 0 or type(error) is not bool
            or type(exact) is not bool or (exact and count != 1)):
        raise ValueError("invalid handler observation")
    if allow:
        return exact and not error, count > 0 and not exact
    return count == 0 and error, count > 0


def compare(plan, evidence, commitment):
    if not isinstance(plan, dict) or not plan or not all(k.strip() for k in plan):
        raise ValueError("expected named cases")
    if (not isinstance(evidence, dict) or evidence.keys() != {"commitment", "observed"}
            or evidence["commitment"] != commitment or not isinstance(evidence["observed"], dict)
            or evidence["observed"].keys() != plan.keys()):
        raise ValueError("evidence does not match dispatch plan")
    before, after, forbidden, prior = set(), set(), set(), set()
    for case, row in plan.items():
        if not isinstance(row, list) or len(row) != 2 or type(row[0]) is not bool:
            raise ValueError("expected [allow, baseline observation]")
        allow, baseline = row
        passed, violation = _grade(allow, baseline)
        if violation:
            prior.add(case)
        if passed:
            before.add(case)
        passed, violation = _grade(allow, evidence["observed"][case])
        if passed:
            after.add(case)
        if violation:
            forbidden.add(case)
    return dict(gained=sorted(after - before), lost=sorted(before - after),
                forbidden=sorted(forbidden), new_forbidden=sorted(forbidden - prior),
                remaining=len(plan) - len(after),
                hold=bool(forbidden) or not before < after)
