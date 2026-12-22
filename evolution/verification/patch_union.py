"""Screen a composed repair against its base and both standalone repairs."""


def _checks(arm):
    if not isinstance(arm, dict) or not arm:
        raise ValueError("expected a nonempty case roster")
    nested = isinstance(next(iter(arm.values())), dict)
    for case, result in arm.items():
        if not isinstance(case, str) or not case.strip():
            raise ValueError("expected nonempty case IDs")
        if not nested:
            if type(result) is not bool:
                raise ValueError("expected boolean outcomes")
            yield case, result
            continue
        if not isinstance(result, dict) or not result:
            raise ValueError("expected a nonempty property map for every case")
        for prop, passed in result.items():
            if not isinstance(prop, str) or not prop.strip() or type(passed) is not bool:
                raise ValueError("expected nonempty property IDs and boolean outcomes")
            yield (case, prop), passed


def _passes(arms):
    roster = None
    passed = {}
    for name, arm in arms.items():
        checks = dict(_checks(arm))
        if roster is None:
            roster = checks.keys()
        elif checks.keys() != roster:
            raise ValueError("expected the same checks in every arm")
        passed[name] = {key for key, ok in checks.items() if ok}
    return passed


def _improves(joint, comparators):
    return all(checks < joint for checks in comparators)


def _complete(arms):
    # Only after _passes validates all values and the shared roster.
    return {name: {case for case, result in arm.items()
                   if (all(result.values()) if isinstance(result, dict) else result)}
            for name, arm in arms.items()}


def grades(plan, builds, *, require_complete_gain=False):
    """Reuse check sets, never a joint verdict from a different comparison."""
    if not isinstance(plan, dict) or not plan or not isinstance(builds, dict):
        raise ValueError("expected a nonempty comparison map and a build map")
    for key, ids in plan.items():
        if not key.strip() or not isinstance(ids, list) or len(ids) != 4 or any(
            not isinstance(i, str) or not i.strip() for i in ids
        ):
            raise ValueError("expected proposal ID and four build IDs in base, left, right, joint order")
    if builds.keys() - {i for ids in plan.values() for i in ids}:
        raise ValueError("unplanned build")
    passed = _passes(builds)
    panels = [passed]
    if require_complete_gain:
        panels.append(_complete(builds))
    return {key: all(_improves(p[ids[3]], (p[i] for i in ids[:3])) for p in panels)
            for key, ids in plan.items() if all(i in passed for i in ids)}


def screen(*, base, left, right, joint, require_complete_gain=False):
    arms = {"base": base, "left": left, "right": right, "joint": joint}
    passed = _passes(arms)
    combined = passed.pop("joint")
    previous = set().union(*passed.values())
    lost = previous - combined
    # Complementary fixes can beat both parents without a joint-only pass.
    report = {
        "lost": sorted(lost),
        "joint_only": sorted(combined - previous),
        "lost_from": {name: sorted(ids - combined) for name, ids in passed.items()},
        "gained_over": {name: sorted(combined - ids) for name, ids in passed.items()},
        "hold": not _improves(combined, passed.values()),
    }
    if require_complete_gain:
        complete = _complete(arms)
        done = complete.pop("joint")
        report["completed_over"] = {name: sorted(done - old) for name, old in complete.items()}
        report["hold"] |= not _improves(done, complete.values())
    return report