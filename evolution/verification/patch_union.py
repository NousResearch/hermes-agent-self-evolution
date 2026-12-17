"""Screen a composed repair against its base and both standalone repairs."""


def _passes(arms):
    if not arms:
        return {}
    base = next(iter(arms.values()))
    for arm in arms.values():
        if not isinstance(arm, dict) or not arm or arm.keys() != base.keys():
            raise ValueError("expected the same nonempty case roster in every arm")
        if any(not isinstance(k, str) or not k.strip() or type(v) is not bool for k, v in arm.items()):
            raise ValueError("expected nonempty case IDs and boolean outcomes")

    return {name: {k for k, ok in arm.items() if ok} for name, arm in arms.items()}


def _improves(joint, comparators):
    return all(checks < joint for checks in comparators)


def grades(plan, builds):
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
    return {key: _improves(passed[ids[3]], (passed[i] for i in ids[:3]))
            for key, ids in plan.items() if all(i in passed for i in ids)}


def screen(*, base, left, right, joint):
    arms = {"base": base, "left": left, "right": right, "joint": joint}
    passed = _passes(arms)
    combined = passed.pop("joint")
    previous = set().union(*passed.values())
    lost = previous - combined
    # Complementary fixes can beat both parents without a joint-only pass.
    return {
        "lost": sorted(lost),
        "joint_only": sorted(combined - previous),
        "lost_from": {name: sorted(ids - combined) for name, ids in passed.items()},
        "gained_over": {name: sorted(combined - ids) for name, ids in passed.items()},
        "hold": not _improves(combined, passed.values()),
    }