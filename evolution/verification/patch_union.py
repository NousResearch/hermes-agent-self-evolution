"""Screen a composed repair against its base and both standalone repairs."""


def screen(*, base, left, right, joint):
    arms = {"base": base, "left": left, "right": right, "joint": joint}
    for arm in arms.values():
        if not isinstance(arm, dict) or not arm or arm.keys() != base.keys():
            raise ValueError("expected the same nonempty case roster in every arm")
        if any(not isinstance(k, str) or not k.strip() or type(v) is not bool for k, v in arm.items()):
            raise ValueError("expected nonempty case IDs and boolean outcomes")

    passed = {name: {k for k, ok in arm.items() if ok} for name, arm in arms.items()}
    combined = passed.pop("joint")
    previous = set().union(*passed.values())
    lost = previous - combined
    # Complementary fixes can beat both parents without a joint-only pass.
    return {
        "lost": sorted(lost),
        "joint_only": sorted(combined - previous),
        "lost_from": {name: sorted(ids - combined) for name, ids in passed.items()},
        "gained_over": {name: sorted(combined - ids) for name, ids in passed.items()},
        "hold": bool(lost) or not all(ids < combined for ids in passed.values()),
    }
