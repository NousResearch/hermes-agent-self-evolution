"""Screen observed support for a proposed trial, not its expected savings."""


def screen(*, unit, total, eligible, matched, families, unknown, min_bps, min_families):
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("expected a named sampling unit")
    counts = total, eligible, matched, families, unknown, min_bps, min_families
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("expected nonnegative integer counts and floors")
    if not total or not 1 <= min_bps <= 10_000 or not min_families:
        raise ValueError("expected a population and positive floors (1–10000 bps)")
    if not families <= matched <= eligible <= total - unknown or bool(matched) != bool(families):
        raise ValueError("inconsistent reach funnel or family count")

    required = (total * min_bps + 9_999) // 10_000
    # Each unresolved unit could contribute one match from a new family.
    missing = max(0, required - matched, min_families - families)
    if not missing:
        decision = "trial_candidate"
    elif missing > unknown:
        decision = "below_floor"
    else:
        decision = "insufficient_evidence"
    return dict(decision=decision, hold=bool(missing), unit=unit, total=total,
                eligible=eligible, matched=matched, families=families, unknown=unknown,
                max_matches=matched + unknown, max_families=families + unknown,
                required_matches=required, min_bps=min_bps, min_families=min_families)
