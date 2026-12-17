"""Bound target traffic represented by a panel, not quality or mix similarity."""
from fractions import Fraction


def _coverage(rows, floor):
    lo = sum(a for a, _, hit in rows if hit)
    hi = sum(b for _, b, hit in rows if hit)
    missed_lo = sum(a for a, _, hit in rows if not hit)
    missed_hi = sum(b for _, b, hit in rows if not hit)
    # An empty target is possible: abstain rather than certify a vacuous pass.
    lower = Fraction(lo, lo + missed_hi) if lo + missed_hi else Fraction(0)
    upper = Fraction(hi, hi + missed_lo) if hi + missed_lo else Fraction(1)
    decision = "uncertain"
    if lo + missed_lo:
        if 100 * lower >= floor:
            decision = "covered"
        elif 100 * upper < floor:
            decision = "shortfall"
    return dict(lower=[lower.numerator, lower.denominator], upper=[upper.numerator, upper.denominator],
                decision=decision)


def screen(*, routes, min_coverage_pct):
    if type(min_coverage_pct) is not int or not 1 <= min_coverage_pct <= 100:
        raise ValueError("expected positive integer percentage up to 100")
    if not isinstance(routes, list) or not routes:
        raise ValueError("expected a nonempty route list")
    seen, families = set(), set()
    for row in routes:
        if not isinstance(row, list) or len(row) != 6:
            raise ValueError("expected provider, model, family, target lower, target upper and panel count")
        provider, model, family, lo, hi, n = row
        if not all(isinstance(k, str) and k and k.strip() == k for k in row[:3]):
            raise ValueError("invalid route label")
        if not all(type(k) is int and k >= 0 for k in row[3:]) or lo > hi or not (hi or n):
            raise ValueError("invalid target interval or panel count")
        if (provider, model) in seen:
            raise ValueError("duplicate provider and model")
        seen.add((provider, model))
        if n:
            families.add(family)
    if not families or not any(r[4] for r in routes):
        raise ValueError("need both target traffic and panel observations")
    exact = _coverage([(r[3], r[4], bool(r[5])) for r in routes], min_coverage_pct)
    family_fit = _coverage([(r[3], r[4], r[2] in families) for r in routes], min_coverage_pct)
    return dict(hold=exact["decision"] != "covered", exact=exact, family=family_fit,
                target_calls=[sum(r[3] for r in routes), sum(r[4] for r in routes)],
                panel_calls=sum(r[5] for r in routes),
                panel_calls_without_target_support=sum(r[5] for r in routes if not r[4]))
