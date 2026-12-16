"""Count-only workload checks. No outcomes, inference or automatic allocation."""


def screen(*, target, planned, max_distance_pct):
    for counts in (target, planned):
        if not isinstance(counts, dict) or not counts:
            raise ValueError("expected nonempty count mappings")
        for key, count in counts.items():
            if not isinstance(key, str) or not key or key.strip() != key or type(count) is not int or count <= 0:
                raise ValueError("expected named strata with positive integer counts")
    unobserved = sorted(planned.keys() - target.keys())
    spare = sum(planned[k] for k in unobserved)
    if type(max_distance_pct) is not int or not 0 <= max_distance_pct <= 100:
        raise ValueError("expected integer distance percentage from 0 to 100")

    total, size = sum(target.values()), sum(planned.values())
    allocation = {k: planned.get(k, 0) for k in sorted(target)}
    missing = sorted(target.keys() - planned.keys())

    # Total variation is the sum of positive deviations, in units of 1/(size*total).
    def excess(k):
        return allocation[k] * total - target[k] * size

    distance = spare * total + sum(max(0, excess(k)) for k in allocation)
    limit = max_distance_pct * size * total // 100
    report = dict(hold=bool(missing or unobserved or distance > limit),
                  missing=missing, unobserved=unobserved,
                  distance=distance / (size * total), proposal=None, replacements=None)
    if size < len(target):
        return report

    def donor():
        return max((k for k in allocation if allocation[k] > 1), key=excess)

    # Make required moves first. Removing a unit from the largest surplus
    # sacrifices the least overlap. Never empty a represented stratum.
    for key in missing:
        if spare:
            spare -= 1
        else:
            allocation[donor()] -= 1
        allocation[key] += 1
    # Off-target cases must move anyway. Fill the largest deficits first.
    while spare:
        key = min(allocation, key=excess)
        count = min(spare, max(1, -excess(key) // total))
        allocation[key] += count
        spare -= count
    gap = sum(max(0, excess(k)) for k in allocation) - limit
    while gap > 0:
        src = donor() if size > len(target) else None
        dst = min(allocation, key=excess)
        if src is None or excess(src) <= 0 or excess(dst) >= 0:
            return report
        # Donor and recipient marginal gains each decrease as units move.
        # Batch full units; the last fractional move must improve overlap.
        surplus, deficit = excess(src), -excess(dst)
        gain = min(total, surplus) + min(total, deficit) - total
        if gain <= 0:
            return report
        count = max(1, min(surplus // total, deficit // total, (gap + total - 1) // total))
        allocation[src] -= count
        allocation[dst] += count
        gap -= count * gain
    moves = sum(max(0, allocation[k] - planned.get(k, 0)) for k in allocation)
    return dict(report, proposal=allocation, replacements=moves)
