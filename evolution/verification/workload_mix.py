"""Scenario sensitivity, not a deployment authorization or an estimate of prevalence."""
from collections import Counter, defaultdict
from fractions import Fraction

from .economics import summarize


def _arm(model, provider, arm, receipts):
    if arm.keys() != {"verified", "receipts"} or type(arm["verified"]) is not bool:
        raise ValueError("expected a boolean verdict and request receipts")
    rows = arm["receipts"]
    summarize(model, {"attempt": rows}, set())
    if any(r.get("provider") != provider for r in rows):
        raise ValueError("provider mismatch")
    for row in rows:
        key = row.get("id")
        if not isinstance(key, str) or not key.strip() or key in receipts:
            raise ValueError("expected unique receipt IDs across both arms")
        receipts.add(key)
    return sum(Fraction(str(r["cost"])) for r in rows), int(arm["verified"])


def _saving(totals, weights, removed=None):
    # Reweight spend and successes separately. Averaging costs per success
    # would silently drop all-failure strata and the money spent on them.
    values = [Fraction(0)] * 4
    for key, weight in weights.items():
        block = totals[key]
        if removed and key in removed:
            block = [x - y for x, y in zip(block, removed[key])]
        if not block[0]:
            return None
        for j, amount in enumerate(block[1:]):
            values[j] += Fraction(weight, block[0]) * amount
    spend, successes, other, verified = values
    if not successes or not verified:
        return None
    return spend / successes - other / verified


def screen(*, model, provider, pairs, weights):
    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("expected one provider")
    if not isinstance(weights, dict) or not weights or any(type(w) is not int or w <= 0 for w in weights.values()):
        raise ValueError("expected positive integer workload counts")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("expected paired observations")
    seen, receipts, lost = set(), set(), []
    totals = defaultdict(lambda: [0] * 5)
    families = defaultdict(lambda: defaultdict(lambda: [0] * 5))
    observed = Counter()
    for row in pairs:
        if row.keys() != {"id", "family", "stratum", "control", "variant"}:
            raise ValueError("unexpected pair fields")
        key, family, group = row["id"], row["family"], row["stratum"]
        if not all(isinstance(x, str) and x.strip() for x in (key, family, group)) or key in seen:
            raise ValueError("expected nonempty labels and unique pair IDs")
        seen.add(key)
        left = _arm(model, provider, row["control"], receipts)
        right = _arm(model, provider, row["variant"], receipts)
        if left[1] and not right[1]:
            lost.append(key)
        observed[group] += 1
        for j, amount in enumerate((1, *left, *right)):
            totals[group][j] += amount
            families[family][group][j] += amount
    if totals.keys() != weights.keys():
        raise ValueError("target and measured strata must match")
    weighted = _saving(totals, weights)
    actual = _saving(totals, observed)
    unsupported, unstable = [], []
    for family, removed in families.items():
        saving = _saving(totals, weights, removed)
        if saving is None:
            unsupported.append(family)
        elif saving <= 0:
            unstable.append(family)
    hold = bool(lost or unstable or unsupported or weighted is None or weighted <= 0 or actual is None or actual <= 0)
    return dict(model=model, provider=provider, hold=hold, observed=dict(observed), weights=weights,
                lost=sorted(lost), unstable_families=sorted(unstable), unsupported_families=sorted(unsupported),
                observed_saving=None if actual is None else float(actual),
                weighted_saving=None if weighted is None else float(weighted))
