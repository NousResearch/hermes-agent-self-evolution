"""Scenario sensitivity, not a deployment authorization or an estimate of prevalence."""
import re
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction

from .economics import summarize


def _arm(model, provider, arm, receipts):
    if arm.keys() != {"verified", "receipts"} or type(arm["verified"]) is not bool:
        raise ValueError("expected a boolean verdict and request receipts")
    rows = arm["receipts"]
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError("expected request objects")
    # Reuse counter/route checks; validate decimal prices before any float conversion.
    for row in rows:
        cost = row.get("cost")
        if isinstance(cost, Decimal) and (not cost.is_finite() or cost < 0 or abs(cost.adjusted()) > 1000):
            raise ValueError("invalid decimal cost")
    summarize(model, {"attempt": [dict(r, cost=float(r["cost"])) if isinstance(r.get("cost"), Decimal)
                                 else r for r in rows]}, set())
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
    baseline = spend / successes
    return baseline - other / verified, baseline


def _reported_saving(result):
    if result is None:
        return None
    amount = float(result[0])
    if not amount and result[0]:
        raise ValueError("saving would underflow to zero in the report")
    return amount


def _misses(result, floor):
    return result is None or result[0] <= 0 or result[0] * 100 < floor * result[1]


_UNSET = object()


def screen(*, model, provider, pairs, weights, min_saving_pct=0, require_matched_decisions=False,
           max_cache_delta_tokens=_UNSET):
    if max_cache_delta_tokens is not _UNSET and (
        type(max_cache_delta_tokens) is not int or max_cache_delta_tokens < 0
    ):
        raise ValueError("max_cache_delta_tokens must be a nonnegative integer")
    if type(require_matched_decisions) is not bool:
        raise ValueError("require_matched_decisions must be a boolean")
    if type(min_saving_pct) is not int or not 0 <= min_saving_pct <= 100:
        raise ValueError("expected integer saving percentage from 0 to 100")
    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("expected one provider")
    if not isinstance(weights, dict) or not weights or any(type(w) is not int or w <= 0 for w in weights.values()):
        raise ValueError("expected positive integer workload counts")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("expected paired observations")
    report = _evaluate(model, provider, pairs, weights, min_saving_pct)
    if require_matched_decisions or max_cache_delta_tokens is not _UNSET or any(
        "exposed" in r for pair in pairs for arm in ("control", "variant") for r in pair[arm]["receipts"]
    ):
        _check_exposure(report, pairs, require_matched_decisions, max_cache_delta_tokens)
    return report


def _evaluate(model, provider, pairs, weights, floor):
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
        elif _misses(saving, floor):
            unstable.append(family)
    hold = bool(lost or unstable or unsupported or _misses(weighted, floor) or _misses(actual, floor))
    return dict(model=model, provider=provider, min_saving_pct=floor, hold=hold, observed=dict(observed), weights=weights,
                lost=sorted(lost), unstable_families=sorted(unstable), unsupported_families=sorted(unsupported),
                observed_saving=_reported_saving(actual), weighted_saving=_reported_saving(weighted))


def _suffix(arm):
    rows = arm["receipts"]
    if any(type(r.get("exposed")) is not int or r["exposed"] < 0 for r in rows):
        raise ValueError("expected a nonnegative exposed count on every receipt")
    for i, row in enumerate(rows):
        if row["exposed"]:
            # Charge every later request, even after the change leaves context.
            return dict(verified=arm["verified"], receipts=rows[i:])
    return None


def _decision(suffix):
    digest = suffix["receipts"][0].get("decision_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("expected decision_sha256 on the first exposed receipt")
    return digest


def _opening_cache(suffix):
    if suffix is None:
        return None
    # summarize already checked types, signs and the inclusive prompt budget.
    cache = suffix["receipts"][0].get("cache", {})
    if not {"cached_tokens", "cache_write_tokens"} <= cache.keys():
        raise ValueError("expected cached_tokens and cache_write_tokens at first exposure")
    return cache["cached_tokens"], cache["cache_write_tokens"]


def _check_exposure(report, pairs, require_match, limit):
    drift, cache_drift = [], []
    suffixes, unmatched, inactive = [], [], []
    for pair in pairs:
        left, right = _suffix(pair["control"]), _suffix(pair["variant"])
        if require_match:
            a, b = (_decision(side) if side else None for side in (left, right))
            if a and b and a != b:
                drift.append(pair["id"])
        if limit is not _UNSET:
            control, variant = _opening_cache(left), _opening_cache(right)
            if control and variant and any(abs(x - y) > limit for x, y in zip(control, variant)):
                cache_drift.append(pair["id"])
        if left is None and right is None:
            inactive.append(pair["id"])
        elif left is None or right is None:
            unmatched.append(pair["id"])
        else:
            suffixes.append(dict(pair, control=left, variant=right))
    # Only compare a fully paired panel. Dropping unexposed trials could
    # condition the verdict on behavior and change the target population.
    report.update(unmatched_exposure=sorted(unmatched), unexposed=sorted(inactive), post_exposure=None)
    if require_match:
        report["decision_drift"] = sorted(drift)
        report["hold"] |= bool(drift)
    if limit is not _UNSET:
        report.update(max_cache_delta_tokens=limit, cache_drift=sorted(cache_drift))
        report["hold"] |= bool(cache_drift)
    if unmatched or inactive:
        report["hold"] = True
        return
    post = _evaluate(report["model"], report["provider"], suffixes, report["weights"], report["min_saving_pct"])
    report["post_exposure"] = post
    report["hold"] |= post["hold"]
