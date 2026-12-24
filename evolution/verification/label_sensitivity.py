"""Read-only: how few wrong pass/fail labels would undo a supported confirmation? Runs no model.

  python -m evolution.verification.label_sensitivity DIR DIGEST

DIGEST is the one the campaign was run under: of campaign.json, learned-selection.json or
shared-confirmation.json. Exit codes: 0 supported, with an exact number; 1 no exact number, because the
confirmation is not supported or only bounds could be shown; 2 refused.
"""
import argparse
import json
import math
import sys
from bisect import bisect_right
from collections import Counter
from fractions import Fraction
from functools import partial
from hashlib import sha256
from pathlib import Path

from evolution.core.stats import _subset_sums

from . import attempt_ledger, learned_selection, rival_confirmation, shared_confirmation
from .content_placebo import ALPHA, ARMS, _cell, _contrast
from .matched_baselines import need

SCOPE = "recorded confirmation labels only; not an error rate, and not permission to apply"
EXACT_UNITS = 24  # above this _contrast may sample, and a sampled p-value need not rise as a lead shrinks
WORK = 2 ** 24  # subset sums per control and count before settling for bounds


def load(folder, pin):
    """Return the rivals, the confirmation report and the p-value cutoff of the rule the campaign ran under."""
    def pinned(name):
        path = folder / name
        return path.exists() and sha256(path.read_bytes()).hexdigest() == pin
    if pinned("shared-confirmation.json"):
        rivals, campaign, cutoff = shared_confirmation.load(folder, pin)
        return rivals, shared_confirmation.confirm(folder, rivals, campaign, cutoff), cutoff
    if pinned("learned-selection.json"):
        rivals, campaign = learned_selection.load(folder, pin)
        choose = partial(learned_selection.choose, pin=pin)
        return rivals, rival_confirmation.confirm(folder, rivals, campaign, choose), ALPHA
    rivals = rival_confirmation.load(folder, pin)
    return rivals, rival_confirmation.confirm(folder, rivals, pin), ALPHA


def _items(plan, score, control, units):
    """Per unit: [(labels to change, lead lost, those cells)], one entry per task repeat that can lose lead."""
    out = []
    for unit in units:
        items = []
        for family in unit:
            for t, vs in plan["families"][family].items():
                lost = Fraction(1, plan["repeats"] * len(plan["families"][family]) * len(unit))
                for r in range(plan["repeats"]):
                    if all(score["learned", t, v, r] for v in vs):
                        items.append((1, lost, [("learned", t, vs[0], r)]))
                    failed = [(control, t, v, r) for v in vs if not score[control, t, v, r]]
                    if failed:  # the repeat passes only once all its variants do
                        items.append((len(failed), lost, failed))
        out.append(items)
    return out


def _best(items, cap):
    """best[k] = (most lead that k changed labels can remove, chain of the items used)."""
    best, used = [(0, None)] * (cap + 1), Counter()
    for item in sorted(items, key=lambda x: x[:2]):
        cost, lost, _ = item
        used[cost, lost] += 1
        if used[cost, lost] * cost > cap:
            continue
        for k in range(cap, cost - 1, -1):
            if best[k - cost][0] + lost > best[k][0]:
                best[k] = best[k - cost][0] + lost, (item, best[k - cost][1])
    return best


def _cells(chain):
    out = []
    while chain:
        item, chain = chain
        out += item[2]
    return out


def _search(plan, score, control, units, cutoff):
    """Return (cap, cells, find). Changing `cells`, `cap` labels, misses the minimum gain and no fewer do.

    find(k, work) returns k or fewer labels that undo this comparison, or None if there are none."""
    items = _items(plan, score, control, units)
    lead = []
    for one in items:
        passes = sum(lost for _, lost, cells in one if cells[0][0] == "learned")
        lead.append(passes - 1 + sum(lost for _, lost, cells in one if cells[0][0] == control))
    spare = sum(lead) - Fraction(plan["min_gain_points"], 100) * len(units)
    every, cap, left = [x for one in items for x in one], 0, spare
    for cost, lost, _ in sorted(every, key=lambda x: x[0] / x[1]):
        if left >= 0:
            cap, left = cap + cost, left - lost
    whole = _best(every, cap)
    cap = next(k for k, (lost, _) in enumerate(whole) if lost > spare)
    cells = _cells(whole[cap][1])
    if len(units) > EXACT_UNITS:
        return cap, cells, None
    best = [_best(one, cap) for one in items]
    scale = math.lcm(*(Fraction(x).denominator for x in (*lead, *(lost for one in best for lost, _ in one))))
    rows = sorted(((int(x * scale), [int(lost * scale) for lost, _ in one], [chain for _, chain in one])
                   for x, one in zip(lead, best)), key=lambda x: x[:2])
    lead, best, chains = zip(*rows)
    rest = [[0] * (cap + 1)]  # rest[u][k]: most lead k labels can take from units u onward
    for one in reversed(best):
        rest.insert(0, [max(one[j] + rest[0][k - j] for j in range(k + 1)) for k in range(cap + 1)])
    enough, half = math.ceil(Fraction(cutoff) * 2 ** len(lead)), len(lead) // 2

    def find(k, work):
        known, tests = {}, work // (2 ** half + 512)

        def fails(values, extra=0):
            """Is p at the cutoff or above? p is the share of unit subsets whose leads sum to zero or less."""
            key = tuple(values), extra
            if key not in known:
                if len(known) >= tests:
                    raise TimeoutError
                right = sorted(_subset_sums(values[half:]))
                known[key] = sum(bisect_right(right, extra - x) for x in _subset_sums(values[:half])) >= enough
            return known[key]

        def place(u, left, values, spent):
            """Try every split of `left` labels over units u onward, unless a limit shows that none can work."""
            # A subset loses at most rest[u][left]; a unit loses at most what every label left would take.
            if not fails([*values, *lead[u:]], rest[u][left]) or \
                    not fails(values + [x - b[left] for x, b in zip(lead[u:], best[u:])]):
                return None
            if u == len(lead):
                return spent
            steps = [n for n in range(left, -1, -1) if not n or best[u][n] > best[u][n - 1]]
            if u and lead[u] == lead[u - 1] and best[u] == best[u - 1]:
                steps = [n for n in steps if n <= spent[-1]]  # equal units: one order is enough
            for n in steps:
                got = place(u + 1, left - n, [*values, lead[u] - best[u][n]], [*spent, n])
                if got:
                    return got
            return None

        got = place(0, k, [], [])
        return got and [x for one, n in zip(chains, got) for x in _cells(one[n])]
    return cap, cells, find


def sensitivity(plan, labels, retried, units, cutoff, work=WORK):
    """Smallest set of labels that undoes the support. Losing any one of the three comparisons does."""
    units = units or [[family] for family in plan["families"]]
    # As the scorer does: a retried row counts against the learned text, whatever its label says.
    worst = {cell: cell[0] != "learned" if cell in retried else passed for cell, passed in labels.items()}
    found = {c: _search(plan, worst, c, units, cutoff) for c in ARMS[1:]}
    control = min(found, key=lambda c: found[c][0])
    most, cells, exact = found[control]
    low, k = None if exact else 1, 1
    while exact and k < most:
        for c, (_, _, find) in found.items():
            try:
                got = find(k, work if low is None else work // 16)
            except TimeoutError:
                low = low or k
                continue
            if got:
                control, most, cells = c, len(got), got
                break
        k += 1 if low is None else max(1, k // 8)  # once only bounds are left, look for any smaller set
    after = _contrast(plan, {**worst, **{x: not worst[x] for x in cells}}, control, units=units)
    need(not (after["shown"] and after["p_value"] < cutoff), "changed labels do not undo the support")
    low = low or most
    return {"changes": most if low == most else None, "at_least": low, "at_most": most, "control": control,
            "example": [{**dict(zip(attempt_ledger.CELL, x)), "recorded": labels[x]} for x in cells]}


def report(folder, pin):
    rivals, got, cutoff = load(folder, pin)
    base = {"scope": SCOPE, "decision": got["decision"], "winner": got["winner"], "attempts_sha256": got["attempts_sha256"],
            "changes": None}
    if got["decision"] != "content_supported":
        return {**base, "reasons": got["reasons"]}
    name = got["winner"]
    rival, seen = rivals[name], set()
    cells, digest = rival_confirmation._ledger(folder, name, rival, "confirm", set())
    need(digest == got["attempts_sha256"], "confirmation ledger changed while it was read")
    rows = {cell: _cell(rival["confirm"], row, seen) for cell, row in zip(cells, attempt_ledger.rows(cells))}
    labels = {cell: passed for cell, (passed, _) in rows.items()}
    retried = {cell for cell, (_, again) in rows.items() if again}
    return {**base, "labels": len(labels), "cutoff": str(cutoff),
            **sensitivity(rival["confirm"], labels, retried, rival.get("units", {}).get("confirm"), cutoff)}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m evolution.verification.label_sensitivity", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("digest", help="recorded before the first run")
    a = p.parse_args(argv)
    try:
        got = report(a.folder, a.digest)
        print(json.dumps(got, sort_keys=True))
        return int(got["changes"] is None)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError) as exc:
        print(f"integrity failure: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
