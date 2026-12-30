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
from collections import Counter
from fractions import Fraction
from functools import partial
from hashlib import sha256
from itertools import combinations_with_replacement
from pathlib import Path

from . import attempt_ledger, learned_selection, rival_confirmation, shared_confirmation
from .content_placebo import ALPHA, ARMS, _cell, _contrast
from .matched_baselines import need

SCOPE = "recorded confirmation labels only; not an error rate, and not permission to apply"
EXACT_UNITS = 24  # above this _contrast may sample, and a sampled p-value need not rise as a lead shrinks
WIDTH = 1000  # partial allocations kept per origin before settling for bounds
QUICK = 50  # the same for a first look
GRID = 1000  # steps on each side of zero; finer leads are rounded against the claim, never for it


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


def _search(plan, score, control, units):
    """Return (cap, cells, rows). Changing `cells`, `cap` labels, misses the minimum gain and no fewer do.

    rows: per unit (lead, most lead that k labels can remove for k = 0..cap, the items used), in whole steps."""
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
    return cap, cells, rows


def _tail(rows, top, enough):
    """Return (low, find) for allocations of up to `top` labels over the units.

    p is the share of unit subsets whose leads sum to zero or less, so support is lost once `enough` subsets do.
    No allocation of fewer than `low` labels gets there. find(k, width) returns (labels or None, whether that
    proves there are none)."""
    n, ks = len(rows), range(top + 1)

    def reach(rows):  # furthest below zero any subset can go
        most = [0] * (top + 1)
        for x, best, _ in rows:
            most = [max(most[k - j] + max(0, best[j] - x) for j in range(k + 1)) for k in ks]
        return most[top]
    step = -(-reach(rows) // GRID) or 1
    if step > 1:  # leads down, losses up: no allocation looks worse than it is
        rows = [(x // step, [-(-b // step) for b in best], chain) for x, best, chain in rows]
    edge = reach(rows)
    size = 2 * edge + 1
    moves = [[(j, x - best[j]) for j in ks if not j or best[j] > best[j - 1]] for x, best, _ in rows]

    # room[u][k][edge + y]: no k labels on units u onward make more of their subsets sum to y or less. The labels
    # may be split anew for each choice of the units before, which can only help, so this is a limit, not a count.
    base_row = [0.0] * edge + [1.0] * (edge + 1)
    room = [None] * n + [[base_row[:] for _ in ks]]
    for u in reversed(range(n)):
        nxt = room[u + 1]
        cur = [[0.0] * size for _ in ks]
        power = float(2 ** (n - u - 1))
        for j, x in moves[u]:
            for kk in range(j, top + 1):
                rest = nxt[kk - j]
                dst = cur[kk]
                if x >= 0:
                    lim = x if x < size else size
                    for i in range(lim):
                        v = rest[i]
                        if v > dst[i]:
                            dst[i] = v
                    for i in range(lim, size):
                        v = rest[i] + rest[i - x]
                        if v > dst[i]:
                            dst[i] = v
                else:
                    split = size + x
                    if split < 0:
                        split = 0
                    neg_x = -x
                    for i in range(split):
                        v = rest[i] + rest[i + neg_x]
                        if v > dst[i]:
                            dst[i] = v
                    for i in range(split, size):
                        v = rest[i] + power
                        if v > dst[i]:
                            dst[i] = v
        room[u] = cur

    def find(k, width):
        """Split k labels unit by unit. State: how many subsets of the units so far have each sum, and labels spent."""
        init = [0.0] * size
        init[edge] = 1.0
        states = [(init, 0)]
        back, proof = [], True
        stride = max(1, size // 16)
        for u in range(n):
            nxt = room[u + 1]
            made = []
            for j, x in moves[u]:
                for s_idx, (c_row, s_used) in enumerate(states):
                    used = s_used + j
                    if used > k:
                        continue
                    if x >= 0:
                        new = c_row[:]
                        for i in range(x, size):
                            new[i] += c_row[i - x]
                    else:
                        new = c_row[:]
                        neg_x = -x
                        for i in range(size + x):
                            new[i] += c_row[i + neg_x]
                    r_row = nxt[k - used]
                    limit = 0.0
                    for i in range(size):
                        limit += new[i] * r_row[size - 1 - i]
                    if limit >= enough:
                        made.append((new, used, s_idx, j, limit))
            if not made:
                return None, proof
            made.sort(key=lambda m: -m[4])
            if len(made) > 4 * width:
                made, proof = made[:4 * width], False
            # Drop a state if another spent no more and has at least as many subsets at or below every sum.
            made.sort(key=lambda m: m[1])
            keep = []
            for m in made:
                c_row = m[0]
                acc = 0.0
                below = [0.0] * size
                for i in range(size):
                    acc += c_row[i]
                    below[i] = acc
                peek = below[::stride]
                dominated = False
                for _, kb, kp in keep:
                    if all(kp[t] >= peek[t] for t in range(len(peek))) and all(kb[t] >= below[t] for t in range(size)):
                        dominated = True
                        break
                if not dominated:
                    keep.append((m, below, peek))
            kept = [m for m, _, _ in keep]
            if len(kept) > width:
                kept.sort(key=lambda m: -m[4])
                kept, proof = kept[:width], False
            if not kept:
                return None, proof
            states = [(m[0], m[1]) for m in kept]
            back.append(([m[2] for m in kept], [m[3] for m in kept]))
        i, out = 0, []
        for (old, took), (_, _, chains) in zip(reversed(back), reversed(rows)):
            out += _cells(chains[took[i]])
            i = old[i]
        return out, False

    return next((k for k in ks if room[0][k][edge] >= enough), top + 1), find


def sensitivity(plan, labels, retried, units, cutoff, width=WIDTH):
    """Smallest set of labels that undoes the support. Losing any one of the three comparisons does."""
    units = units or [[family] for family in plan["families"]]
    # As the scorer does: a retried row counts against the learned text, whatever its label says.
    worst = {cell: cell[0] != "learned" if cell in retried else passed for cell, passed in labels.items()}
    found = {c: _search(plan, worst, c, units) for c in ARMS[1:]}
    control = min(found, key=lambda c: found[c][0])
    most, cells, exact = found[control]
    low, top, tails = 1, 0, {}

    def undone(c, cells):
        after = _contrast(plan, {**worst, **{x: not worst[x] for x in cells}}, c, units=units)
        return not (after["shown"] and after["p_value"] < cutoff)

    def look(k, width):
        """Try k labels on every control. Raises `low` if none can work, lowers `most` if some do."""
        nonlocal low, most, control, cells
        proofs = []
        for c, (first, find) in tails.items():
            got, proof = find(k, width) if k >= first else (None, True)
            if got and undone(c, got):  # rounding can suggest a set that is not enough
                most, control, cells = len(got), c, got
                return True
            proofs.append(proof)
        if all(proofs):
            low = max(low, k + 1)
        return False
    k, skip, enough = 1, 0, math.ceil(Fraction(cutoff) * 2 ** len(units))
    while exact and top < most - 1:  # the answer is usually far below the first `most`, so start with small tables
        top = min(most - 1, 2 * top or 8)
        tails = {c: _tail(rows, top, enough) for c, (_, _, rows) in found.items()}
        low = max(low, min(first for first, _ in tails.values()))
        k = max(k, low)
        while k <= top and k < most and not look(k, min(width, QUICK)):
            skip += low <= k  # undecided: take longer steps, the loop below comes back down
            k += 1 + skip // 4
    while low < most and tails and (look(most - 1, min(width, QUICK)) or low < most and look(most - 1, width)):
        pass
    # A rounded witness can fail the actual cutoff. For small unresolved panels
    # enumerate unrounded allocations; cap the total number of subset sums.
    # Spending at most j on an origin never beats its best[j] reduction, and
    # decreasing any lead can only increase the number of nonpositive sums.
    n = len(units)
    if exact and width and low < most and math.comb(n + most - 1, n) * (1 << n) <= 2_000_000:
        for budget in range(low, most):
            for c, (_, _, rows) in found.items():
                for allocation in combinations_with_replacement(range(n), budget):
                    spent = Counter(allocation)
                    sums = [0]
                    for i, (lead, best, _) in enumerate(rows):
                        delta = lead - best[spent[i]]
                        sums += [s + delta for s in sums]
                    if sum(s <= 0 for s in sums) >= enough:
                        witness = [x for i, (_, _, chain) in enumerate(rows) for x in _cells(chain[spent[i]])]
                        need(undone(c, witness), "unrounded witness disagrees with scorer")
                        most, control, cells = len(witness), c, witness
                        break
                if most <= budget:
                    break
            if most <= budget:
                break
            low = budget + 1
    need(undone(control, cells), "changed labels do not undo the support")
    return {"changes": most if low == most else None, "at_least": low, "at_most": most, "control": control,
            "example": [{**dict(zip(attempt_ledger.CELL, x)), "recorded": labels[x]} for x in cells]}


def confirmed_rows(folder, rivals, got):
    """Return the scored confirmation's labels and its retried cells, from the ledger that `got` was scored on."""
    name = got["winner"]
    rival, seen = rivals[name], set()
    cells, digest = rival_confirmation._ledger(folder, name, rival, "confirm", set())
    need(digest == got["attempts_sha256"], "confirmation ledger changed while it was read")
    rows = {cell: _cell(rival["confirm"], row, seen) for cell, row in zip(cells, attempt_ledger.rows(cells))}
    return {cell: passed for cell, (passed, _) in rows.items()}, {cell for cell, (_, again) in rows.items() if again}


def report(folder, pin):
    rivals, got, cutoff = load(folder, pin)
    base = {"scope": SCOPE, "decision": got["decision"], "winner": got["winner"], "attempts_sha256": got["attempts_sha256"],
            "changes": None}
    if got["decision"] != "content_supported":
        return {**base, "reasons": got["reasons"]}
    rival = rivals[got["winner"]]
    labels, retried = confirmed_rows(folder, rivals, got)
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
