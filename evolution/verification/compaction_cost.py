"""Net modelled input cost of a request-shrinking arm once compaction moves.

Reads saved request ledgers. Prices are scenario inputs, not a provider bill.
"""

import gzip
import json
import math
import zlib
from fractions import Fraction
from pathlib import Path

PARTS = ("matched_reads", "matched_new", "shift_reads", "shift_new", "shift_summary")


def _object(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate JSON key")
    return row


def read_ledger(paths):
    """Yield one run per line from plain or gzip JSON Lines files."""
    for path in paths:
        raw = Path(path).read_bytes()
        try:
            if raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
        except (EOFError, zlib.error) as exc:
            raise ValueError(f"{path}: incomplete or damaged gzip file") from exc
        lines = raw.splitlines()
        if not lines:
            raise ValueError(f"{path}: empty ledger")
        for number, line in enumerate(lines, 1):
            try:
                row = json.loads(line, object_pairs_hook=_object)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{path}:{number}: invalid JSON row") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected one run per line")
            yield row


def _count(row, field):
    value = row.get(field)
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {field} count")
    return value


def _number(value):
    if type(value) not in (int, float) or not 0 <= value < math.inf:
        raise ValueError("expected finite nonnegative prices and minimum saving")
    return Fraction(str(value))


def _tokens(rows):
    """Total cached and new input; reads cannot exceed the arm's previous request."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("empty request ledger")
    previous = reads = new = 0
    for row in rows:
        size, cached = _count(row, "inp"), _count(row, "cached")
        if cached > min(size, previous):
            raise ValueError("cached tokens exceed this request or the previous one")
        reads, new, previous = reads + cached, new + size - cached, size
    return reads, new


def _coverage(run, requests):
    # Count dispatches independently of the export. Prepared summaries need
    # not coincide with cuts, and one round can have several requests.
    if (_count(run, "requests_sent") != len(requests)
            or _count(run, "summaries_sent") != len(run["sums"])):
        raise ValueError("request or summary charges missing from ledger")
    last = -1
    for request in requests:
        q = _count(request, "q")
        if request["k"] == "main" and q == last + 1:
            last = q
        elif q != last or request["k"] not in ("main", "re"):
            raise ValueError("missing or out-of-order work round")
    if last != _count(run, "T"):
        raise ValueError("missing terminal round or unexpected extra work")


def _session(key, runs, stock, candidate):
    """Token totals for stock, stock's requests repriced, and the candidate's own run."""
    if set(runs) != {stock, candidate}:
        raise ValueError("missing stock or candidate run")
    a, b = runs[stock], runs[candidate]
    for row in (a, b):
        if row.get("ok") is not True or _count(row, "failed"):
            raise ValueError("a failed run is not comparable work")
    if any(_count(a, k) != _count(b, k) for k in ("T", "asked", "trigger")):
        raise ValueError("the runs differ in work or compaction trigger")
    if candidate not in a["led"]:
        raise ValueError("stock's requests were not repriced for the candidate")
    base, repriced, own = a["led"][stock], a["led"][candidate], b["led"][candidate]
    tokens = [_tokens(rows) for rows in (base, repriced, own)]
    _coverage(a, base)
    _coverage(b, own)
    if [(r["k"], r["q"]) for r in base] != [(r["k"], r["q"]) for r in repriced]:
        raise ValueError("repriced requests do not line up with stock")
    summaries = [sum(_count(s, "inp") for s in row["sums"]) for row in (a, b)]
    counts = {name: dict(compactions=len(row["cuts"]), summaries=len(row["sums"]), requests=len(rows),
                         output_tokens=sum(_count(r, "out") for r in rows + row["sums"]))
              for name, row, rows in (("stock", a, base), ("candidate", b, own))}
    return dict(key=key, tokens=tokens, summaries=summaries, counts=counts)


def _changes(session, price):
    """Exact change per part as a share of the session's stock input cost."""
    base, repriced, own = session["tokens"]
    before, after = session["summaries"]
    total = price["read"] * base[0] + price["new"] * base[1] + price["summary"] * before
    if not total:
        raise ValueError("stock input cost is zero under one price set")
    costs = (price["read"] * (repriced[0] - base[0]), price["new"] * (repriced[1] - base[1]),
             price["read"] * (own[0] - repriced[0]), price["new"] * (own[1] - repriced[1]),
             price["summary"] * (after - before))
    return [cost / total for cost in costs]


def _mean(rows):
    return [sum(column) / len(rows) for column in zip(*rows)]


def _report(parts):
    return dict(change=float(sum(parts)), matched_change=float(sum(parts[:2])),
                shift_change=float(sum(parts[2:])))


def compare(plan, rows):
    """Weight sessions equally within a family and families equally within a window."""
    if set(plan) != {"stock", "candidate", "prices", "minimum_saving", "sessions"}:
        raise ValueError("unexpected plan fields")
    stock, candidate = plan["stock"], plan["candidate"]
    if not all(isinstance(n, str) and n for n in (stock, candidate)) or stock == candidate:
        raise ValueError("expected two different arms")
    floor = _number(plan["minimum_saving"])
    if not isinstance(plan["prices"], dict) or not plan["prices"]:
        raise ValueError("expected at least one price set")
    prices = {}
    for name, price in plan["prices"].items():
        if set(price) != {"read", "new", "summary"}:
            raise ValueError("each price set needs read, new and summary")
        prices[name] = {k: _number(v) for k, v in price.items()}
    roster = [tuple(s) for s in plan["sessions"]]
    if not roster or len(set(roster)) != len(roster) or any(len(s) != 4 for s in roster):
        raise ValueError("expected distinct [window, family, seed, rep] sessions")
    runs = {key: {} for key in roster}
    for row in rows:
        if row["arm"] not in (stock, candidate):
            continue
        key = (row["window"], row["family"], row["seed"], row["rep"])
        if key not in runs or row["arm"] in runs[key]:
            raise ValueError(f"unplanned or repeated run: {list(key)} {row['arm']}")
        runs[key][row["arm"]] = row
    windows = {}
    for key in roster:
        try:
            session = _session(key, runs[key], stock, candidate)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"session {list(key)}: {exc}") from exc
        windows.setdefault(key[0], {}).setdefault(key[1], []).append(session)
    reasons, report, totals = [], {}, {}
    for window, families in sorted(windows.items()):
        sessions = [s for group in families.values() for s in group]
        totals[str(window)] = {field: {arm: sum(s["counts"][arm][field] for s in sessions)
                                       for arm in ("stock", "candidate")}
                               for field in ("compactions", "summaries", "requests", "output_tokens")}
        for name, price in prices.items():
            detail, means = {}, []
            for family, group in sorted(families.items()):
                changes = [_changes(s, price) for s in group]
                net = [sum(c) for c in changes]
                means.append(_mean(changes))
                detail[family] = dict(_report(means[-1]), sessions=len(group),
                                      cheaper=sum(n < 0 for n in net), worst=float(max(net)))
                if sum(means[-1]) > 0:
                    reasons.append(f"{name}, window {window}: {family} costs more")
            overall = _mean(means)
            if sum(overall) >= 0 or -sum(overall) < floor:
                reasons.append(f"{name}, window {window}: mean saving is below the minimum")
            report.setdefault(name, {})[str(window)] = dict(
                _report(overall), parts=dict(zip(PARTS, map(float, overall))), families=detail)
    return dict(decision="hold" if reasons else "cheaper_in_model", reasons=reasons,
                distinct_sessions=len({key[1:] for key in roster}), session_window_pairs=len(roster),
                windows=totals, prices=report)
