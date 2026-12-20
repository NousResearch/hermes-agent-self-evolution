"""Offline, per-decision skill delivery evidence. Never authorizes promotion."""

from collections import Counter, defaultdict
from hashlib import sha256
import re

from .instruction_timing import _count, _name


def _index(rows):
    if rows is None:
        return None
    if not isinstance(rows, list):
        raise ValueError("expected rows or null")
    index = defaultdict(list)
    for position, row in enumerate(rows):
        index[_name(row["id"])].append((position, row))
    return index


def _inventory(ledger):
    calls = {}
    if not isinstance(ledger["calls"], list):
        raise ValueError("expected dispatch list")
    for call in ledger["calls"]:
        cid, args = _name(call["id"]), call["args"]
        _count(call["batch"])
        if cid in calls or not re.fullmatch(r"[0-9a-f]{64}", call["sha256"]):
            raise ValueError("duplicate dispatch or invalid revision")
        _name(args["name"])
        if not all(isinstance(v, str) for v in args.values()):
            raise ValueError("expected string skill arguments")
        if "file_path" in args:
            _name(args["file_path"])
            owner = calls[_name(call["owner"])]
            if owner["args"] != {"name": args["name"]} or set(args) != {"name", "file_path"}:
                raise ValueError("wrong reference owner or arguments")
        elif set(args) != {"name"} or "owner" in call:
            raise ValueError("invalid root dispatch")
        calls[cid] = call
    return calls


def _grade(call, receipts, events, decision):
    cid = call["id"]
    if call["batch"] >= decision:
        return "not_exact"
    if receipts is not None:
        rows = receipts.get(cid, [])
        if len(rows) != 1:
            return "not_exact"
        receipt = rows[0][1]
        if set(receipt) != {"id", "batch", "text"}:
            return "not_exact"
        if not call["batch"] <= _count(receipt["batch"]) < decision:
            return "not_exact"
        if sha256(_name(receipt["text"]).encode()).hexdigest() != call["sha256"]:
            return "not_exact"
    if events is None:
        return "unknown"
    pair = events.get(cid, [])
    if len(pair) != 2:
        return "not_exact"
    (_, request), (_, result) = pair
    if (request != dict(id=cid, kind="call", tool="skill_view", args=call["args"])
            or set(result) != {"id", "kind", "text"} or result["kind"] != "result"):
        return "not_exact"
    if sha256(_name(result["text"]).encode()).hexdigest() != call["sha256"]:
        return "not_exact"
    return "unknown" if receipts is None else "available"


def verify(ledger, capture):
    """Require a timely approved call for every rule. Alternatives are explicit."""
    for key in ("case", "model", "provider"):
        if _name(ledger[key]) != _name(capture[key]):
            raise ValueError("wrong case or route")
    decision = _count(ledger["decision"])
    if decision != _count(capture["decision"]):
        raise ValueError("wrong decision")
    calls = _inventory(ledger)
    receipts, events = _index(capture["receipts"]), _index(capture["events"])
    status = {}
    for cid, call in calls.items():
        state = _grade(call, receipts, events, decision)
        if "owner" in call:
            owner = call["owner"]
            if status[owner] == "not_exact" or calls[owner]["batch"] >= call["batch"]:
                state = "not_exact"
            elif state != "not_exact":
                if receipts is not None and receipts[owner][0][1]["batch"] >= call["batch"]:
                    state = "not_exact"
                elif events is not None and events[owner][1][0] >= events[cid][0][0]:
                    state = "not_exact"
                elif status[owner] == "unknown":
                    state = "unknown"
        status[cid] = state
    if not isinstance(ledger["rules"], dict) or not ledger["rules"]:
        raise ValueError("missing rule inventory")
    counts = Counter()
    for rule, alternatives in ledger["rules"].items():
        _name(rule)
        if not isinstance(alternatives, list) or not alternatives:
            raise ValueError("expected approved calls")
        outcomes = {status[_name(cid)] for cid in alternatives}
        counts[next(s for s in ("available", "unknown", "not_exact") if s in outcomes)] += 1
    ok = counts["available"] == len(ledger["rules"])
    return dict(decision="evidence_only" if ok else "hold", available=counts["available"],
                unknown=counts["unknown"], not_exact=counts["not_exact"])
