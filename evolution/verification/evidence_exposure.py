"""Grade which source rows a recall reply exposed, first and after follow-up calls.

Credit needs three things: the reply names a stored row, the text it shows is
that row's text, and the evidence phrase sits whole inside one unclipped piece.
Text with no row, or in another row that merely says the same thing, is never
credited. Reports carry IDs and counts only, never source or evidence text.
"""
from collections import Counter
import json
import re
import unicodedata

_CUT = re.compile(r"\[… [\d,]+ chars omitted …\]|…|\.\.\.")
_OUTCOMES = ("right", "partial", "stale", "missing", "ambiguous", "invalid")


def _norm(text):
    """Canonical Unicode and whitespace only: NFKC would equate '10²' with '102'."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def _need(ok, why):
    if not ok:
        raise ValueError(why)


def _keys(value, names, why):
    _need(isinstance(value, dict) and set(value) == set(names), why)


def _pieces(text, source):
    """Unclipped pieces of ``text`` if it is ``source`` or an elided view of it, else None."""
    whole = _norm(text)
    if whole == source:
        return [whole]
    parts = [_norm(part) for part in _CUT.split(text)]
    if len(parts) < 2 or not source.startswith(parts[0]) or not source.endswith(parts[-1]):
        return None
    at = 0
    for part in parts[:-1]:
        at = source.find(part, at)
        if at < 0:
            return None
        at += len(part)
    return [p for p in parts if p] if len(source) - len(parts[-1]) >= at else None


def _span(item, store):
    _keys(item, ("source", "text"), "expected evidence source and text")
    _need(item["source"] in store and isinstance(item["text"], str), "unknown evidence source")
    text, source = _norm(item["text"]), store[item["source"]][1]
    at = source.find(text) if text else -1
    _need(at >= 0, "evidence is not in its source")
    _need(source.find(text, at + 1) < 0, "evidence repeats inside its source")
    before, after = source[:at], source[at + len(text):]
    _need(not (text[0].isalnum() and re.search(r"\w$|\d[.,]$", before))
          and not (text[-1].isalnum() and re.match(r"\w|[.,]\d", after)),
          "evidence cuts a word or number")
    return item["source"], text


def _load_plan(plan):
    _keys(plan, ("stores", "cases"), "expected stores and cases")
    _need(isinstance(plan["stores"], dict) and isinstance(plan["cases"], list) and plan["cases"],
          "expected stores and a nonempty case list")
    stores, cases = {}, {}
    for name, sources in plan["stores"].items():
        _need(isinstance(sources, dict) and sources, "expected a nonempty store")
        stores[name] = {}
        for key, row in sources.items():
            _keys(row, ("session", "text"), "expected source session and text")
            _need(isinstance(row["session"], str) and isinstance(row["text"], str) and row["text"].strip(),
                  "expected source session and nonempty text")
            stores[name][key] = row["session"], _norm(row["text"])
    for case in plan["cases"]:
        _keys(case, ("id", "group", "store", "question", "required", "stale"), "invalid case fields")
        _need(all(isinstance(case[k], str) and case[k] for k in ("id", "group", "store", "question"))
              and case["id"] not in cases and case["store"] in stores, "invalid, duplicate or unbound case")
        _need(isinstance(case["required"], list) and case["required"]
              and all(isinstance(g, list) and g for g in case["required"])
              and isinstance(case["stale"], list), "expected nonempty evidence groups and a stale list")
        store = stores[case["store"]]
        required = [[_span(item, store) for item in group] for group in case["required"]]
        stale = [_span(item, store) for item in case["stale"]]
        _need(not {s for g in required for s in g} & set(stale), "evidence is both required and stale")
        cases[case["id"]] = dict(case, required=required, stale=stale)
        _no_answer(case["question"], cases[case["id"]])
    return stores, cases


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _no_answer(value, case):
    phrases = [text for group in [*case["required"], case["stale"]] for _, text in group]
    for text in map(_norm, _strings(value)):
        _need(not any(p.casefold() in text.casefold() for p in phrases), "evidence appears in a question or call")


def _walk(node, session, rows, snippets, loose):
    """Split a decoded reply into row text, hit snippets and text with no source."""
    if isinstance(node, str):
        loose.append(_norm(node))
    elif isinstance(node, list):
        for item in node:
            _walk(item, session, rows, snippets, loose)
    elif isinstance(node, dict):
        session, own = node.get("session_id", session), set()
        if type(node.get("id")) is int and isinstance(node.get("content"), str):
            rows.append((session, node["id"], node["content"]))
            own = {"content"}
        if type(node.get("match_message_id")) is int and isinstance(node.get("snippet"), str):
            snippets.append((session, node["match_message_id"], node["snippet"].replace(">>>", "").replace("<<<", "")))
            own = own | {"snippet"}
        for key, item in node.items():
            if key not in own:
                _walk(item, session, rows, snippets, loose)


def _outcome(case, bound, loose, conflicts):
    if conflicts:
        return "invalid"
    def credited(source, text):
        return any(text in piece for piece in bound.get(source, ()))
    hits = [any(credited(*item) for item in group) for group in case["required"]]
    if all(hits):
        return "right"
    elsewhere = [*loose, *(piece for pieces in bound.values() for piece in pieces)]
    if any(text in shown for hit, group in zip(hits, case["required"]) if not hit
           for _, text in group for shown in elsewhere):
        return "ambiguous"
    if any(hits):
        return "partial"
    return "stale" if any(credited(*item) for item in case["stale"]) else "missing"


def _grade_case(case, store, by_row, calls):
    _need(isinstance(calls, list) and calls, "expected at least one call per case")
    bound, loose, conflicts, failed, sizes, stages, delivered = {}, [], 0, 0, [], [], set()
    sessions = set()
    for number, call in enumerate(calls):
        _keys(call, ("args", "reply"), "expected call arguments and raw reply")
        args, raw = call["args"], call["reply"]
        _need(isinstance(args, dict) and isinstance(raw, str), "expected call arguments and raw reply")
        _no_answer(args, case)
        target, anchor = args.get("session_id"), args.get("around_message_id")
        if number == 0:
            _need(target is None and anchor is None, "first call names a session or row")
        _need(target is None or (isinstance(target, str) and target in sessions), "follow-up session was never delivered")
        _need(anchor is None or (isinstance(target, str) and type(anchor) is int and (target, anchor) in delivered),
              "follow-up row was never delivered")
        sizes.append(len(raw.encode("utf-8")))
        try:
            reply = json.loads(raw)
            _need(isinstance(reply, dict), "expected a JSON object reply")
            if reply.get("success") is not True:
                failed += 1
            else:
                rows, snippets, text = [], [], []
                _walk(reply, None, rows, snippets, text)
                if reply.get("mode") == "browse":
                    # Listing a session permits a later read, but supplies no message anchor.
                    results = reply.get("results", [])
                    _need(isinstance(results, list), "expected browse results")
                    sessions.update(item["session_id"] for item in results
                                    if isinstance(item, dict) and isinstance(item.get("session_id"), str))
                loose += text
                for kind, found in (("row", rows), ("snippet", snippets)):
                    for session, row, shown in found:
                        if isinstance(session, str):
                            sessions.add(session)
                            delivered.add((session, row))
                        source, pieces = by_row.get(row), None
                        if source is not None and store[source][0] == session:
                            pieces = _pieces(shown, store[source][1])
                        if pieces is not None:
                            bound.setdefault(source, []).extend(pieces)
                        elif kind == "snippet":
                            loose.append(_norm(shown))  # e.g. a title match, which quotes no row
                        else:
                            conflicts += 1
        except RecursionError as exc:
            raise ValueError("reply is nested too deeply") from exc
        stages.append(_outcome(case, bound, loose, conflicts))
    done = next((i for i, stage in enumerate(stages) if stage == "right"), None)
    how = None if done is None else "first" if done == 0 else (
        "scroll" if calls[done]["args"].get("around_message_id") is not None else "other")
    return dict(first=stages[0], final=stages[-1], completed_by=how, conflicts=conflicts, failed_calls=failed,
                calls=len(calls), first_bytes=sizes[0], total_bytes=sum(sizes))


def _grade_arm(stores, cases, arm):
    _keys(arm, ("rows", "calls"), "expected stored rows and calls")
    _need(isinstance(arm["rows"], dict) and arm["rows"].keys() == stores.keys(), "store roster mismatch")
    _need(isinstance(arm["calls"], dict) and arm["calls"].keys() == cases.keys(), "case roster mismatch")
    by_row, unstored = {}, 0
    for name, ids in arm["rows"].items():
        _need(isinstance(ids, dict) and ids.keys() <= stores[name].keys()
              and all(type(row) is int for row in ids.values()) and len(set(ids.values())) == len(ids),
              "row IDs must be distinct integers for known sources")
        by_row[name] = {row: source for source, row in ids.items()}
        unstored += len(stores[name]) - len(ids)
    per = {key: _grade_case(case, stores[case["store"]], by_row[case["store"]], arm["calls"][key])
           for key, case in cases.items()}
    report = dict(cases=per, unstored=unstored)
    for stage in ("first", "final"):
        counts = Counter(row[stage] for row in per.values())
        report[stage] = {name: counts[name] for name in _OUTCOMES}
        bad = {cases[key]["group"] for key, row in per.items() if row[stage] != "right"}
        report[f"{stage}_groups_right"] = len({case["group"] for case in cases.values()} - bad)
    report["scroll_completed"] = sum(row["completed_by"] == "scroll" for row in per.values())
    for name in ("conflicts", "failed_calls", "calls", "first_bytes", "total_bytes"):
        report[name] = sum(row[name] for row in per.values())
    return report


def compare(plan, receipts):
    """Compare two arms at first exposure and after follow-ups; never a promotion."""
    stores, cases = _load_plan(plan)
    _keys(receipts, ("control", "candidate"), "expected control and candidate receipts")
    arms = {name: _grade_arm(stores, cases, receipts[name]) for name in ("control", "candidate")}
    paired, lost = {}, False
    for stage in ("first", "final"):
        right = [{key for key, row in arms[name]["cases"].items() if row[stage] == "right"}
                 for name in ("control", "candidate")]
        paired[stage] = dict(gained=sorted(right[1] - right[0]), lost=sorted(right[0] - right[1]))
        lost |= bool(paired[stage]["lost"])
    unsure = any(arm["unstored"] or arm["failed_calls"] or arm[stage]["ambiguous"] or arm[stage]["invalid"]
                 for arm in arms.values() for stage in ("first", "final"))
    same = sum(receipts["control"]["calls"][k][0]["reply"] == receipts["candidate"]["calls"][k][0]["reply"]
               for k in cases)
    return dict(decision="hold" if lost or unsure else "evidence_only", n=len(cases),
                groups=len({case["group"] for case in cases.values()}),
                identical_first_replies=same, paired=paired, **arms)
