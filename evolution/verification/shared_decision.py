"""Account for forked rollouts without counting the shared inference twice."""
from collections import Counter
import re

from .action_divergence import METERS, compare


def reconcile(*, receipts, pairs):
    if not isinstance(pairs, list) or not pairs or not isinstance(receipts, list):
        raise ValueError("expected receipt list and nonempty pairs")
    index = {}
    for row in receipts:
        key = row["id"]
        if not isinstance(key, str) or not key.strip() or key in index:
            raise ValueError("expected distinct receipt ids")
        if not re.fullmatch("[0-9a-f]{64}", row["wire"]):
            raise ValueError("invalid wire digest")
        index[key] = row
    used = set()
    unique = {k: sum(r[k] for r in receipts) for k in METERS}
    unique["requests"] = len(receipts)
    totals = {side: Counter() for side in ("control", "candidate")}
    holds = 0
    for pair in pairs:
        if set(pair) != set(totals):
            raise ValueError("expected exactly two arms")
        runs = {}
        for side in totals:
            arm = pair[side]
            ids = arm["ids"]
            if not isinstance(ids, list) or len(ids) < 2:
                raise ValueError("expected shared action and separate continuation")
            if ids[0] != pair["control"]["ids"][0]:
                raise ValueError("first receipt must be shared")
            for key in (ids if side == "control" else ids[1:]):
                if key not in index or key in used:
                    raise ValueError("unknown or reused receipt")
                used.add(key)
            turns = [index[key] for key in ids]
            first = turns[0]
            if any(t[k] != first[k] for t in turns for k in ("model", "provider")):
                raise ValueError("route changed during continuation")
            runs[side] = dict(model=first["model"], provider=first["provider"], initial=first["wire"],
                              turns=turns, success=arm["success"])
        result = compare(**runs)
        holds += result["decision"] == "hold"
        for side, total in totals.items():
            total.update({k: result[side][k] for k in (*METERS, "requests")})
    if used != index.keys():
        raise ValueError("unattached receipt")
    return dict(decision="hold" if holds else "diagnostic_only", pairs=len(pairs),
                held_pairs=holds, unique=unique, **totals)