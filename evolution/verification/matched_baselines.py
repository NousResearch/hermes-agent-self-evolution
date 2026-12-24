"""Opt-in check: does an edited skill beat no skill, the current skill and a handwritten one?

A gain over a weak starting skill can still finish below doing nothing. This reads scores
already collected for four matched arms and counts whole scenarios: every variant passed.
It can only refuse an edit the skill CLI already called improved. It runs no model.
"""
import math
import re
from fractions import Fraction
from hashlib import sha256

from .economics import summarize
from .skill_gate_report import vetoes

SCOPE = "recorded matched panel only; not a significance test or permission to apply"
ARMS = ("candidate", "current", "absent", "handwritten")
SHARED = ("tasks_sha256", "grader_sha256", "settings_sha256")
PLAN = {*SHARED, "gate_sha256", "arms", "scenarios"}
RESULTS = {"tasks_sha256", "grader_sha256", "rows"}
ROW = {"task", "variant", "arm", "artifact_sha256", "settings_sha256", "passed"}
COSTS = {"model", "provider", "uses", "unsolved_cost"}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def _digest(x):
    return isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x) is not None


def _name(x):
    return isinstance(x, str) and bool(x.strip())


def check_plan(plan):
    need(isinstance(plan, dict) and set(plan) - {"costs"} == PLAN, "plan has missing or extra fields")
    need(all(_digest(plan[k]) for k in (*SHARED, "gate_sha256")), "plan needs task, grader, settings and gate digests")
    if "costs" in plan:
        costs = plan["costs"]
        need(isinstance(costs, dict) and set(costs) == COSTS, "costs has missing or extra fields")
        need(_name(costs["model"]) and _name(costs["provider"]), "costs needs one model and provider")
        need(type(costs["uses"]) is int and costs["uses"] > 0, "uses must be a positive count")
        price = costs["unsolved_cost"]
        need(price is None or type(price) in (int, float) and 0 <= price < math.inf,
             "unsolved_cost must be a price or null")
    arms, scenarios = plan["arms"], plan["scenarios"]
    need(isinstance(arms, dict) and set(arms) == set(ARMS), "plan must name exactly the four arms")
    need(arms["absent"] is None, "the absent arm must have no artifact")
    texts = [arms[a] for a in ARMS if a != "absent"]
    need(all(_digest(t) and t != sha256(b"").hexdigest() for t in texts) and len(set(texts)) == 3,
         "candidate, current and handwritten must be three different nonempty skills")
    need(isinstance(scenarios, dict) and scenarios and all(map(_name, scenarios)), "plan needs named tasks")
    for variants in scenarios.values():
        need(isinstance(variants, list) and variants and all(map(_name, variants))
             and len(set(variants)) == len(variants), "each task needs distinct named variants")


def _spend(rows, seen, costs=None):
    """Exact reported cost and token counts. A teacher may use another route, so only panel rows pin one."""
    need(isinstance(rows, list) and all(isinstance(r, dict) for r in rows), "receipts must be a list of requests")
    for row in rows:
        need(_name(row.get("id")) and row["id"] not in seen, "receipt is unnamed or charged twice")
        seen.add(row["id"])
        need(_name(row.get("provider")) and (costs is None or row["provider"] == costs["provider"]),
             "receipt used another provider")
        models = row.get("models")
        need(isinstance(models, list) and len(models) == 1, "receipt needs one model")
        summarize(models[0] if costs is None else costs["model"], {"request": [row]}, set())
    return sum((Fraction(str(r["cost"])) for r in rows), Fraction(0))


def _charge(plan, results):
    """Charge teaching once and every panel request, failed or not, for each planned use."""
    teaching, uses, seen = results["teaching"], plan["costs"]["uses"], set()
    need(isinstance(teaching, dict) and set(teaching) == set(ARMS) - {"absent"} and teaching["candidate"],
         "teaching must list the requests that made each skill, and the candidate needs some")
    taught = {a: _spend(teaching.get(a, []), seen) for a in ARMS}
    panel, prompt, cached = (dict.fromkeys(ARMS, 0) for _ in range(3))
    for row in results["rows"]:
        need(row["receipts"] or row["passed"] is None, "a scored row needs its receipts")
        panel[row["arm"]] += _spend(row["receipts"], seen, plan["costs"])
        for one in row["receipts"]:
            prompt[row["arm"]] += one["prompt"]
            count = one.get("cache", {}).get("cached_tokens")
            cached[row["arm"]] = None if None in (count, cached[row["arm"]]) else cached[row["arm"]] + count
    need(all(panel.values()), "an arm reports no cost: a subscription meter cannot be compared")
    return {a: {"teaching": taught[a], "panel": panel[a], "total": taught[a] + uses * panel[a],
                "prompt": prompt[a], "cached": cached[a]} for a in ARMS}


def _cost_verdict(plan, charged, done):
    """C/K against C/K without dividing, or with a price for unsolved scenarios the cost of finishing them all."""
    uses, price = plan["costs"]["uses"], plan["costs"]["unsolved_cost"]
    total = {a: charged[a]["total"] for a in ARMS}
    solved = {a: uses * len(done[a]) for a in ARMS}
    reasons, pays = [], {}
    for a in ARMS[1:]:
        extra, gained = total["candidate"] - total[a], solved["candidate"] - solved[a]
        pays[a] = float(max(extra / gained, 0)) if gained > 0 else None
        if price is None and total["candidate"] * solved[a] > total[a] * solved["candidate"]:
            reasons.append(f"costs more per solved scenario than {a}")
        elif price is not None and extra > Fraction(str(price)) * gained:
            reasons.append(f"costs more than {a} once unsolved scenarios are finished")
    per = {a: float(total[a] / solved[a]) if solved[a] else None for a in ARMS}
    return reasons, {"cost_per_solved": per, "pays_from_unsolved_cost": pays}


def compare(plan, results, gate):
    check_plan(plan)
    reasons = vetoes(gate, plan["arms"]["candidate"], plan["arms"]["current"])
    costs = "costs" in plan
    need(isinstance(results, dict) and set(results) == RESULTS | ({"teaching"} if costs else set()),
         "results have missing or extra fields")
    need(all(results[k] == plan[k] for k in RESULTS - {"rows"}), "results use another task set or grader")
    need(isinstance(results["rows"], list), "results need a list of rows")
    cells = {}
    for row in results["rows"]:
        need(isinstance(row, dict) and set(row) == ROW | ({"receipts"} if costs else set()),
             "row has missing or extra fields")
        key = row["arm"], row["task"], row["variant"]
        need(all(map(_name, key)) and key not in cells, "row is unnamed or repeated")
        need(row["passed"] is None or type(row["passed"]) is bool, "passed must be true, false or null")
        need(row["arm"] in ARMS and row["artifact_sha256"] == plan["arms"][row["arm"]], "row used another skill")
        need(row["settings_sha256"] == plan["settings_sha256"], "row used other model settings")
        cells[key] = row["passed"]
    need(set(cells) == {(a, t, v) for a in ARMS for t, vs in plan["scenarios"].items() for v in vs},
         "every arm must cover exactly the planned tasks and variants")

    done = {a: {t for t, vs in plan["scenarios"].items() if all(cells[a, t, v] for v in vs)} for a in ARMS}
    unscored = {a: sum(k[0] == a and passed is None for k, passed in cells.items()) for a in ARMS}
    report = {"scope": SCOPE, "scenarios": len(plan["scenarios"]), "unscored_rows": unscored}
    if costs:
        charged = _charge(plan, results)
        report["costs"] = {a: {k: float(v) if isinstance(v, Fraction) else v for k, v in row.items()}
                           for a, row in charged.items()}
    if any(unscored.values()):
        # A missing score is not a failure: it could hide a rival's win.
        return {**report, "decision": "hold" if reasons else "unknown",
                "reasons": [*reasons, "unscored rows"], "complete": None, "against": None}
    against = {a: {"gained": sorted(done["candidate"] - done[a]), "lost": sorted(done[a] - done["candidate"])}
               for a in ARMS[1:]}
    reasons += [f"does not complete more scenarios than {a}" for a in ARMS[1:]
                if len(done["candidate"]) <= len(done[a])]
    if costs:
        held, verdict = _cost_verdict(plan, charged, done)
        reasons += held
        report.update(verdict)
    return {**report, "decision": "hold" if reasons else "clears", "reasons": reasons,
            "complete": {a: len(done[a]) for a in ARMS}, "against": against}
