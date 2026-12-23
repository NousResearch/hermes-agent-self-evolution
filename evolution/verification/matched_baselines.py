"""Opt-in check: does an edited skill beat no skill, the current skill and a handwritten one?

A gain over a weak starting skill can still finish below doing nothing. This reads scores
already collected for four matched arms and counts whole scenarios: every variant passed.
It can only refuse an edit the skill CLI already called improved. It runs no model.
"""
import re
from hashlib import sha256

from .skill_gate_report import vetoes

SCOPE = "recorded matched panel only; not a significance test or permission to apply"
ARMS = ("candidate", "current", "absent", "handwritten")
SHARED = ("tasks_sha256", "grader_sha256", "settings_sha256")
PLAN = {*SHARED, "gate_sha256", "arms", "scenarios"}
RESULTS = {"tasks_sha256", "grader_sha256", "rows"}
ROW = {"task", "variant", "arm", "artifact_sha256", "settings_sha256", "passed"}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def _digest(x):
    return isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x) is not None


def _name(x):
    return isinstance(x, str) and bool(x.strip())


def check_plan(plan):
    need(isinstance(plan, dict) and set(plan) == PLAN, "plan has missing or extra fields")
    need(all(_digest(plan[k]) for k in (*SHARED, "gate_sha256")), "plan needs task, grader, settings and gate digests")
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


def compare(plan, results, gate):
    check_plan(plan)
    reasons = vetoes(gate, plan["arms"]["candidate"], plan["arms"]["current"])
    need(isinstance(results, dict) and set(results) == RESULTS, "results have missing or extra fields")
    need(all(results[k] == plan[k] for k in RESULTS - {"rows"}), "results use another task set or grader")
    need(isinstance(results["rows"], list), "results need a list of rows")
    cells = {}
    for row in results["rows"]:
        need(isinstance(row, dict) and set(row) == ROW, "row has missing or extra fields")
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
    if any(unscored.values()):
        # A missing score is not a failure: it could hide a rival's win.
        return {**report, "decision": "hold" if reasons else "unknown",
                "reasons": [*reasons, "unscored rows"], "complete": None, "against": None}
    against = {a: {"gained": sorted(done["candidate"] - done[a]), "lost": sorted(done[a] - done["candidate"])}
               for a in ARMS[1:]}
    reasons += [f"does not complete more scenarios than {a}" for a in ARMS[1:]
                if len(done["candidate"]) <= len(done[a])]
    return {**report, "decision": "hold" if reasons else "clears", "reasons": reasons,
            "complete": {a: len(done[a]) for a in ARMS}, "against": against}
