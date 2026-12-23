"""Bound one paired contrast on a development pilot without dropping any assigned pair.

Input is the verdict file of the blinded pilot gate plus a plan fixed before the run and
pinned by digest. The gate writes passed=null whenever the assigned model gave no scored
result: transport fault, wrong model or a mix of models. Such an arm counts as 0 or 1,
whichever is worse, so the total gain lies in [A - B - b, A + a - B] for A treatment
passes, B control passes and a, b unscored arms. Exposure labels never move these bounds.
This describes one recorded panel. It is not a causal, delivery or transfer estimate.
"""
import re
from itertools import product

SCOPE = "recorded development panel only; not a causal, delivered-skill, transfer or promotion result"
PLAN = {"freeze_sha256", "grader_sha256", "cases", "models", "arms", "treatment", "control", "rows"}
VERDICT = {"kind", "freeze_sha256", "seal", "cached", "grader_sha256", "episodes"}
ROW = {"id", "case", "model", "arm", "ended", "refusal", "exposure", "passed"}
CHECKS = {"answer_correct", "collateral", "needless_edit", "grader_pass", "layout_kept"}
ENDED = {"done", "incomplete", "request-cap", "body-cap", "transport"}
LEVELS = {"na", "absent", "partial", "full", "unknown"}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def _digest(x):
    return isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x) is not None


def roster(plan):
    """The assignments in execution order; they must be every case x model x arm once."""
    need(isinstance(plan, dict) and set(plan) == PLAN, "plan has missing or extra fields")
    need(_digest(plan["freeze_sha256"]) and _digest(plan["grader_sha256"]), "plan needs freeze and grader digests")
    for key in ("cases", "models", "arms"):
        names = plan[key]
        need(isinstance(names, list) and names and all(isinstance(x, str) and x.strip() for x in names)
             and len(set(names)) == len(names), f"plan {key} must be distinct nonempty strings")
    need(plan["treatment"] != plan["control"] and {plan["treatment"], plan["control"]} <= set(plan["arms"]),
         "plan must name two different listed arms")
    need(isinstance(plan["rows"], list) and all(isinstance(r, list) and len(r) == 3 for r in plan["rows"]),
         "plan rows must be [case, model, arm]")
    rows = [tuple(r) for r in plan["rows"]]
    full = set(product(plan["cases"], plan["models"], plan["arms"]))
    need(len(rows) == len(full) and set(rows) == full, "plan rows must be every case x model x arm exactly once")
    return rows


def outcome(row):
    """True, False, or None when the assigned model has no scored result."""
    need(isinstance(row, dict) and ROW <= set(row), "episode has missing fields")
    ended, refusal, passed = row["ended"], row["refusal"], row["passed"]
    need(ended in ENDED and (refusal is None or isinstance(refusal, str) and refusal), "unknown ending or refusal")
    need(isinstance(row["exposure"], dict) and row["exposure"].get("level") in LEVELS, "unknown exposure")
    if ended == "transport" or refusal:
        need(set(row) == ROW, "ungraded episode carries grades")
        need(passed is (None if ended == "transport" else False), "verdict contradicts its ending")
        return passed
    need(set(row) == ROW | CHECKS and all(type(row[k]) is bool for k in CHECKS), "graded episode is malformed")
    good = row["answer_correct"] and not row["collateral"] and not row["needless_edit"]
    need(row["grader_pass"] is good and passed is (good and row["layout_kept"] and ended == "done"),
         "verdict contradicts its checks")
    return passed


def _bound(pairs):
    a, b = ([p[i] for p in pairs] for i in (0, 1))
    gain, lost_a, lost_b = a.count(True) - b.count(True), a.count(None), b.count(None)
    return {"pairs": len(pairs), "gain_total": [gain - lost_b, gain + lost_a],
            "unscored": {"treatment": lost_a, "control": lost_b}}


def bound(plan, verdict):
    rows = roster(plan)
    need(isinstance(verdict, dict) and set(verdict) == VERDICT, "verdict has missing or extra fields")
    need(verdict["kind"] == "dev-pilot", "only development pilots are accepted")
    need(_digest(verdict["seal"]), "verdict has no run seal")
    for key in ("freeze_sha256", "grader_sha256"):
        need(verdict[key] == plan[key], f"verdict {key} differs from the plan")
    episodes = verdict["episodes"]
    need(isinstance(episodes, list) and len(episodes) == len(rows), "need exactly one episode per assignment")
    cells = {}
    for i, (want, row) in enumerate(zip(rows, episodes)):
        got = outcome(row)
        need((row["id"], row["case"], row["model"], row["arm"]) == (f"e{i:02}", *want),
             "episode is not the planned assignment")
        cells[want] = got
    pairs = {m: [(cells[c, m, plan["treatment"]], cells[c, m, plan["control"]]) for c in plan["cases"]]
             for m in plan["models"]}
    return {"scope": SCOPE, "treatment": plan["treatment"], "control": plan["control"], "cases": len(plan["cases"]),
            **_bound([p for m in pairs.values() for p in m]), "by_model": {m: _bound(p) for m, p in pairs.items()},
            "seal": verdict["seal"]}
