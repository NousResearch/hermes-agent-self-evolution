"""Opt-in: does an edit save money on held-out tasks, on every model, without solving fewer of them?

  python -m evolution.verification.budget_quality results.json --plan plan.json --plan-sha256 DIGEST

Reads recorded runs of two arms. It runs no model. Exit codes: 0 clears; 1 hold or unknown; 2 refused.
"""
import argparse
import json
import sys
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path

from evolution.core.pair_gate import tail

from .cli import _finite, _unique
from .content_placebo import _count, _names
from .matched_baselines import _digest, _name, need
from .workload_mix import _arm, _misses, _saving

SCOPE = "recorded paired panel only; not permission to apply"
ARMS = ("control", "candidate")
SHARED = {"tasks_sha256", "grader_sha256", "settings_sha256"}
PLAN = {*SHARED, "arms", "models", "families", "learned_from", "repeats", "uses", "min_saving_pct",
        "max_loss_points", "comparisons"}
RESULTS = {*SHARED, "rows", "receipts", "setup"}
CELL = ("model", "arm", "task", "repeat")
ROW = {*CELL, "artifact_sha256", "passed", "requests"}
BILL = {"id", "provider", "model", "settled", "prompt", "output", "cost"}


def check_plan(plan):
    """Return every planned run, and the family of every task."""
    need(isinstance(plan, dict) and set(plan) == PLAN, "plan has missing or extra fields")
    need(all(_digest(plan[k]) for k in SHARED), "plan needs task, grader and settings digests")
    arms, models, families = plan["arms"], plan["models"], plan["families"]
    need(isinstance(arms, dict) and set(arms) == set(ARMS) and _digest(arms["candidate"])
         and (arms["control"] is None or _digest(arms["control"])) and arms["control"] != arms["candidate"],
         "plan needs two different arms; only control may be null")
    need(isinstance(models, dict) and models and all(map(_name, [*models, *models.values()])),
         "plan must map each model to its provider")
    need(isinstance(families, dict) and families and all(map(_name, families)), "plan needs named task families")
    need(_names(plan["learned_from"]) and plan["learned_from"], "plan must list the families learned from")
    need(not set(plan["learned_from"]) & set(families), "a held-out family was used for learning")
    owner = {}
    for family, tasks in families.items():
        need(_names(tasks) and tasks and not owner.keys() & set(tasks), "each task needs exactly one family")
        owner.update(dict.fromkeys(tasks, family))
    need(_count(plan["repeats"], 1, 100) and _count(plan["uses"], 1, 10**9) and _count(plan["min_saving_pct"], 0, 99)
         and _count(plan["max_loss_points"], 1, 99) and _count(plan["comparisons"], 1, 10_000),
         "repeats, uses, saving, loss or comparisons is out of range")
    return set(product(models, ARMS, owner, range(plan["repeats"]))), owner


def _bills(rows, extra=()):
    need(isinstance(rows, list), "receipts must be a list")
    for one in rows:
        need(isinstance(one, dict) and set(one) - {"cache"} == BILL | set(extra), "receipt has missing or extra fields")
        need(_name(one["id"]) and _name(one["provider"]) and _name(one["model"]) and type(one["settled"]) is bool,
             "receipt needs an ID, model, provider and settled flag")
        need(one["settled"] or one["cost"] is None, "an open receipt has a cost")
        need(not one["settled"] or one["cost"] != 0, "a settled receipt reports no cost")
    return rows


def _cost(rows, model, provider, seen):
    """Exact spend, through the receipt checks workload-mix already uses."""
    rows = [{"models": [r["model"]], **{k: v for k, v in r.items() if k != "model"}} for r in rows]
    return _arm(model, provider, {"verified": True, "receipts": rows}, seen)[0]


def _load(plan, results):
    """Join rows and receipts to the planned roster. Nothing may be missing, extra, shared or unclaimed."""
    planned, owner = check_plan(plan)
    need(isinstance(results, dict) and set(results) == RESULTS, "results have missing or extra fields")
    need(all(results[k] == plan[k] for k in SHARED), "results use other tasks, settings or another grader")
    need(isinstance(results["rows"], list), "results need a list of rows")
    ledger = {}
    for one in _bills(results["receipts"], CELL[1:]):
        need(one["id"] not in ledger, "a receipt is charged twice")
        need(type(one["repeat"]) is int, "receipt repeat must be an integer")
        need(plan["models"].get(one["model"]) == one["provider"], "receipt uses another provider or model")
        ledger[one["id"]] = one
    need(results["setup"], "setup must list the requests that made the candidate")
    setup_ids = {one["id"] for one in _bills(results["setup"])}
    need(len(setup_ids) == len(results["setup"]) and not setup_ids & ledger.keys(), "a receipt is charged twice")
    cells, claimed = {}, set()
    for row in results["rows"]:
        need(isinstance(row, dict) and set(row) == ROW, "row has missing or extra fields")
        need(all(_name(row[k]) for k in CELL[:3]) and type(row["repeat"]) is int, "row does not name its run")
        cell = tuple(row[k] for k in CELL)
        need(cell in planned and cell not in cells, "row is unplanned or repeated")
        need(row["artifact_sha256"] == plan["arms"][row["arm"]], "row used another artifact")
        need(row["passed"] is None or type(row["passed"]) is bool, "passed must be true, false or null")
        need(_names(row["requests"]) and row["requests"], "row must list the requests it sent")
        for key in row["requests"]:
            need(key in ledger, "a request has no receipt")
            need(key not in claimed and tuple(ledger[key][k] for k in CELL) == cell, "a receipt belongs to another run")
            claimed.add(key)
        cells[cell] = row["passed"], [ledger[key] for key in row["requests"]]
    need(cells.keys() == planned, "both arms must cover exactly the planned runs")
    need(claimed == ledger.keys(), "a receipt belongs to no run")
    return cells, owner


def _at_most(k, n, p):
    """P(Binomial(n, p) <= k), exactly."""
    total, term = Fraction(0), (1 - p) ** n
    for i in range(k + 1):
        total += term
        term = term * (n - i) / (i + 1) * p / (1 - p)
    return total


def _loss_bound(k, n, alpha):
    """Largest share of families that may do worse, given k of n did (Clopper-Pearson), rounded up to 0.1 points."""
    low, high = 0, 1000
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (low, mid) if _at_most(k, n, Fraction(mid, 1000)) <= alpha else (mid, high)
    return high / 10


def _median_bound(values, alpha):
    """Exact lower bound on the median, or None when there are too few families for any bound."""
    n, best = len(values), None
    for i, value in enumerate(sorted(values)):
        if tail(n, n - i) > alpha:
            break
        best = value
    return best


def _judge(plan, cells, owner, model, setup, seen):
    """One model's verdict. Family blocks are [runs, control spend, control passes, candidate spend, candidate passes]."""
    blocks = {family: [0] * 5 for family in plan["families"]}
    for (m, arm, task, _), (passed, bills) in cells.items():
        if m == model:
            block, at = blocks[owner[task]], 1 + 2 * ARMS.index(arm)
            block[0] += arm == "control"
            block[at] += _cost(bills, model, plan["models"][model], seen)
            block[at + 1] += passed
    total = [sum(b[i] for b in blocks.values()) for i in range(5)]
    need(all(b[1] for b in blocks.values()) and total[3], "a family or arm reports no cost: savings cannot be measured")
    # Setup is charged once per planned use, and never leaves with a dropped family.
    charged, floor = [*total[:3], total[3] + setup, total[4]], plan["min_saving_pct"]
    whole = _saving({"all": charged}, {"all": total[0]})
    without = {f: _saving({"all": charged}, {"all": total[0]}, {"all": b}) if len(blocks) > 1 else None
               for f, b in blocks.items()}
    alpha, n = Fraction(1, 20 * plan["comparisons"]), len(blocks)
    worse = sorted(f for f, b in blocks.items() if b[4] < b[2])
    bound = _median_bound([100 * (1 - (b[3] + setup / n) / b[1]) for b in blocks.values()], alpha)
    fragile = sorted(f for f, saving in without.items() if _misses(saving, floor))
    margin = Fraction(plan["max_loss_points"], 100)
    checks = {
        "solves fewer runs": total[4] < total[2],
        "too many families may do worse": _at_most(len(worse), n, margin) > alpha,
        "saving per solved run misses the target": _misses(whole, floor),
        "saving depends on one family": bool(fragile),
        "too few families to bound the saving": bound is None,
        "typical family saving may miss the target": bound is not None and (bound < floor or bound <= 0),
    }

    def percent(saving):
        return None if saving is None else round(float(100 * saving[0] / saving[1]), 2) if saving[1] else None
    return {"reasons": [why for why, failed in checks.items() if failed], "runs": total[0],
            "passed": dict(zip(ARMS, (total[2], total[4]))),
            "cost": dict(zip(ARMS, (float(total[1]), float(total[3])))), "setup_share": float(setup),
            "saving_pct_per_solved": percent(whole),
            "saving_pct_without_family": {f: percent(s) for f, s in without.items()}, "fragile_families": fragile,
            "median_family_saving_pct_at_least": None if bound is None else round(float(bound), 2),
            "worse_families": worse, "families_worse_pct_at_most": _loss_bound(len(worse), n, alpha)}


def compare(plan, results):
    cells, owner = _load(plan, results)
    models, seen = plan["models"], set()
    report = {"scope": SCOPE, "families": len(plan["families"]), "tasks": len(owner), "repeats": plan["repeats"],
              "confidence": float(1 - Fraction(1, 20 * plan["comparisons"]))}
    bills = [*results["receipts"], *results["setup"]]
    unscored = sum(passed is None for passed, _ in cells.values())
    unsettled = sum(not one["settled"] for one in bills)
    if unscored or unsettled:  # show no figures: they could steer which runs get repaired
        return {**report, "decision": "unknown", "unscored_runs": unscored, "open_receipts": unsettled, "models": None}
    setup = sum(_cost([one], one["model"], one["provider"], seen) for one in results["setup"]) / plan["uses"]
    judged = {m: _judge(plan, cells, owner, m, setup, seen) for m in models}
    return {**report, "decision": "hold" if any(j["reasons"] for j in judged.values()) else "clears",
            "unscored_runs": 0, "open_receipts": 0, "models": judged}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m evolution.verification.budget_quality", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", type=Path)
    p.add_argument("--plan", type=Path, required=True, help="roster, prices and limits fixed before the first run")
    p.add_argument("--plan-sha256", required=True, help="plan digest recorded before the first run")
    p.add_argument("--replay", type=Path, help="saved report; refuse if these inputs no longer produce it")
    a = p.parse_args(argv)
    try:
        raw = {"plan": a.plan.read_bytes(), "results": a.results.read_bytes()}
        digests = {f"{k}_sha256": sha256(v).hexdigest() for k, v in raw.items()}
        need(digests["plan_sha256"] == a.plan_sha256, "plan digest mismatch")
        data = {k: json.loads(v, object_pairs_hook=_unique, parse_constant=_finite, parse_float=Decimal)
                for k, v in raw.items()}
        text = json.dumps({**compare(**data), **digests}, sort_keys=True, allow_nan=False)
        need(a.replay is None or a.replay.read_text(encoding="utf-8").strip() == text, "saved report does not match its inputs")
        print(text)
        return int(json.loads(text)["decision"] != "clears")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError, InvalidOperation) as exc:
        print(f"integrity failure: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
