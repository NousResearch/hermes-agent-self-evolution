"""Opt-in: when all rivals have the same controls, pick the leader from learned-arm runs only.

  python -m evolution.verification.learned_selection check   DIR --contract-sha256 DIGEST
  python -m evolution.verification.learned_selection new     DIR --contract-sha256 DIGEST --rival NAME
  python -m evolution.verification.learned_selection run     DIR --contract-sha256 DIGEST --rival NAME \\
      --task T --variant V --repeat N -- CMD...
  python -m evolution.verification.learned_selection select  DIR --contract-sha256 DIGEST
  python -m evolution.verification.learned_selection confirm DIR --contract-sha256 DIGEST

DIR is a rival_confirmation campaign plus learned-selection.json. Confirmation still needs all four arms.
Exit codes: 0 done, selected or confirmed; 1 hold, unknown or no usable outcome; 2 refused.
"""
import argparse
import json
import sys
from fractions import Fraction
from functools import partial
from hashlib import sha256
from pathlib import Path

from . import attempt_ledger, rival_confirmation
from .content_placebo import _cell, check_placebo_plan
from .matched_baselines import need

ESTIMATOR = "learned_mean"
CONTROLS = ("unrelated", "reminder", "absent")


def load(folder, pin):
    """Read the pinned contract and its campaign. Refuse rivals whose controls differ."""
    raw = (folder / "learned-selection.json").read_bytes()
    need(sha256(raw).hexdigest() == pin, "contract digest mismatch")
    contract = rival_confirmation._json(raw)
    need(isinstance(contract, dict) and set(contract) == {"campaign_sha256", "estimator"}
         and contract["estimator"] == ESTIMATOR, f"contract must hold campaign_sha256 and estimator {ESTIMATOR}")
    rivals = rival_confirmation.load(folder, contract["campaign_sha256"])  # panels and settings are equal from here on
    first = next(iter(rivals.values()))["select"]["arms"]
    for name, rival in rivals.items():
        for arm in CONTROLS:
            need(rival["select"]["arms"][arm] == first[arm], f"{name}: rivals must share one {arm} control")
        # Bind the ledger to this contract, so runs recorded under another selection rule cannot be reused.
        rival["digests"]["select_sha256"] = sha256(f"{pin} {rival['digests']['select_sha256']}".encode()).hexdigest()
    return rivals, contract["campaign_sha256"]


def learned_mean(plan, score, units=None):
    """Percent of task repeats passed, with the weights content_placebo gives them. Not a gain over anything."""
    n, family = plan["repeats"], {}
    for name, tasks in plan["families"].items():
        wins = sum(all(score["learned", t, v, r] for v in vs) / Fraction(len(tasks) * n)
                   for t, vs in tasks.items() for r in range(n))
        family[name] = wins
    units = units or [[name] for name in family]
    return 100 * sum(sum(family[f] for f in unit) / len(unit) for unit in units) / len(units)


def choose(folder, rivals, campaign, *, pin):
    """Rank by the learned arm alone. Equal controls would take the same amount off every rival."""
    runs, seen, means, ledgers, unscored, retried, units = set(), set(), {}, {}, {}, {}, None
    for name, rival in rivals.items():
        plan, units = rival["select"], rival.get("units", {}).get("select")
        cells, ledgers[name] = rival_confirmation._ledger(folder, name, rival, "select", runs)
        need(set(cells) == {("learned", t, v, r) for t, vs in check_placebo_plan(plan).items() for v in vs
                            for r in range(plan["repeats"])}, f"{name}: ledger must cover exactly the planned learned runs")
        got = {cell: _cell(plan, row, seen) for cell, row in zip(cells, attempt_ledger.rows(cells))}
        unscored[name] = sum(passed is None for passed, _ in got.values())
        retried[name] = sum(again for _, again in got.values())
        if not unscored[name]:
            means[name] = learned_mean(plan, {cell: passed for cell, (passed, _) in got.items()}, units)
    report = {"scope": rival_confirmation.SCOPE, "campaign_sha256": campaign, "contract_sha256": pin, "estimator": ESTIMATOR,
              "ledgers_sha256": ledgers, "unscored_rows": unscored, "retried_rows": retried,
              **({"independent_units": len(units)} if units else {})}
    if any(unscored.values()):  # show no scores: they could steer which rows get retried
        return {**report, "decision": "unknown", "winner": None}, runs
    return {**report, "decision": "selected", "winner": max(means, key=means.get),
            "learned_points": {name: round(float(mean), 2) for name, mean in means.items()}}, runs


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m evolution.verification.learned_selection", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("check", "new", "run", "select", "confirm"):
        s = sub.add_parser(name)
        s.add_argument("folder", type=Path)
        s.add_argument("--contract-sha256", required=True, help="digest of learned-selection.json recorded before the first run")
        if name in ("new", "run"):
            s.add_argument("--rival", required=True)
    s = sub.choices["run"]
    for key in ("task", "variant", "repeat"):
        s.add_argument(f"--{key}", required=True, type=int if key == "repeat" else str)
    s.add_argument("command", nargs="+", help="after --; prints one JSON outcome")
    a = p.parse_args(argv)
    try:
        rivals, campaign = load(a.folder, a.contract_sha256)
        units = next(iter(rivals.values())).get("units")
        if not units:
            print("note: no origins recorded; related families are not detected", file=sys.stderr)
        if a.cmd in ("new", "run"):
            need(a.rival in rivals, "rival is not in the campaign")
            rival = rivals[a.rival]
            ledger = a.folder / a.rival / "select.jsonl", rival["select"], rival["digests"]["select_sha256"]
            if a.cmd == "new":
                attempt_ledger.create(*ledger)
                return 0
            cell = {"arm": "learned", "task": a.task, "variant": a.variant, "repeat": a.repeat}
            run, saved = attempt_ledger.run(*ledger, cell, a.command)
            print(json.dumps({"run": run, "saved": saved}))
            return int(not saved)
        if a.cmd == "check":
            report = {"scope": rival_confirmation.SCOPE, "decision": "ready", "rivals": list(rivals)}
            if units:
                report["independent_units"] = {stage: len(groups) for stage, groups in units.items()}
        else:
            report = getattr(rival_confirmation, a.cmd)(a.folder, rivals, campaign, partial(choose, pin=a.contract_sha256))
        print(json.dumps({**report, "estimator": ESTIMATOR, "contract_sha256": a.contract_sha256}, sort_keys=True))
        return int(report["decision"] not in ("ready", "selected", "content_supported"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError) as exc:
        print(f"integrity failure: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
