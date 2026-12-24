"""Opt-in: confirm a campaign's leader at 0.05 / M, with M fixed before the first selection run.

  python -m evolution.verification.shared_confirmation check   DIR --contract-sha256 DIGEST
  python -m evolution.verification.shared_confirmation new     DIR --contract-sha256 DIGEST --rival NAME
  python -m evolution.verification.shared_confirmation run     DIR --contract-sha256 DIGEST --rival NAME --stage select \\
      --arm A --task T --variant V --repeat N -- CMD...
  python -m evolution.verification.shared_confirmation select  DIR --contract-sha256 DIGEST
  python -m evolution.verification.shared_confirmation confirm DIR --contract-sha256 DIGEST

DIR is a rival_confirmation campaign with origins, plus shared-confirmation.json. Runs no model.
Exit codes: 0 done, selected or confirmed; 1 hold, unknown or no usable outcome; 2 refused.
"""
import argparse
import fcntl
import os
import json
import sys
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from evolution.core.stats import paired_permutation_pvalue

from . import attempt_ledger, rival_confirmation
from .content_placebo import ARMS, _cell, _contrast, _count
from .matched_baselines import need


def load(folder, pin):
    """Read the pinned contract and its campaign. Bind every ledger of both stages to the contract."""
    raw = (folder / "shared-confirmation.json").read_bytes()
    need(sha256(raw).hexdigest() == pin, "contract digest mismatch")
    contract = rival_confirmation._json(raw)
    need(isinstance(contract, dict) and set(contract) == {"campaign_sha256", "promotion_attempts"}
         and _count(contract["promotion_attempts"], 1, 10_000),
         "contract must hold campaign_sha256 and promotion_attempts, a whole number from 1 to 10000")
    cutoff = Fraction(1, 20 * contract["promotion_attempts"])
    rivals = rival_confirmation.load(folder, contract["campaign_sha256"])
    first = next(iter(rivals.values()))
    need("units" in first, "campaign records no origins, so its independent origins cannot be counted")
    n = len(first["units"]["confirm"])
    need(paired_permutation_pvalue([0] * n, [1] * n) < cutoff,
         f"confirm: {n} independent origins can never reach p < {cutoff}")
    for rival in rivals.values():
        # The header is written before the first run, so results cannot be moved to another cutoff.
        rival["digests"] = {k: sha256(f"{pin} {v}".encode()).hexdigest() for k, v in rival["digests"].items()}
    return rivals, contract["campaign_sha256"], cutoff


def _check_headers(folder, rivals):
    for name, rival in rivals.items():
        for stage in rival_confirmation.STAGES:
            path = folder / name / f"{stage}.jsonl"
            if path.exists():
                with path.open("rb") as ledger:
                    attempt_ledger.read(ledger.readline(), rival[stage], rival["digests"][f"{stage}_sha256"])


def _create(folder, rivals, ledger):
    # Two starters can have read different contracts before either opened a ledger.
    fd = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        _check_headers(folder, rivals)
        attempt_ledger.create(*ledger)
    finally:
        os.close(fd)


def _against(plan, score, units, cutoff):
    got = {c: _contrast(plan, score, c, units=units) for c in ARMS[1:]}
    return {c: {**one, "shown": one["shown"] and one["p_value"] < cutoff} for c, one in got.items()}


def confirm(folder, rivals, campaign, cutoff):
    """Apply the campaign's own rules, then both of its tests again at the shared cutoff."""
    report = rival_confirmation.confirm(folder, rivals, campaign)
    if report["against"] is None:  # unscored rows
        return report
    name = report["winner"]
    rival, seen = rivals[name], set()
    cells, digest = rival_confirmation._ledger(folder, name, rival, "confirm", set())
    need(digest == report["attempts_sha256"], "confirmation ledger changed while it was read")
    plan, units = rival["confirm"], rival["units"]["confirm"]
    got = {cell: _cell(plan, row, seen) for cell, row in zip(cells, attempt_ledger.rows(cells))}
    score = {cell: passed for cell, (passed, _) in got.items()}
    # As in content_placebo: every retried row counts against the learned text.
    worst = {cell: cell[0] != "learned" if again else passed for cell, (passed, again) in got.items()}
    against, retries = (_against(plan, s, units, cutoff) for s in (score, worst))
    reasons = [f"gain over {c} not shown" for c in ARMS[1:] if not against[c]["shown"]]
    decision = "hold" if reasons else "content_supported"
    if not reasons:
        reasons = [f"gain over {c} depends on retried rows" for c in ARMS[1:] if not retries[c]["shown"]]
        decision = "unknown" if reasons else decision
    return {**report, "decision": decision, "reasons": reasons, "against": against, "against_if_retries_count_against": retries}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m evolution.verification.shared_confirmation", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("check", "new", "run", "select", "confirm"):
        s = sub.add_parser(name)
        s.add_argument("folder", type=Path)
        s.add_argument("--contract-sha256", required=True, help="digest of shared-confirmation.json recorded before the first run")
        if name in ("new", "run"):
            s.add_argument("--rival", required=True)
    s = sub.choices["run"]
    s.add_argument("--stage", required=True, choices=rival_confirmation.STAGES)
    for key in attempt_ledger.CELL:
        s.add_argument(f"--{key}", required=True, type=int if key == "repeat" else str)
    s.add_argument("command", nargs="+", help="after --; prints one JSON outcome")
    a = p.parse_args(argv)
    try:
        rivals, campaign, cutoff = load(a.folder, a.contract_sha256)
        if a.cmd in ("check", "run"):
            _check_headers(a.folder, rivals)
        if a.cmd in ("new", "run"):
            need(a.rival in rivals, "rival is not in the campaign")
            rival, stage = rivals[a.rival], getattr(a, "stage", "select")  # `select` opens the confirmation ledger
            ledger = a.folder / a.rival / f"{stage}.jsonl", rival[stage], rival["digests"][f"{stage}_sha256"]
            if a.cmd == "new":
                _create(a.folder, rivals, ledger)
                return 0
            run, saved = attempt_ledger.run(*ledger, {k: getattr(a, k) for k in attempt_ledger.CELL}, a.command)
            print(json.dumps({"run": run, "saved": saved}))
            return int(not saved)
        if a.cmd == "check":
            report = {"scope": rival_confirmation.SCOPE, "decision": "ready", "rivals": list(rivals)}
        elif a.cmd == "select":
            report = rival_confirmation.select(a.folder, rivals, campaign)
        else:
            report = confirm(a.folder, rivals, campaign, cutoff)
        print(json.dumps({**report, "cutoff": str(cutoff), "contract_sha256": a.contract_sha256}, sort_keys=True))
        return int(report["decision"] not in ("ready", "selected", "content_supported"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError) as exc:
        print(f"integrity failure: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
