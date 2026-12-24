"""Read-only: how many runs and requests did these rival campaigns use? Runs no model.

  python -m evolution.verification.campaign_usage DIR DIGEST [DIR DIGEST ...]

DIGEST is the one the campaign was run under: of campaign.json, learned-selection.json or
shared-confirmation.json. Exit codes: 0 counted; 1 counted, and more confirmations were started than a
shared contract declared; 2 refused.
"""
import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

from . import learned_selection, rival_confirmation, shared_confirmation
from .matched_baselines import need

SCOPE = "recorded runs and requests only; no money, and not permission to apply"


def load(folder, pin):
    """Return the rivals, with the ledger digests of the rule they ran under, and any declared confirmations."""
    for rule in (shared_confirmation, learned_selection):
        path = folder / f"{rule.__name__.rpartition('.')[2].replace('_', '-')}.json"
        if path.exists() and sha256(path.read_bytes()).hexdigest() == pin:
            rivals = rule.load(folder, pin)[0]
            return rivals, json.loads(path.read_bytes()).get("promotion_attempts")
    return rival_confirmation.load(folder, pin), None


def _read(folder, rivals, confirmed):
    """Return {(rival, stage): {run: ((plan, cell, position), cap, attempt)}} for every ledger that exists."""
    ledgers, ids = {}, set()
    for name, rival in rivals.items():
        for stage in rival_confirmation.STAGES:
            path = folder / name / f"{stage}.jsonl"
            if not path.exists():
                need(not Path(f"{path}.locks").exists(), f"{name}: {stage} runs were launched but their ledger is missing")
                continue
            cells, digest = rival_confirmation._ledger(folder, name, rival, stage, ids)
            if stage == "confirm" and cells:
                raw = path.read_bytes()
                need(sha256(raw).hexdigest() == digest, "confirmation changed during accounting; retry")
                # The recorder acknowledges newline-terminated events only. A resumed
                # snapshot can add a retry instead of the original outcome.
                confirmed.add(raw[:raw.rindex(b"\n") + 1])
            ledgers[name, stage] = {
                one["run"]: ((rival["digests"][f"{stage}_sha256"], cell, i), rival[stage]["max_requests"], one)
                for cell, group in cells.items() for i, one in enumerate(group)}
    return ledgers


def _sum(runs):
    known = [(one["requests"], cap) for _, cap, one in runs.values() if "requests" in one]
    lost = [cap for _, cap, one in runs.values() if "requests" not in one]
    total, over = sum(n for n, _ in known), sum(n > cap for n, cap in known)
    return {"runs": len(runs), "relaunches": sum(where[2] > 0 for where, _, _ in runs.values()), "unfinished_runs": len(lost),
            "requests_known": total, "over_cap_runs": over,
            # A run seen over the cap shows that nothing enforced it, so it bounds no unfinished run either.
            "requests_at_most": None if over and lost else total + sum(lost)}


def usage(pairs):
    campaigns, unique, confirmed, declared, rows = [], {}, set(), [], 0
    for folder, pin in pairs:
        rivals, attempts = load(folder, pin)
        declared += [attempts] if attempts else []
        ledgers = _read(folder, rivals, confirmed)
        for runs in ledgers.values():
            rows += len(runs)
            for run, new in runs.items():
                old = unique.setdefault(run, new)
                if old == new:
                    continue
                # A copy made while a run was open lacks its outcome. Any other difference is a conflict.
                need(old[:2] == new[:2] and ("requests" not in old[2] or "requests" not in new[2]),
                     f"copies of one run disagree: {run}")
                unique[run] = max(old, new, key=lambda x: "requests" in x[2])
        campaigns.append({"folder": str(folder), "digest": pin, "declared_confirmations": attempts,
                          "recorded": {f"{name}/{stage}": _sum(runs) for (name, stage), runs in ledgers.items()}})
    # Only an exact event prefix is an earlier copy, not a divergent confirmation.
    histories = sorted(confirmed)
    started = len(histories) - sum(b.startswith(a) for a, b in zip(histories, histories[1:]))
    return {"scope": SCOPE, "campaigns": campaigns, "total": _sum(unique), "copied_runs_not_added": rows - len(unique),
            "confirmations_started": started, "within_declared": started <= min(declared) if declared else None}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m evolution.verification.campaign_usage", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pairs", nargs="+", metavar="DIR DIGEST")
    a = p.parse_args(argv)
    try:
        need(len(a.pairs) % 2 == 0, "give a digest after every folder")
        report = usage([(Path(folder), pin) for folder, pin in zip(a.pairs[::2], a.pairs[1::2])])
        print(json.dumps(report, sort_keys=True))
        return int(report["within_declared"] is False)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError) as exc:
        print(f"integrity failure: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
