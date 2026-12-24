"""Read-only: does a supported confirmation hide a task family that did worse than no skill? Runs no model.

  python -m evolution.verification.group_regressions DIR DIGEST

DIGEST is the one the campaign was run under, as for label_sensitivity. Exit codes: 0 no family did worse;
1 one did, or it is unknown, or the confirmation is not supported; 2 refused.
"""
import argparse
import json
import sys
from pathlib import Path

from .content_placebo import ARMS, _contrast
from .label_sensitivity import confirmed_rows, load

SCOPE = "recorded confirmation runs only; one family's result can be chance, and this is not permission to apply"


def _gains(plan, score):
    """The scorer's own gain, one family at a time."""
    return {family: {c: _contrast({**plan, "families": {family: members}}, score, c, exact=True)["gain_points"]
                     for c in ARMS[1:]} for family, members in plan["families"].items()}


def _fewer(plan, score, family):
    """Task variants that passed less often with the learned text than with no skill."""
    out = []
    for task, variants in plan["families"][family].items():
        for v in variants:
            learned, absent = (sum(score[arm, task, v, r] for r in range(plan["repeats"])) for arm in ("learned", "absent"))
            if learned < absent:
                out.append({"task": task, "variant": v, "learned_passes": learned, "absent_passes": absent})
    return out


def regressions(plan, labels, retried):
    # As the scorer does: look again with every retried row counted against the learned text.
    worst = {cell: cell[0] != "learned" if cell in retried else passed for cell, passed in labels.items()}
    gains, floor = _gains(plan, labels), _gains(plan, worst)
    lost = [f for f in gains if gains[f]["absent"] < 0]
    unsure = [f for f in gains if f not in lost and floor[f]["absent"] < 0]
    return {"decision": "group_loss" if lost else "unknown" if unsure else "no_group_loss",
            "worse_than_no_skill": lost, "worse_if_retries_count_against": unsure, "repeats": plan["repeats"],
            "groups": {f: {"tasks": len(plan["families"][f]),
                           "gain_points": {c: round(float(x), 2) for c, x in gains[f].items()},
                           "fewer_passes_than_no_skill": _fewer(plan, labels, f)} for f in gains}}


def report(folder, pin):
    rivals, got, _ = load(folder, pin)
    base = {"scope": SCOPE, "confirmation": got["decision"], "winner": got["winner"], "attempts_sha256": got["attempts_sha256"]}
    if got["decision"] != "content_supported":  # no figures: they invite picking the families that did well
        return {**base, "decision": "not_supported", "reasons": got["reasons"], "groups": None}
    pooled = {c: one["gain_points"] for c, one in got["against"].items()}
    return {**base, "pooled_gain_points": pooled, **regressions(rivals[got["winner"]]["confirm"], *confirmed_rows(folder, rivals, got))}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m evolution.verification.group_regressions", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("digest", help="recorded before the first run")
    a = p.parse_args(argv)
    try:
        got = report(a.folder, a.digest)
        print(json.dumps(got, sort_keys=True))
        return int(got["decision"] != "no_group_loss")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError) as exc:
        print(f"integrity failure: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
