"""Opt-in, before a campaign: are there enough independent origins to show a positive average gain?

  python -m evolution.verification.power_ceiling DIR --campaign-sha256 DIGEST --gain-points 10

Reads the campaign that `rival_confirmation check` accepts, changes nothing and runs no model. It bounds tests of
"no origin gains on average", which is not the null of the campaign's own sign-flip test. Exit codes: 0 not ruled
out; 1 too few origins; 2 refused. With --promotion-attempts M, the 5% is shared by M confirmations.
"""
import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

from evolution.core.stats import paired_permutation_pvalue

from .content_placebo import ALPHA, _count
from .matched_baselines import need
from .rival_confirmation import load

SCOPE = "planning limit only; not a forecast, a score or permission to spend"


def ceiling(origins, gain, loss=100, attempts=1):
    """Most power any valid test of the mean can have if no origin's average gain exceeds `gain`. Exact.

    At a steady gain, a yes/no test can pass only once this reaches 1; below that, no valid one ever passes.
    """
    return min(Fraction(1), _cutoff(attempts) * (1 + Fraction(gain, loss)) ** origins)


def _cutoff(attempts):
    return Fraction(str(ALPHA)) / attempts


def origins_needed(gain, loss=100, attempts=1):
    n = 1
    while ceiling(n, gain, loss, attempts) < 1:
        n += 1
    return n


def _shared(plan, n, gain, loss, attempts):
    """The same two limits when `attempts` confirmations share the 5%. Smallest p-values come from the scorer."""
    limit, cutoff = ceiling(n, gain, loss, attempts), _cutoff(attempts)
    best = paired_permutation_pvalue([0] * n, [1] * n)
    # One small loss among equal gains. Above 24 origins `confirm` samples such panels, so p stops shrinking.
    mixed = paired_permutation_pvalue([0] * n, [2] * (n - 1) + [-1], exact_max_n=24)
    enough = 1
    while paired_permutation_pvalue([0] * enough, [1] * enough) >= cutoff:
        enough += 1
    return {"declared": attempts, "cutoff": str(cutoff), "used_by_campaign": False,
            "mean_null": {"max_power": float(limit), "max_power_exact": str(limit), "steady_gain_can_pass": limit == 1,
                          "origins_needed": origins_needed(gain, loss, attempts)},
            "flip_null": {"smallest_p_value": best, "origins_needed": enough,
                          "steady_gain_passes": best < cutoff and gain >= plan["min_gain_points"],
                          "no_ties_example_p_value": mixed, "no_ties_example_below_cutoff": mixed < cutoff}}


def plan_power(plan, units, gain, loss=100, attempts=None):
    need(_count(gain, 1, 100) and _count(loss, 1, 100), "gain and loss must be whole points from 1 to 100")
    need(attempts is None or _count(attempts, 1, 10_000), "promotion attempts must be a whole number from 1 to 10000")
    n, limit = len(units), ceiling(len(units), gain, loss)
    p = paired_permutation_pvalue([0] * n, [1] * n)
    shared = {} if attempts is None else {"promotion_attempts": _shared(plan, n, gain, loss, attempts)}
    return {"scope": SCOPE, "stage": "confirm", "families": len(plan["families"]), "independent_units": n,
            "gain_points": gain, "max_loss_points": loss,
            "mean_null": {"null": "no origin gains on average", "used_by_campaign": False,
                          "max_power": float(limit), "steady_gain_can_pass": limit == 1,
                          "origins_needed": origins_needed(gain, loss)},
            "flip_null": {"null": "in each origin, a gain and an equal loss are equally likely", "used_by_campaign": True,
                          "smallest_p_value": p, "steady_gain_passes": p < ALPHA and gain >= plan["min_gain_points"]},
            **shared, "decision": "not_ruled_out" if ceiling(n, gain, loss, attempts or 1) == 1 else "too_few_origins"}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m evolution.verification.power_ceiling", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--campaign-sha256", required=True, help="digest of campaign.json recorded before the first run")
    p.add_argument("--gain-points", type=int, required=True, help="assumed upper bound on each origin’s expected gain over the strongest control")
    p.add_argument("--max-loss-points", type=int, default=100,
                   help="largest loss the design allows in one origin, not the largest seen (default: 100)")
    p.add_argument("--promotion-attempts", type=int, metavar="M",
                   help="confirmations planned in total, of any candidate or the same one again, that could promote a skill")
    a = p.parse_args(argv)
    try:
        rival = next(iter(load(a.folder, a.campaign_sha256).values()))  # all rivals share the confirmation panel
        need("units" in rival, "campaign records no origins, so its independent origins cannot be counted")
        report = plan_power(rival["confirm"], rival["units"]["confirm"], a.gain_points, a.max_loss_points,
                            a.promotion_attempts)
        print(json.dumps(report, sort_keys=True))
        return int(report["decision"] != "not_ruled_out")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError) as exc:
        print(f"integrity failure: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
