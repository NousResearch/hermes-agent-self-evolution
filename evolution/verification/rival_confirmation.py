"""Opt-in: pick the best of several learned skills, then test only that one on fresh task families.

  python -m evolution.verification.rival_confirmation check   DIR --campaign-sha256 DIGEST
  python -m evolution.verification.rival_confirmation select  DIR --campaign-sha256 DIGEST
  python -m evolution.verification.rival_confirmation confirm DIR --campaign-sha256 DIGEST

Each stage uses the content-placebo scorer and its attempt ledger. Runs no model. Exit codes: 0 plans are
sound, leader selected or confirmed; 1 hold or unknown; 2 refused.
"""
import argparse
import json
import re
import sys
from hashlib import sha256
from pathlib import Path

from .attempt_ledger import create, read, rows
from .cli import _finite, _unique
from .content_placebo import ARMS, _names, check_placebo_plan, compare
from .grader_controls import check_report
from .matched_baselines import _digest, need

SCOPE = "recorded rival campaign only; not permission to apply"
STAGES = ("select", "confirm")
PANEL = {"tasks_sha256", "families", "repeats"}  # all that may differ between the two stages of one rival
RIVAL = {"arms", "terms", "learned_from", "matched_sha256"}  # all that may differ between rivals in one stage


def _json(raw):
    return json.loads(raw, object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite)


def _same(a, b, free, why):
    need({k: v for k, v in a.items() if k not in free} == {k: v for k, v in b.items() if k not in free}, why)


def _score(rival, stage, cells):
    plan = rival[stage]
    results = {"tasks_sha256": plan["tasks_sha256"], "grader_sha256": plan["grader_sha256"], "rows": rows(cells)}
    return compare(plan, rival["texts"], results, rival["matched-plan"], rival["matched"], cells,
                   exact_gains=stage == "select", units=rival.get("units", {}).get(stage))


def _units(families, origins):
    """Join families that share an origin, directly or through another family of the panel."""
    units = []
    for family in families:
        linked = [u for u in units if any(origins[family] & origins[f] for f in u)]
        units = [u for u in units if u not in linked] + [[f for u in linked for f in u] + [family]]
    return units


def _check_origins(given, rivals):
    """Refuse a source shared between learning, selection and confirmation. Return each stage's independent units."""
    need(isinstance(given, dict) and set(given) == {"families", "matched_tasks"},
         "origins must label families and matched_tasks")
    panels = {stage: next(iter(rivals.values()))[stage]["families"] for stage in STAGES}
    learned = {f for r in rivals.values() for f in r["select"]["learned_from"]}
    matched = {t for r in rivals.values() for t in r["matched-plan"]["scenarios"]}
    for kind, names in (("families", learned.union(*panels.values())), ("matched_tasks", matched)):
        need(isinstance(given[kind], dict), f"origins: {kind} must map names to origins")
        odd = min(given[kind].keys() ^ names, default=None)
        need(odd is None, f"origins must label exactly the campaign's {kind}: {odd}")
        for name, labels in given[kind].items():
            need(_names(labels) and labels and all(re.fullmatch(r"[a-z0-9][a-z0-9._:/@#+-]*", x) for x in labels),
                 f"origins: {name} needs distinct lowercase origin names")
    origins = {f: set(labels) for f, labels in given["families"].items()}
    used = {"learning or matched": set().union(*(origins[f] for f in learned), *(given["matched_tasks"][t] for t in matched)),
            **{stage: set().union(*(origins[f] for f in panels[stage])) for stage in STAGES}}
    for a, b in (("learning or matched", "select"), ("learning or matched", "confirm"), STAGES):
        shared = min(used[a] & used[b], default=None)
        need(shared is None, f"one origin is used in both {a} and {b}: {shared}")
    units = {stage: _units(panels[stage], origins) for stage in STAGES}
    for stage, groups in units.items():
        need(len(groups) >= 5, f"{stage}: {len(groups)} independent origin groups; fewer than five can never reach p < 0.05")
    return units


def load(folder, pin):
    """Read every pinned plan and refuse a campaign whose runs could not count."""
    raw = (folder / "campaign.json").read_bytes()
    need(sha256(raw).hexdigest() == pin, "campaign digest mismatch")
    campaign = _json(raw)
    need(isinstance(campaign, dict) and set(campaign) - {"origins", "grader_controls"} == {"rivals"} and isinstance(campaign["rivals"], list)
         and len(campaign["rivals"]) >= 2, "campaign must list at least two rivals and, optionally, origins and grader_controls")
    rivals = {}
    for entry in campaign["rivals"]:
        need(isinstance(entry, dict) and set(entry) == {"name", "select_sha256", "confirm_sha256"},
             "rival has missing or extra fields")
        name = entry["name"]
        need(isinstance(name, str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) and name not in rivals,
             "rival names must be distinct lowercase folder names")
        files = {k: (folder / name / f"{k}.json").read_bytes() for k in (*STAGES, "texts", "matched-plan", "matched")}
        rival = rivals[name] = {k: _json(v) for k, v in files.items()}
        digests = {k: sha256(v).hexdigest() for k, v in files.items()}
        for stage in STAGES:
            need(_digest(entry[f"{stage}_sha256"]) and digests[stage] == entry[f"{stage}_sha256"],
                 f"{name}: {stage} plan digest mismatch")
            tasks, plan = check_placebo_plan(rival[stage]), rival[stage]
            need(plan["matched_sha256"] == digests["matched"], f"{name}: matched report digest mismatch")
            # Score an all-unfinished panel: every check that needs no outcome runs before money is spent.
            need(plan.get("attempt_ledger") is True, f"{name}: {stage} plan must set attempt_ledger")
            blank = [(a, t, v, r) for a in ARMS for t, vs in tasks.items() for v in vs for r in range(plan["repeats"])]
            blank = {cell: [{"run": str(i), "passed": None}] for i, cell in enumerate(blank)}
            need(_score(rival, stage, blank)["decision"] == "unknown", f"{name}: matched baselines did not clear")
        need(rival["matched"].get("plan_sha256") == digests["matched-plan"], f"{name}: matched report used another plan")
        _same(rival["select"], rival["confirm"], PANEL, f"{name}: stages differ in more than their tasks")
        rival["digests"] = {f"{s}_sha256": digests[s] for s in STAGES}
    first = next(iter(rivals.values()))
    for name, rival in rivals.items():
        for stage in STAGES:
            _same(rival[stage], first[stage], RIVAL, f"{name}: rivals must share the {stage} panel, settings and limits")
    need(len({r["select"]["arms"]["learned"] for r in rivals.values()}) == len(rivals), "two rivals are the same skill")
    old, new = first["select"], first["confirm"]
    need(old["tasks_sha256"] != new["tasks_sha256"], "both stages use one task set")
    need(not old["families"].keys() & new["families"].keys(), "a selection family is used for confirmation")
    need(not {t for f in old["families"].values() for t in f} & {t for f in new["families"].values() for t in f},
         "a selection task is used for confirmation")
    if "grader_controls" in campaign:
        given = campaign["grader_controls"]
        need(isinstance(given, dict) and set(given) == set(STAGES), "grader_controls must pin a report for each stage")
        for stage in STAGES:
            raw = (folder / f"{stage}-controls.json").read_bytes()
            need(sha256(raw).hexdigest() == given[stage], f"{stage}: grader control report digest mismatch")
            check_report(_json(raw), first[stage])  # all rivals share the stage's tasks and grader
    if "origins" in campaign:
        units = _check_origins(campaign["origins"], rivals)
        for rival in rivals.values():
            rival["units"] = units
    return rivals


def _ledger(folder, name, rival, stage, runs):
    raw = (folder / name / f"{stage}.jsonl").read_bytes()
    cells = read(raw, rival[stage], rival["digests"][f"{stage}_sha256"])
    for one in (one for group in cells.values() for one in group):
        need(one["run"] not in runs, "one run is recorded in two ledgers")
        runs.add(one["run"])
    return cells, sha256(raw).hexdigest()


def choose(folder, rivals, pin):
    """Rank by the smallest of the three control gains. Ties go to the rival listed first."""
    runs, gains, ledgers, unscored, retried, units = set(), {}, {}, {}, {}, {}
    for name, rival in rivals.items():
        cells, ledgers[name] = _ledger(folder, name, rival, "select", runs)
        got = _score(rival, "select", cells)
        unscored[name], retried[name] = sum(got["unscored_rows"].values()), sum(got["retried_rows"].values())
        units = {k: got[k] for k in ("independent_units",) if k in got}
        if got["against"]:
            gains[name] = min(c["gain_points"] for c in got["against"].values())
    report = {"scope": SCOPE, "campaign_sha256": pin, "ledgers_sha256": ledgers, "unscored_rows": unscored,
              "retried_rows": retried, **units}
    if any(unscored.values()):  # show no gains: they could steer which rows get retried
        return {**report, "decision": "unknown", "winner": None}, runs
    # Round only for display: close gains can look identical without being tied.
    shown = {name: round(float(gain), 2) for name, gain in gains.items()}
    return {**report, "decision": "selected", "winner": max(gains, key=gains.get), "gain_points": shown}, runs


def _no_confirmation(folder, names):
    for name in names:
        need(not (folder / name / "confirm.jsonl").exists(), f"{name}: confirmation was already started")


def select(folder, rivals, pin, choose=choose):
    need(not (folder / "selection.json").exists(), "a leader was already selected")
    _no_confirmation(folder, rivals)
    report, _ = choose(folder, rivals, pin)
    if report["winner"]:
        with open(folder / "selection.json", "x") as fh:
            json.dump(report, fh, sort_keys=True)
        winner = rivals[report["winner"]]
        create(folder / report["winner"] / "confirm.jsonl", winner["confirm"], winner["digests"]["confirm_sha256"])
    return report


def confirm(folder, rivals, pin, choose=choose):
    raw = (folder / "selection.json").read_bytes()
    chosen, runs = choose(folder, rivals, pin)
    need(_json(raw) == chosen, "selection record does not follow from the selection ledgers")
    name = chosen["winner"]
    _no_confirmation(folder, rivals.keys() - {name})
    cells, digest = _ledger(folder, name, rivals[name], "confirm", runs)
    return {**_score(rivals[name], "confirm", cells), "scope": SCOPE, "winner": name, "campaign_sha256": pin,
            "selection_sha256": sha256(raw).hexdigest(), "attempts_sha256": digest}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m evolution.verification.rival_confirmation", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("check", *STAGES))
    p.add_argument("folder", type=Path)
    p.add_argument("--campaign-sha256", required=True, help="digest of campaign.json recorded before the first run")
    a = p.parse_args(argv)
    try:
        rivals = load(a.folder, a.campaign_sha256)
        units = next(iter(rivals.values())).get("units")
        if not units:
            print("note: no origins recorded; related families are not detected", file=sys.stderr)
        if a.cmd == "check":
            report = {"scope": SCOPE, "decision": "ready", "rivals": list(rivals)}
            if units:
                report["independent_units"] = {stage: len(groups) for stage, groups in units.items()}
        else:
            report = (select if a.cmd == "select" else confirm)(a.folder, rivals, a.campaign_sha256)
        print(json.dumps(report, sort_keys=True))
        return int(report["decision"] not in ("ready", "selected", "content_supported"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError) as exc:
        print(f"integrity failure: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
