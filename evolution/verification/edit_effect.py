"""Opt-in: did a skill edit cause the change it was meant to make, and nothing else?

  python -m evolution.verification.edit_effect results.json --plan plan.json --texts texts.json --plan-sha256 DIGEST

Reads recorded runs of four arms. It runs no model. Exit codes: 0 clears; 1 hold or unknown; 2 refused.
"""
import argparse
import json
import sys
from difflib import SequenceMatcher
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path

from evolution.core.pair_gate import tail

from .budget_quality import _loss_bound
from .cli import _finite, _unique
from .content_placebo import _count, _names, _runs, _words
from .matched_baselines import SHARED, _digest, _name, need

SCOPE = "recorded panel only; not permission to apply"
TEXTS = ("before", "edit", "noop")
# "reject" reruns the unchanged text: what a policy that refuses every edit would ship.
ARTIFACT = {"before": "before", "reject": "before", "noop": "noop", "edit": "edit"}
CONTROLS = ("noop", "reject")
CHANGES = ("acquire", "retire")
PLAN = {*SHARED, "texts", "terms", "learned_from", "cases", "repeats", "comparisons"}
CASE = {"family", "kind", "pair", "state_sha256", "intent_sha256", "old", "want"}
ROW = {"run", "arm", "case", "repeat", "artifact_sha256", "observed"}


def check_plan(plan):
    """Return the intent pairs as {name: (changed case, preserved case)}."""
    need(isinstance(plan, dict) and set(plan) == PLAN, "plan has missing or extra fields")
    need(all(_digest(plan[k]) for k in SHARED), "plan needs task, grader and settings digests")
    texts, cases = plan["texts"], plan["cases"]
    need(isinstance(texts, dict) and set(texts) == set(TEXTS) and all(map(_digest, texts.values()))
         and len(set(texts.values())) == 3, "plan needs three different texts")
    need(_names(plan["terms"]) and plan["terms"] and all(map(_words, plan["terms"])), "plan must name the edit's terms")
    need(_names(plan["learned_from"]) and plan["learned_from"], "plan must list the families learned from")
    need(_count(plan["repeats"], 1, 100) and _count(plan["comparisons"], 1, 10_000), "repeats or comparisons is out of range")
    need(isinstance(cases, dict) and cases and all(map(_name, cases)), "plan needs named cases")
    asked, pairs = {}, {}
    for name, c in cases.items():
        need(isinstance(c, dict) and set(c) == CASE, "case has missing or extra fields")
        need(_name(c["family"]) and _name(c["want"]) and _digest(c["state_sha256"]) and _digest(c["intent_sha256"]),
             "case needs a family, wanted answer, state and intent")
        need(c["family"] not in plan["learned_from"], "a held-out family was used for learning")
        need(c["kind"] in (*CHANGES, "preserve"), "unknown case kind")
        need(_name(c["old"]) and c["old"] != c["want"] if c["kind"] == "retire" else c["old"] is None,
             "only a retire case names an old answer, and it must differ from the wanted one")
        need(asked.setdefault((c["state_sha256"], c["intent_sha256"]), name) == name, "two cases ask the same thing")
        need(c["pair"] is None or _name(c["pair"]), "pair must be a name or null")
        need(c["kind"] != "retire" or c["pair"], "a retire case needs a twin that still wants the old answer")
        if c["pair"]:
            pairs.setdefault(c["pair"], []).append(name)
    kinds = {c["kind"] for c in cases.values()}
    need("preserve" in kinds and kinds & set(CHANGES) and pairs, "plan needs a change, a preserved case and an intent pair")
    for key, names in pairs.items():
        names.sort(key=lambda n: cases[n]["kind"] == "preserve")
        twins = [cases[n] for n in names]
        need([c["kind"] == "preserve" for c in twins] == [False, True], "a pair is one change and one preserved case")
        change, keep = twins
        need(change["family"] == keep["family"] and change["state_sha256"] == keep["state_sha256"],
             "a pair must share its family and starting state")
        need(change["want"] != keep["want"], "a pair must want different answers")
        need(change["kind"] == "acquire" or keep["want"] == change["old"], "a retire twin must want the old answer")
        pairs[key] = tuple(names)
    return pairs


def _delta(before, after):
    """Words an edit adds and removes."""
    a, b = _words(before), _words(after)
    added, removed = [], 0
    for op, i, j, k, m in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            added += b[k:m]
            removed += j - i
    return added, removed


def check_texts(plan, texts):
    """The no-op must be an edit of the same size that says nothing about the change."""
    need(isinstance(texts, dict) and set(texts) == set(TEXTS) and all(isinstance(t, str) for t in texts.values()),
         "texts must hold exactly before, edit and noop")
    need(all(sha256(texts[k].encode()).hexdigest() == plan["texts"][k] for k in TEXTS), "a text differs from the plan")
    (new, cut), (filler, dropped) = (_delta(texts["before"], texts[k]) for k in ("edit", "noop"))
    need(new or cut, "the edit changes no words")
    for mine, other in ((len(new), len(filler)), (cut, dropped)):
        need(abs(mine - other) <= max(1, mine // 50), "noop must add and remove as many words as the edit")
    joined = f" {' '.join(filler)} "
    need(not any(f" {' '.join(_words(t))} " in joined for t in plan["terms"]), "noop states a term of the edit")
    need(not _runs(" ".join(new)) & _runs(" ".join(filler)), "noop copies the edit")
    return {"added": len(new), "removed": cut}


def _load(plan, results):
    need(isinstance(results, dict) and set(results) == {*SHARED, "rows"}, "results have missing or extra fields")
    need(all(results[k] == plan[k] for k in SHARED), "results use other tasks, settings or another grader")
    need(isinstance(results["rows"], list), "results need a list of rows")
    planned, seen, cells = set(product(ARTIFACT, plan["cases"], range(plan["repeats"]))), set(), {}
    for row in results["rows"]:
        need(isinstance(row, dict) and set(row) == ROW, "row has missing or extra fields")
        need(_name(row["run"]) and row["run"] not in seen, "each row needs its own run ID")
        need(_name(row["arm"]) and _name(row["case"]) and type(row["repeat"]) is int, "row does not name its run")
        cell = row["arm"], row["case"], row["repeat"]
        need(cell in planned and cell not in cells, "row is unplanned or repeated")
        need(row["artifact_sha256"] == plan["texts"][ARTIFACT[row["arm"]]], "row used another text")
        need(row["observed"] is None or isinstance(row["observed"], str), "observed must be text or null")
        seen.add(row["run"])
        cells[cell] = row["observed"]
    need(cells.keys() == planned, "every arm must cover exactly the planned runs")
    return cells


def _pair(change, keep, runs):
    """How one arm handled two requests that differ only in what the user wants."""
    if all(a == change["want"] and b == keep["want"] for a, b in runs):
        return "both"
    if all(a == b and a.strip() for a, b in runs):
        return "ignores intent"
    if all(a == keep["want"] and b == change["want"] for a, b in runs):
        return "swapped"
    return "partial"


def _judge(arm, cases, pairs, seen):
    """The same rules for the edit and for both controls."""
    others = [c for c in CONTROLS if c != arm]
    out = {"changed": [], "unchanged": {}, "unattributed": [], "lost": [], "pairs": {}}
    for name, c in cases.items():
        got = seen[arm, name]
        right = all(x == c["want"] for x in got)
        if c["kind"] == "preserve":
            if not right:
                out["lost"].append(name)
        elif not right:
            out["unchanged"][name] = ("old answer" if c["old"] in got else
                                      "no answer" if any(not x.strip() for x in got) else "other answer")
        elif any(c["want"] in seen[o, name] for o in others):
            out["unattributed"].append(name)
        else:
            out["changed"].append(name)
    for key, (a, b) in pairs.items():
        out["pairs"][key] = _pair(cases[a], cases[b], list(zip(seen[arm, a], seen[arm, b])))
    checks = {
        "an intended change did not happen": bool(out["unchanged"]),
        "a control made the same change": bool(out["unattributed"]),
        "a preserved case was lost": bool(out["lost"]),
        "an intent pair was not solved on both sides": any(v != "both" for v in out["pairs"].values()),
    }
    return {**out, "reasons": [why for why, failed in checks.items() if failed]}


def compare(plan, texts, results):
    pairs, size, cells = check_plan(plan), check_texts(plan, texts), _load(plan, results)
    cases, repeats = plan["cases"], range(plan["repeats"])
    kinds = {k: sum(c["kind"] == k for c in cases.values()) for k in (*CHANGES, "preserve")}
    report = {"scope": SCOPE, "cases": kinds, "pairs": len(pairs), "families": len({c["family"] for c in cases.values()}),
              "untested": [k for k in kinds if not kinds[k]], "words": size, "runs": len(cells)}
    unscored = sum(v is None for v in cells.values())
    if unscored:  # show no figures: they could steer which runs get repaired
        return {**report, "decision": "unknown", "unscored_runs": unscored, "reasons": ["a run has no score"]}
    seen = {(arm, name): [cells[arm, name, r] for r in repeats] for arm in ARTIFACT for name in cases}

    # The starting text must lack each change, show each old answer and keep each preserved case.
    unfit = sorted(name for name, c in cases.items() if (
        any(x != c["want"] for arm in ("before", "reject") for x in seen[arm, name]) if c["kind"] == "preserve" else
        c["want"] in seen["before", name] or c["kind"] == "retire" and any(x != c["old"] for x in seen["before", name])))
    arms = {arm: _judge(arm, cases, pairs, seen) for arm in ("edit", *CONTROLS)}

    alpha, blocks = Fraction(1, 20 * plan["comparisons"]), {}
    for name, c in cases.items():
        if c["kind"] != "preserve":
            block = blocks.setdefault(c["family"], dict.fromkeys(arms, 0))
            for arm in arms:
                block[arm] += all(x == c["want"] for x in seen[arm, name])
    worst = 0
    for control in CONTROLS:
        wins = sum(b["edit"] > b[control] for b in blocks.values())
        worst = max(worst, tail(wins + sum(b["edit"] < b[control] for b in blocks.values()), wins))
    kept = {c["family"] for c in cases.values() if c["kind"] == "preserve"}
    lost = {cases[name]["family"] for name in arms["edit"]["lost"]}
    reasons = [*arms["edit"]["reasons"],
               *(["the starting text does not fit the plan"] if unfit else []),
               *(["too few families changed"] if worst > alpha else [])]
    return {**report, "decision": "hold" if reasons else "clears", "unscored_runs": 0, "reasons": reasons,
            "unfit_cases": unfit, "arms": arms, "change_families": len(blocks), "p": worst,
            "preserve_families": len(kept), "families_lost_pct_at_most": _loss_bound(len(lost), len(kept), alpha)}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m evolution.verification.edit_effect", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", type=Path)
    p.add_argument("--plan", type=Path, required=True, help="cases, wanted answers and texts fixed before the first run")
    p.add_argument("--texts", type=Path, required=True, help="JSON with the before, edit and noop skill texts")
    p.add_argument("--plan-sha256", required=True, help="plan digest recorded before the first run")
    p.add_argument("--replay", type=Path, help="saved report; refuse if these inputs no longer produce it")
    a = p.parse_args(argv)
    try:
        raw = {"plan": a.plan.read_bytes(), "texts": a.texts.read_bytes(), "results": a.results.read_bytes()}
        digests = {f"{k}_sha256": sha256(v).hexdigest() for k, v in raw.items()}
        need(digests["plan_sha256"] == a.plan_sha256, "plan digest mismatch")
        data = {k: json.loads(v, object_pairs_hook=_unique, parse_constant=_finite) for k, v in raw.items()}
        report = {**compare(**data), **digests}
        text = json.dumps(report, sort_keys=True, allow_nan=False)
        need(a.replay is None or a.replay.read_text(encoding="utf-8").strip() == text, "saved report does not match its inputs")
        print(text)
        return int(report["decision"] != "clears")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError) as exc:
        print(f"integrity failure: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
