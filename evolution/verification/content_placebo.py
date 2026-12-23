"""Opt-in check: is a learned skill's gain due to what it says?

Any extra text, or one line pointing at the rule, can raise a score. This compares recorded
runs of the learned text with an unrelated text of equal length, a one-line reminder and no
skill. It follows a matched-baselines report that cleared. It runs no model.
"""
import re
from fractions import Fraction
from hashlib import sha256

from evolution.core.stats import paired_permutation_pvalue

from .matched_baselines import SHARED, _digest, _name, check_plan, need

SCOPE = "recorded placebo panel only; not permission to apply"
ALPHA = 0.05
ARMS = ("learned", "unrelated", "reminder", "absent")
TEXTS = ARMS[:3]
PLAN = {*SHARED, "matched_sha256", "base_sha256", "arms", "terms", "learned_from", "families",
        "repeats", "max_requests", "max_attempts", "min_gain_points"}
ROW = {"arm", "task", "variant", "repeat", "attempts"}
ATTEMPT = {"run", "loaded", "base_sha256", "settings_sha256", "requests", "passed"}
RUN = 8  # shared words in a row that count as copied text


def _names(x):
    return isinstance(x, list) and all(map(_name, x)) and len(set(x)) == len(x)


def _count(x, low, high):
    return type(x) is int and low <= x <= high


def _words(text):
    return re.findall(r"\w+", text.casefold())


def _runs(text, n=RUN):
    words = _words(text)
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def check_texts(plan, texts):
    need(isinstance(texts, dict) and set(texts) == set(TEXTS), "texts must hold exactly the three skills")
    for arm, text in texts.items():
        need(_name(text) and text == text.strip(), f"{arm} text must be a stripped body")
        need(sha256(text.encode()).hexdigest() == plan["arms"][arm], f"{arm} text is not the planned one")
    learned, unrelated, reminder = (texts[a] for a in TEXTS)
    size = {a: {"bytes": len(t.encode()), "words": len(t.split())} for a, t in texts.items()}
    need(all(abs(size["unrelated"][k] - n) * 50 <= n for k, n in size["learned"].items()),
         "unrelated text must match the learned one within 2% in bytes and words")
    need(len(reminder.splitlines()) == 1 and size["reminder"]["words"] <= 30
         and size["reminder"]["words"] * 4 <= size["learned"]["words"],
         "reminder must be one line of at most 30 words and a quarter of the learned text")
    low = {a: t.casefold() for a, t in texts.items()}
    terms = [t.casefold() for t in plan["terms"]]
    need(all(t in low["learned"] for t in terms), "every key term must occur in the learned text")
    need(not any(t in low["unrelated"] for t in terms), "unrelated text contains a key term")
    need(any(t in low["reminder"] for t in terms), "reminder must name a key term")
    need(not _runs(learned) & _runs(unrelated), "unrelated text copies the learned text")
    return size


def check_placebo_plan(plan):
    need(isinstance(plan, dict) and set(plan) - {"attempt_ledger"} == PLAN, "plan has missing or extra fields")
    need(plan.get("attempt_ledger", True) is True, "attempt_ledger must be true or left out")
    need(all(_digest(plan[k]) for k in (*SHARED, "matched_sha256", "base_sha256")), "plan needs its digests")
    arms, families = plan["arms"], plan["families"]
    need(isinstance(arms, dict) and set(arms) == set(ARMS) and arms["absent"] is None,
         "plan must name the four arms, with no skill for absent")
    need(all(_digest(arms[a]) for a in TEXTS) and len({arms[a] for a in TEXTS}) == 3, "texts must differ")
    need(_names(plan["terms"]) and plan["terms"], "plan needs key terms")
    need(isinstance(families, dict) and all(map(_name, families)), "plan needs named task families")
    need(len(families) >= 5, "fewer than five families can never reach p < 0.05")
    need(_names(plan["learned_from"]) and plan["learned_from"], "plan must list the families learned from")
    need(not set(plan["learned_from"]) & set(families), "a scored family was used for learning")
    tasks = {}
    for family, members in families.items():
        need(isinstance(members, dict) and members and all(map(_name, members)), "each family needs named tasks")
        for task, variants in members.items():
            need(task not in tasks and _names(variants) and variants, "tasks and variants must be distinct")
            tasks[task] = variants
    need(_count(plan["repeats"], 1, 100) and _count(plan["max_attempts"], 1, 10)
         and _count(plan["max_requests"], 1, 10_000) and _count(plan["min_gain_points"], 1, 100),
         "repeats, budget or minimum gain is out of range")
    return tasks


def _cell(plan, row, seen):
    """Return (score, retried). Only an attempt without a score may be retried."""
    attempts, artifact = row["attempts"], plan["arms"][row["arm"]]
    need(isinstance(attempts, list) and 1 <= len(attempts) <= plan["max_attempts"], "row broke the attempt limit")
    for i, one in enumerate(attempts):
        lost = "attempt_ledger" in plan and isinstance(one, dict) and set(one) == {"run", "passed"}
        need(lost or isinstance(one, dict) and set(one) == ATTEMPT, "attempt has missing or extra fields")
        need(_name(one["run"]) and one["run"] not in seen, "run is unnamed or reused")
        seen.add(one["run"])
        if lost:  # started, but left no outcome
            need(one["passed"] is None, "an unfinished attempt has a score")
            continue
        need(one["loaded"] == ([] if artifact is None else [artifact]), "run loaded other skills than its arm's")
        need(one["base_sha256"] == plan["base_sha256"], "run started from another state")
        need(one["settings_sha256"] == plan["settings_sha256"], "run used other model settings")
        need(_count(one["requests"], int(one["passed"] is not None), plan["max_requests"]),
             "run broke the shared request budget")
        need(one["passed"] is None or type(one["passed"]) is bool, "passed must be true, false or null")
        need(one["passed"] is None or i == len(attempts) - 1, "a scored attempt was retried")
    return attempts[-1]["passed"], len(attempts) > 1


def _contrast(plan, score, control, *, exact=False, units=None):
    """Mean gain over equally weighted units, tested by flipping whole units. A family is one unit unless grouped."""
    units = units or [[family] for family in plan["families"]]
    by_family = {arm: {family: sum(Fraction(sum(all(score[arm, t, v, r] for v in vs) for r in range(plan["repeats"])),
                                            plan["repeats"]) for t, vs in members.items()) / len(members)
                       for family, members in plan["families"].items()} for arm in ("learned", control)}
    means = {arm: [sum(got[f] for f in unit) / len(unit) for unit in units] for arm, got in by_family.items()}
    gain = (sum(means["learned"]) - sum(means[control])) / len(units)
    p = paired_permutation_pvalue(means[control], means["learned"], exact_max_n=24)
    return {"gain_points": gain * 100 if exact else round(float(gain * 100), 2), "p_value": p,
            "shown": gain * 100 >= plan["min_gain_points"] and p < ALPHA}


def compare(plan, texts, results, matched_plan, matched, recorded=None, *, exact_gains=False, units=None):
    tasks = check_placebo_plan(plan)
    need(("attempt_ledger" in plan) == (recorded is not None), "plan and command disagree about an attempt ledger")
    size = check_texts(plan, texts)
    check_plan(matched_plan)
    need(plan["tasks_sha256"] != matched_plan["tasks_sha256"] and tasks.keys().isdisjoint(matched_plan["scenarios"]),
         "use fresh tasks: matched panel digest or task name reused")
    need(matched_plan["arms"]["candidate"] == plan["arms"]["learned"], "matched report is about another skill")
    need(all(matched_plan[k] == plan[k] for k in ("grader_sha256", "settings_sha256")),
         "matched report used another grader or settings")
    need(isinstance(matched, dict) and matched.get("decision") in ("clears", "hold", "unknown"),
         "matched report has no decision")
    need(isinstance(results, dict) and set(results) == {"tasks_sha256", "grader_sha256", "rows"}
         and isinstance(results["rows"], list), "results have missing or extra fields")
    need(all(results[k] == plan[k] for k in ("tasks_sha256", "grader_sha256")), "results use another task set or grader")
    score, retried, seen, requests = {}, set(), set(), dict.fromkeys(ARMS, 0)
    for row in results["rows"]:
        need(isinstance(row, dict) and set(row) == ROW, "row has missing or extra fields")
        need(all(map(_name, (row["arm"], row["task"], row["variant"]))) and type(row["repeat"]) is int,
             "row is unnamed")
        key = row["arm"], row["task"], row["variant"], row["repeat"]
        need(key not in score and row["arm"] in ARMS, "row is repeated or has an unknown arm")
        score[key], again = _cell(plan, row, seen)
        if again:
            retried.add(key)
        requests[row["arm"]] += sum(one.get("requests", 0) for one in row["attempts"])
    need(set(score) == {(a, t, v, r) for a in ARMS for t, vs in tasks.items() for v in vs
                        for r in range(plan["repeats"])}, "every arm must cover exactly the planned runs")
    if recorded is not None:
        from .attempt_ledger import check_complete
        check_complete(recorded, results)

    unscored = {a: sum(k[0] == a and s is None for k, s in score.items()) for a in ARMS}
    report = {"scope": SCOPE, "families": len(plan["families"]), "size": size, "requests": requests,
              "retried_rows": {a: sum(k[0] == a for k in retried) for a in ARMS}, "unscored_rows": unscored}
    if units is not None:
        report["independent_units"] = len(units)
    if recorded is not None:
        # Their requests are unknown, so the request totals are lower bounds for these arms.
        report["unfinished_attempts"] = {a: sum("requests" not in one for k, group in recorded.items() if k[0] == a
                                                for one in group) for a in ARMS}
    reasons = [] if matched["decision"] == "clears" else [f"matched baselines: {matched['decision']}"]
    if any(unscored.values()):
        return {**report, "decision": "hold" if reasons else "unknown",
                "reasons": [*reasons, "unscored rows"], "against": None}
    against = {c: _contrast(plan, score, c, exact=exact_gains, units=units) for c in ARMS[1:]}
    reasons += [f"gain over {c} not shown" for c in ARMS[1:] if not against[c]["shown"]]
    decision = "hold" if reasons else "content_supported"
    if retried and not reasons:
        # Which runs lost their score may depend on the arm. Count every retry against the learned text.
        worst = {**score, **{k: k[0] != "learned" for k in retried}}
        reasons = [f"gain over {c} depends on retried rows" for c in ARMS[1:]
                   if not _contrast(plan, worst, c, units=units)["shown"]]
        decision = "unknown" if reasons else decision
    return {**report, "decision": decision, "reasons": reasons, "against": against}
