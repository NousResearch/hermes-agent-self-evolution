"""Read the promotion verdict in evolve_skill's metrics.json without trusting its label.

A recorded refusal always stands. "improved" counts only if the constraints, scores,
p-value and protected rows in the same file support it; otherwise the file is refused.
"""
import re
from fractions import Fraction
from math import isclose

from evolution.core.stats import paired_permutation_pvalue

ALPHA = 0.05  # EvolutionConfig.significance_alpha; metrics.json does not record it
STOPPED = {"budget_exhausted", "evaluation_failed"}
REFUSED = STOPPED | {"no_change", "constraints_failed", "not_improved", "proxy_gain", "protected_veto", "source_changed"}
CONSTRAINTS = {"size_limit", "growth_limit", "content_retention", "non_empty", "skill_structure"}
FAILURE_KEYS = {"budget_stage", "failure_stage", "failure_type", "holdout_failure", "candidate_preserved"}
PROTECTED = {"verdict", "pass_threshold", "min_units", "dataset_digest", "categories", "rows"}
CATEGORY = {"rows", "units", "baseline_passing_rows", "baseline_passing_units", "regressed_rows", "covered"}
PROTECTED_ROW = {"ref", "case", "category", "baseline_passed", "evolved_passed"}


def need(ok, why):
    if not ok:
        raise ValueError(f"gate report: {why}")


def _is(x, kind, fields=None):
    return type(x) is kind and (fields is None or set(x) == fields)


def _count(x, low=0):
    return type(x) is int and x >= low


def _unit(x):
    return type(x) in (int, float) and 0 <= x <= 1  # also false for NaN


def _ref(x):
    return isinstance(x, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", x) is not None


def _scores(gate, key, size):
    values = gate.get(key)
    need(_is(values, list) and len(values) == size and all(map(_unit, values)), f"{key} is malformed")
    return values


def _exact_units(gate, units):
    """The fractions the producer tested. Rounded means could turn a tie into a win."""
    rows = gate["holdout_examples"]
    if gate["fitness"] == "exact":
        need("judge_unit_ratios" not in gate, "exact answers carry judge ratios")
        return [[Fraction(v).limit_denominator(rows) for v in arm] for arm in units]
    saved = gate.get("judge_unit_ratios")
    need(_is(saved, dict, {"baseline", "evolved"}), "judge ratios are missing")
    out = []
    for name, arm in zip(("baseline", "evolved"), units):
        texts = saved[name]
        need(_is(texts, list) and len(texts) == len(arm)
             and all(isinstance(t, str) and re.fullmatch(r"[0-9]+(/[1-9][0-9]*)?", t) for t in texts),
             "judge ratios are malformed")
        out.append([Fraction(t) for t in texts])
        need(all(0 <= r <= 1 and float(r) == v for r, v in zip(out[-1], arm)), "judge ratios contradict the unit scores")
    return out


def _check_scores(gate):
    n, votes = gate.get("holdout_examples"), gate.get("holdout_units")
    need(_count(n, 1) and _count(votes, 1) and votes <= n and type(gate.get("seed")) is int, "counts or seed are malformed")
    rows = [_scores(gate, f"{arm}_scores", n) for arm in ("baseline", "evolved")]
    units = [_scores(gate, f"{arm}_unit_scores", votes) for arm in ("baseline", "evolved")]
    need(votes < n or rows == units, "unit scores contradict the row scores")
    if gate["fitness"] == "exact":
        need(all(v in (0, 1) for arm in rows for v in arm), "exact answers must score 0 or 1")
    before, after = _exact_units(gate, units)
    means = sum(before) / votes, sum(after) / votes
    for key, want in zip(("baseline_score", "evolved_score", "improvement"), (*means, means[1] - means[0])):
        need(_unit(gate.get(key)) and isclose(gate[key], want, rel_tol=1e-9, abs_tol=1e-12), f"{key} contradicts the scores")
    p = gate.get("p_value")
    need(_unit(p) and isclose(p, paired_permutation_pvalue(before, after, seed=gate["seed"]), rel_tol=1e-9),
         "p_value contradicts the scores")
    need(means[1] > means[0] and p < ALPHA, "improved without a significant gain")
    return rows


def _check_protected(audit, scores, single_rows):
    need(_is(audit, dict, PROTECTED) and audit["verdict"] == "passed", "protected rows did not pass")
    bar, floor, found = audit["pass_threshold"], audit["min_units"], audit["categories"]
    need(_unit(bar) and bar > 0 and _count(floor, 1) and _ref(audit["dataset_digest"]), "protected rule is malformed")
    need(_is(found, dict) and found and _is(audit["rows"], list), "protected audit is empty")
    seen, last = {name: [0, 0] for name in found}, 0
    for row in audit["rows"]:
        need(_is(row, dict, PROTECTED_ROW) and _ref(row["ref"]) and _count(row["case"], last + 1)
             and row["case"] <= len(scores[0]) and isinstance(row["category"], str) and row["category"] in seen,
             "protected row is malformed")
        last = row["case"]
        passed = row["baseline_passed"], row["evolved_passed"]
        need(all(type(v) is bool for v in passed), "protected row is malformed")
        # The producer compares exact scores. A saved float equal to the bar may have rounded up.
        need(all(arm[last - 1] == bar or (arm[last - 1] > bar) is v for arm, v in zip(scores, passed)),
             "protected row contradicts its scores")
        need(passed != (True, False), "a protected row was lost")
        seen[row["category"]][0] += 1
        seen[row["category"]][1] += passed[0]
    for name, total in found.items():
        need(_is(total, dict, CATEGORY) and all(_count(total[k]) for k in CATEGORY - {"covered"}),
             "protected category is malformed")
        need([total["rows"], total["baseline_passing_rows"]] == seen[name] and total["regressed_rows"] == 0,
             "protected category contradicts its rows")
        units, passing = total["units"], total["baseline_passing_units"]
        need(total["covered"] is True and floor <= passing <= min(units, seen[name][1]) and units <= seen[name][0]
             and (not single_rows or [units, passing] == seen[name]), "protected category is not covered")


def vetoes(gate, candidate, current):
    """Recorded refusals, or [] for a supported "improved". ValueError when it cannot be trusted."""
    need(isinstance(gate, dict) and isinstance(gate.get("status"), str), "no status")
    status, digests = gate["status"], (gate.get("evolved_sha256"), gate.get("baseline_sha256"))
    need(status == "improved" or status in REFUSED, "unknown status")
    # A run stopped before it had a candidate records no digests. It is still a refusal.
    early = status in STOPPED and not {"evolved_sha256", "baseline_sha256"} & set(gate)
    need(early or digests == (candidate, current), "it is for other skills")
    if status != "improved":
        audit = gate.get("protected_holdout")
        lost = isinstance(audit, dict) and audit.get("verdict") in ("regression", "insufficient_coverage")
        return [f"existing gate: {status}"] + ["existing gate: protected rows not passed"] * lost
    need(gate.get("fitness") in ("judge", "exact"), "this fitness cannot establish an improvement")
    need(not FAILURE_KEYS & set(gate), "improved with a recorded failure")
    checks = gate.get("constraints")
    need(_is(checks, list) and all(_is(c, dict, {"name", "passed", "message"}) and isinstance(c["name"], str)
                                   and isinstance(c["message"], str) for c in checks), "constraints are malformed")
    names = [c["name"] for c in checks]
    need(len(set(names)) == len(names) and CONSTRAINTS <= set(names), "constraints are missing or repeated")
    need(gate.get("constraints_passed") is True and all(c["passed"] is True for c in checks), "constraints did not pass")
    scores = _check_scores(gate)
    if "protected_holdout" in gate:
        _check_protected(gate["protected_holdout"], scores, gate["holdout_units"] == gate["holdout_examples"])
    return []
