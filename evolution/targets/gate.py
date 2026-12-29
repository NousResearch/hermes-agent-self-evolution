"""Fail-closed selection gate for an evolved target text.

The evolved text ships only if every check passes:

1. Evaluations are complete: any ``PolicyError`` aborts (exit 2), because a
   missing answer is not a zero and must not manufacture a win.
2. The evolved text differs from the baseline and passes the same
   constraints the proposer used.
3. Selection happens on **val** among {baseline, each fixed alternative,
   evolved}. Ties go to the baseline, then to alternatives — search must
   strictly win to be selected.
4. The frozen choice is then scored on the disjoint **test** split. It must
   beat the baseline with a paired permutation p < alpha, have a strictly
   higher mean than every fixed alternative and than the majority-label
   control, and the test split must be large enough that p < alpha is
   attainable at all (otherwise: underpowered, fail closed).

With ``suite.required_variants`` the evolved text must pass all of the above
AND the same strict comparisons on complete scenarios (every declared variant
correct). This second check can only refuse more; it never replaces the mean.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from fractions import Fraction

from evolution.core.stats import paired_permutation_pvalue
from evolution.targets.contract import (
    ContractError, Splits, Suite, assert_disjoint, complete_scenarios, normalize_request, validate_variants,
)
from evolution.targets.policy import Policy
from evolution.targets.search import score_text, target_problems

IMPROVED, NO_IMPROVEMENT, INVALID = 0, 1, 2


@dataclass
class GateReport:
    decision: str
    exit_code: int
    reasons: list[str] = field(default_factory=list)
    selected_on_val: str = ""
    val: dict[str, float] = field(default_factory=dict)
    test: dict[str, float] = field(default_factory=dict)
    p_vs_baseline: float = 1.0
    p_vs_alternatives: dict[str, float] = field(default_factory=dict)
    n_train: int = 0
    n_val: int = 0
    n_test: int = 0
    evolved_text: str = ""
    complete: dict | None = None  # only with required_variants

    def to_dict(self) -> dict:
        doc = asdict(self)
        if self.complete is None:
            del doc["complete"]  # default reports keep their existing shape
        return doc


def _unit(e):
    return ('group', e.group) if e.group else ('request', normalize_request(e.request))


def _fraction(score) -> Fraction:
    if isinstance(score, Fraction):
        return score
    if isinstance(score, int):
        return Fraction(int(score))
    if isinstance(score, float) and math.isfinite(score):
        return Fraction(str(score))
    raise ValueError("group scores must be finite numbers")


def _mean(scores: list[Fraction]) -> Fraction:
    return sum(scores, Fraction()) / len(scores) if scores else Fraction()


def group_scores(examples, scores) -> list[Fraction]:
    groups: dict[tuple[str, str], list[Fraction]] = {}
    for e, score in zip(examples, scores, strict=True):
        groups.setdefault(_unit(e), []).append(_fraction(score))
    return [_mean(values) for values in groups.values()]


def _mean_tail(before: list[Fraction], after: list[Fraction]) -> float:
    """Count exact sign-flip tails for bounded panels of paired scenario means."""
    changes = [y - x for x, y in zip(before, after, strict=True) if y != x]
    if 1 < len(changes) <= 512:
        counts = Counter(map(abs, changes))
        if len(counts) == 2:
            small, large = sorted(counts)
            if large == 2 * small:
                wins = sum(1 if d == small else 2 for d in changes if d > 0)
                return _two_condition_tail(counts[small], counts[large], wins)
        if len(changes) > 16 and len(counts) > 1:
            ratios = [d.as_integer_ratio() for d in changes]
            scale = math.lcm(*(den for _, den in ratios))
            integers = [num * (scale // den) for num, den in ratios]
            unit = math.gcd(*integers)
            weights = [w // unit for w in integers]
            losses = -sum(w for w in weights if w < 0)
            wins = sum(w for w in weights if w > 0)
            # Budget in primitive units, symmetrically even if the arms swap.
            if wins and losses and min(wins, losses) * len(weights) <= 100_000:
                # Flip subsets from the all-positive endpoint, counting ties.
                # Complementing subsets turns costs > losses into costs < wins.
                limit = min(losses, wins - 1)
                abs_weights = list(map(abs, weights))
                hits = None
                import os

                if os.environ.get("HERMES_DISABLE_NYTRO") != "1":
                    try:
                        from nytro.stdlib.stats import subset_sum_ways_i64

                        hits = subset_sum_ways_i64(abs_weights, limit)
                    except Exception:
                        hits = None
                if hits is None:
                    ways = [1] + [0] * limit
                    for w in abs_weights:
                        for cost in range(limit, w - 1, -1):
                            ways[cost] += ways[cost - w]
                    hits = sum(ways)
                total = 1 << len(weights)
                return (total - hits if wins <= losses else hits) / total
    return paired_permutation_pvalue(before, after)


def _two_condition_tail(partial: int, full: int, observed_wins: int) -> float:
    """Exact P(X + 2Y >= observed_wins) for independent fair binomial win counts."""
    tails = [1 << partial]
    term = 1
    for k in range(partial + 1):
        tails.append(tails[-1] - term)
        term = term * (partial - k) // (k + 1)
    hits, term = 0, 1
    for y in range(full + 1):
        needed = min(partial + 1, max(0, observed_wins - 2 * y))
        hits += term * tails[needed]
        term = term * (full - y) // (y + 1)
    return hits / (1 << (partial + full))


def _share(done: dict[str, bool]) -> Fraction:
    return _mean([Fraction(int(v)) for v in done.values()])


def _complete_majority(splits: Splits) -> dict[str, bool]:
    """Test scenarios completed by the constant label that completes most training scenarios."""
    counts = Counter({e.gold: 0 for e in splits.train})
    for label in counts:
        counts[label] = sum(complete_scenarios(splits.train, [int(e.gold == label) for e in splits.train]).values())
    top = min(counts, key=lambda label: (-counts[label], label))
    return complete_scenarios(splits.test, [int(e.gold == top) for e in splits.test])


def _majority_mean(splits: Splits, test_golds: list[str], *, grouped: bool = False) -> Fraction:
    sizes = Counter(_unit(e) for e in splits.train) if grouped else None
    counts: dict[str, Fraction] = {}
    for e in splits.train:
        weight = Fraction(1, sizes[_unit(e)] if sizes is not None else 1)
        counts[e.gold] = counts.get(e.gold, Fraction()) + weight
    top = min(counts, key=lambda label: (-counts[label], label))
    return _mean(group_scores(splits.test, [int(g == top) for g in test_golds]))


def majority_score(splits: Splits, test_golds: list[str], *, grouped: bool = False) -> float:
    """Select a constant label on train only, weighting rows or independent groups."""
    return float(_majority_mean(splits, test_golds, grouped=grouped))


def _compare_complete(rep: GateReport, splits: Splits, done: dict[str, dict[str, bool]], alpha: float) -> None:
    before, after = done["baseline"], done["evolved"]
    done["control:complete_majority"] = _complete_majority(splits)
    p = paired_permutation_pvalue([int(v) for v in before.values()], [int(v) for v in after.values()])
    rep.complete.update(
        test={k: round(float(_share(v)), 4) for k, v in done.items()}, p_vs_baseline=p,
        n_test_scenarios=len(after), n_before=sum(before.values()), n_after=sum(after.values()),
        gained=sorted(g for g in after if after[g] and not before[g]),
        lost=sorted(g for g in after if before[g] and not after[g]))
    for name, other in done.items():
        if name != "evolved" and _share(after) <= _share(other):
            rep.reasons.append(f"test: evolved does not complete more scenarios than {name}")
    if p >= alpha:
        rep.reasons.append(f"test complete-scenario gain not significant (p={p:.4f} >= {alpha})")


def gate(
    suite: Suite,
    splits: Splits,
    policy: Policy,
    evolved_text: str,
    *,
    alpha: float = 0.05,
) -> GateReport:
    return _gate(suite, splits, policy, evolved_text, alpha=alpha)


def _gate(suite, splits, policy, evolved_text, *, alpha=0.05, repick=None) -> GateReport:
    """``gate``; ``repick`` may swap the text once this run has scored the alternatives on val.

    It only names a text. Whatever it returns is constraint-checked and scored here like
    any other, so outdated search scores can cost a promotion but never supply evidence.
    """
    if not 0 < alpha < 1:
        raise ContractError('alpha must be in (0, 1)')
    assert_disjoint(splits)
    # Recheck here: Python callers can build a suite or splits without parse_suite.
    if suite.required_variants is not None:
        rows = splits.train + splits.val + splits.test
        validate_variants(suite.required_variants, rows)
        if Counter(rows) != Counter(suite.examples):
            raise ContractError("split rows must match the declared suite examples exactly")
    rep = GateReport("no_improvement", NO_IMPROVEMENT, n_train=len(splits.train),
                     n_val=len(splits.val), n_test=len(splits.test), evolved_text=evolved_text)
    baseline = suite.target.text
    contenders = {"baseline": baseline, **{f"alt:{k}": v for k, v in suite.alternatives.items()}}
    val = {name: score_text(policy, suite, text, splits.val) for name, text in contenders.items()}
    if repick is not None:
        evolved_text = rep.evolved_text = repick([val[f"alt:{k}"].scores for k in suite.alternatives])
    problems = target_problems(evolved_text, suite)
    if " ".join(evolved_text.split()) == " ".join(baseline.split()):
        problems.append("evolved text equals baseline")
    if not problems:
        contenders["evolved"] = evolved_text
        val["evolved"] = score_text(policy, suite, evolved_text, splits.val)
    else:
        rep.reasons += [f"evolved rejected: {p}" for p in problems]

    if suite.required_variants is not None:
        val_done = {k: complete_scenarios(splits.val, v.scores) for k, v in val.items()}
        rep.complete = {"required_variants": list(suite.required_variants),
                        "val": {k: round(float(_share(v)), 4) for k, v in val_done.items()}}
    for arm in val.values():
        arm.scores = group_scores(splits.val, arm.scores)
    val_means = {k: _mean(v.scores) for k, v in val.items()}
    rep.val = {k: round(v.mean, 4) for k, v in val.items()}
    # Insertion order = tie-break order: baseline, alternatives, evolved last.
    best = max(val_means, key=val_means.__getitem__)
    rep.selected_on_val = best
    if best != "evolved":
        if "evolved" in val:
            rep.reasons.append(f"{best} wins or ties on val ({val[best].mean:.3f} >= {val['evolved'].mean:.3f})")
        return rep
    if rep.complete is not None:
        for name, done in val_done.items():
            if name != "evolved" and _share(val_done["evolved"]) <= _share(done):
                rep.reasons.append(f"val: evolved does not complete more scenarios than {name}")
        if rep.reasons:
            return rep  # leave test untouched, as for a mean loss

    test = {name: score_text(policy, suite, text, splits.test) for name, text in contenders.items()}
    if rep.complete is not None:
        _compare_complete(rep, splits, {k: complete_scenarios(splits.test, v.scores) for k, v in test.items()}, alpha)
    for arm in test.values():
        arm.scores = group_scores(splits.test, arm.scores)
    test_means = {k: _mean(v.scores) for k, v in test.items()}
    rep.test = {k: round(v.mean, 4) for k, v in test.items()}
    golds = [e.gold for e in splits.test]
    majority = _majority_mean(splits, golds)
    group_majority = _majority_mean(splits, golds, grouped=True)
    rep.test["control:majority"] = float(majority)
    rep.test["control:group_majority"] = float(group_majority)
    ev = test["evolved"]
    ev_mean = test_means["evolved"]
    rep.p_vs_baseline = _mean_tail(test["baseline"].scores, ev.scores)
    for name in contenders:
        if name.startswith("alt:"):
            rep.p_vs_alternatives[name] = _mean_tail(test[name].scores, ev.scores)
            if ev_mean <= test_means[name]:
                rep.reasons.append(f"test: evolved {ev.mean:.3f} does not beat {name} {test[name].mean:.3f}")
    if ev_mean <= majority:
        rep.reasons.append("test: evolved does not beat the majority-label control")
    elif ev_mean <= group_majority:
        rep.reasons.append("test: evolved does not beat the group-weighted training majority")
    if ev_mean <= test_means["baseline"]:
        rep.reasons.append("test: evolved does not beat baseline")
    if 2.0 ** -len(ev.scores) >= alpha:
        rep.reasons.append(f"underpowered: {len(ev.scores)} independent test groups cannot reach p < {alpha}")
    elif rep.p_vs_baseline >= alpha:
        rep.reasons.append(f"test gain not significant (p={rep.p_vs_baseline:.4f} >= {alpha})")
    if not rep.reasons:
        rep.decision, rep.exit_code = "improved", IMPROVED
    return rep