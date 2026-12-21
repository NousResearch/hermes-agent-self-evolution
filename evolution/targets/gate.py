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
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from fractions import Fraction

from evolution.core.stats import paired_permutation_pvalue
from evolution.targets.contract import Splits, Suite, ContractError, assert_disjoint, normalize_request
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

    def to_dict(self) -> dict:
        return asdict(self)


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


def gate(
    suite: Suite,
    splits: Splits,
    policy: Policy,
    evolved_text: str,
    *,
    alpha: float = 0.05,
) -> GateReport:
    if not 0 < alpha < 1:
        raise ContractError('alpha must be in (0, 1)')
    assert_disjoint(splits)
    rep = GateReport("no_improvement", NO_IMPROVEMENT, n_train=len(splits.train),
                     n_val=len(splits.val), n_test=len(splits.test), evolved_text=evolved_text)
    baseline = suite.target.text
    problems = target_problems(evolved_text, suite)
    if " ".join(evolved_text.split()) == " ".join(baseline.split()):
        problems.append("evolved text equals baseline")
    contenders = {"baseline": baseline, **{f"alt:{k}": v for k, v in suite.alternatives.items()}}
    if not problems:
        contenders["evolved"] = evolved_text
    else:
        rep.reasons += [f"evolved rejected: {p}" for p in problems]

    val = {name: score_text(policy, suite, text, splits.val) for name, text in contenders.items()}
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

    test = {name: score_text(policy, suite, text, splits.test) for name, text in contenders.items()}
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
    rep.p_vs_baseline = paired_permutation_pvalue(test["baseline"].scores, ev.scores)
    for name in contenders:
        if name.startswith("alt:"):
            rep.p_vs_alternatives[name] = paired_permutation_pvalue(test[name].scores, ev.scores)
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