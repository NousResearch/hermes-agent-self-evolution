"""Routing metrics, paired catalog comparison and regression gates."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from typing import Iterable, Optional

from evolution.routing.catalog import SkillCatalog, validate_candidate
from evolution.routing.dataset import RoutingDataset, RoutingExample, check_integrity
from evolution.routing.selectors import Decision, LexicalSelector, PredictionsSelector, Selector


def is_correct(ex: RoutingExample, d: Decision) -> bool:
    if d.unknown is not None:
        return False  # hallucinated names are never correct, not even as a rejection
    if ex.expected is None:
        return d.abstained and d.selected is None
    return d.selected == ex.expected


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


@dataclass
class RoutingMetrics:
    n: int
    accuracy: float
    accuracy_ci95: tuple
    positive_accuracy: float          # recall@1 on examples with a skill label
    abstention_recall: float          # no-skill examples correctly left unloaded
    abstention_precision: float       # of all abstentions, fraction that were right
    false_load_rate: float            # no-skill examples where some skill was loaded
    missed_rate: float                # labelled examples where router abstained
    decoy_capture_rate: float         # hard negatives routed to their decoy
    family_confusion_rate: float      # wrong pick inside the expected skill's family
    unknown_rate: float               # hallucinated / unparseable outputs
    catalog_tokens: int
    per_skill: dict = field(default_factory=dict)
    per_kind: dict = field(default_factory=dict)
    top_confusions: list = field(default_factory=list)
    skill_hits: dict[str, int] = field(default_factory=dict)
    abstention_hits: int = 0
    false_loads: int = 0
    unknowns: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


def _checked_decision(d: Decision, names: frozenset[str]) -> Decision:
    """Custom selectors may construct a Decision without using parse_selection."""
    if d.selected is None:
        if d.abstained is True and d.unknown is None:
            return d
        if d.abstained is False and isinstance(d.unknown, str):
            return d
    elif (isinstance(d.selected, str) and d.selected in names
          and d.abstained is False and d.unknown is None):
        return d
    # Preserve scores and the replay marker while excluding invalid picks from hits and loads.
    raw = d.selected if isinstance(d.selected, str) else "<invalid decision>"
    return replace(d, selected=None, abstained=False, unknown=raw)


def run(dataset: RoutingDataset, catalog: SkillCatalog, selector: Selector) -> list[Decision]:
    if isinstance(selector, PredictionsSelector):
        return selector.replay(dataset.examples, catalog)
    names = catalog.names
    return [_checked_decision(selector(ex.query, catalog), names) for ex in dataset.examples]


def score(dataset: RoutingDataset, catalog: SkillCatalog, decisions: list[Decision]) -> RoutingMetrics:
    exs = dataset.examples
    n = len(exs)
    if len(decisions) != n:
        raise ValueError("incomplete predictions")
    ok = [is_correct(e, d) for e, d in zip(exs, decisions)]
    pos = [(e, d, c) for e, d, c in zip(exs, decisions, ok) if e.expected is not None]
    neg = [(e, d, c) for e, d, c in zip(exs, decisions, ok) if e.expected is None]
    abst = [(e, d) for e, d in zip(exs, decisions) if d.abstained]
    hard = [(e, d) for e, d in zip(exs, decisions) if e.kind == "hard_negative"]
    fam_wrong = sum(1 for e, d, c in pos if not c and d.selected and catalog.family_of(d.selected) == catalog.family_of(e.expected))
    per_skill: dict = defaultdict(lambda: [0, 0])
    for e, d, c in pos:
        per_skill[e.expected][1] += 1
        per_skill[e.expected][0] += int(c)
    per_kind: dict = defaultdict(lambda: [0, 0])
    for e, c in zip(exs, ok):
        per_kind[e.kind][1] += 1
        per_kind[e.kind][0] += int(c)
    conf = Counter((e.expected or "NONE", d.outcome_label) for e, d, c in zip(exs, decisions, ok) if not c)
    k = sum(ok)
    abstention_hits = sum(c for *_, c in neg)
    false_loads = sum(1 for _, d, _ in neg if d.selected)
    unknowns = sum(d.unknown is not None for d in decisions)
    return RoutingMetrics(
        n=n,
        accuracy=round(k / n, 4) if n else 0.0,
        accuracy_ci95=wilson(k, n),
        positive_accuracy=round(sum(c for *_, c in pos) / len(pos), 4) if pos else 0.0,
        abstention_recall=round(abstention_hits / len(neg), 4) if neg else 0.0,
        abstention_precision=round(sum(1 for e, _ in abst if e.expected is None) / len(abst), 4) if abst else 0.0,
        false_load_rate=round(false_loads / len(neg), 4) if neg else 0.0,
        missed_rate=round(sum(1 for _, d, _ in pos if d.abstained) / len(pos), 4) if pos else 0.0,
        decoy_capture_rate=round(sum(1 for e, d in hard if d.selected == e.decoy) / len(hard), 4) if hard else 0.0,
        family_confusion_rate=round(fam_wrong / len(pos), 4) if pos else 0.0,
        unknown_rate=round(unknowns / n, 4) if n else 0.0,
        catalog_tokens=catalog.token_cost,
        per_skill={s: round(a / t, 4) for s, (a, t) in sorted(per_skill.items())},
        per_kind={s: {"accuracy": round(a / t, 4), "n": t} for s, (a, t) in sorted(per_kind.items())},
        skill_hits={s: a for s, (a, _) in sorted(per_skill.items())},
        abstention_hits=abstention_hits,
        false_loads=false_loads,
        unknowns=unknowns,
        top_confusions=[[a, b, c] for (a, b), c in conf.most_common(10)],
    )


def evaluate(dataset: RoutingDataset, catalog: SkillCatalog, selector: Selector) -> RoutingMetrics:
    return score(dataset, catalog, run(dataset, catalog, selector))


def calibrate_lexical(dev: RoutingDataset, catalog: SkillCatalog, fields=("name", "description"),
                      thresholds: Optional[Iterable[float]] = None,
                      margins: Iterable[float] = (0.0, 0.05, 0.1, 0.2, 0.3)) -> LexicalSelector:
    """Pick abstention threshold/margin on the dev split only (balanced accuracy)."""
    if not dev.examples or any(e.split != "dev" for e in dev.examples):
        raise ValueError("calibration requires a nonempty dev split only")
    base = LexicalSelector(fields)
    margins = tuple(margins)
    rows = []
    negatives = sum(e.expected is None for e in dev.examples)
    positives = len(dev.examples) - negatives
    for e in dev.examples:
        ranked = base.scores(e.query, catalog)
        if not ranked or ranked[0][1] <= 0:
            continue  # always abstains
        name, top = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        rows.append((top, (top - second) / top, name == e.expected, e.expected is None))
    rows.sort(reverse=True)
    if thresholds is None:
        # >= admits a whole tied group. Include the all-abstain partition.
        grid = {0.0, *(row[0] for row in rows)}
        if rows:
            grid.add(math.nextafter(rows[0][0], math.inf))
    else:
        grid = set(thresholds)
    if not grid or not margins or not all(math.isfinite(x) for x in (*grid, *margins)):
        raise ValueError("calibration grids must be nonempty and finite")
    ordered = sorted(grid, reverse=True)
    best_key = None
    for m in margins:
        i = hits = 0
        abstained = negatives
        for t in ordered:
            while i < len(rows) and rows[i][0] >= t:
                _, gap, correct, negative = rows[i]
                i += 1
                if gap >= m:
                    hits += correct
                    abstained -= negative
            # Common denominator 2 * positives * negatives; no display rounding.
            total = hits + abstained
            balanced = hits * negatives + abstained * positives if positives and negatives else total
            key = (balanced, total, -t, -m)
            if best_key is None or key > best_key:
                best_key = key
                base.threshold, base.margin = t, m
    return base


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar (binomial on discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


@dataclass
class PairedComparison:
    baseline: RoutingMetrics
    candidate: RoutingMetrics
    wins: list            # ids fixed by the candidate
    losses: list          # ids broken by the candidate
    mcnemar_p: float
    changed_skills: list
    captured: dict        # mutated skill -> ids of OTHER skills'/no-skill traffic it now takes
    victims: dict         # unchanged skill -> ids it lost
    skill_deltas: dict

    def as_dict(self) -> dict:
        d = asdict(self)
        return d


_SINGLE_REPLAY_ERROR = "a single set of predictions cannot represent both catalogs; use evaluate for replay"


class _UnboundReplay(ValueError):
    """A paired measurement cannot use single-catalog predictions."""


def compare(dataset: RoutingDataset, baseline: SkillCatalog, candidate: SkillCatalog,
            selector: Selector) -> PairedComparison:
    """Paired competitive routing: same queries, same selector, whole catalog.

    Every description competes with every other, so a candidate that broadens
    one skill shows up here as ``captured`` traffic and ``victims``.
    """
    if isinstance(selector, PredictionsSelector):
        raise _UnboundReplay(_SINGLE_REPLAY_ERROR)
    bd = run(dataset, baseline, selector)
    if any(d.replayed for d in bd):
        raise _UnboundReplay(_SINGLE_REPLAY_ERROR)
    cd = run(dataset, candidate, selector)
    if any(d.replayed for d in cd):
        raise _UnboundReplay(_SINGLE_REPLAY_ERROR)
    changed = sorted(e.name for e, f in zip(baseline.entries, candidate.entries) if e.description != f.description)
    wins, losses = [], []
    captured: dict = defaultdict(list)
    victims: dict = defaultdict(list)
    for ex, b, c in zip(dataset.examples, bd, cd):
        bo, co = is_correct(ex, b), is_correct(ex, c)
        if co and not bo:
            wins.append(ex.id)
        elif bo and not co:
            losses.append(ex.id)
            if ex.expected and ex.expected not in changed:
                victims[ex.expected].append(ex.id)
        if c.selected in changed and c.selected != ex.expected and b.selected != c.selected:
            captured[c.selected].append(ex.id)
    bm, cm = score(dataset, baseline, bd), score(dataset, candidate, cd)
    deltas = {s: round(cm.per_skill.get(s, 0) - bm.per_skill.get(s, 0), 4)
              for s in sorted(set(bm.per_skill) | set(cm.per_skill))
              if cm.per_skill.get(s, 0) != bm.per_skill.get(s, 0)}
    return PairedComparison(bm, cm, wins, losses, mcnemar_p(len(wins), len(losses)), changed,
                            dict(captured), dict(victims), deltas)


@dataclass
class GatePolicy:
    require_split: str = "test"
    max_net_losses: int = 0             # losses - wins must be <= this
    max_victim_losses: int = 0          # losses on skills the candidate did not edit
    max_captured: int = 0               # foreign queries newly pulled by edited skills
    max_abstention_drop: float = 0.0
    max_false_load_increase: float = 0.0
    max_unknown_rate: float = 0.0
    max_token_increase: int = 0
    max_description_chars: int = 500
    min_execution_product_delta: float = 0.0


@dataclass
class GateResult:
    accepted: bool
    reasons: list
    checks: dict

    def as_dict(self) -> dict:
        return asdict(self)


def regression_gate(dataset: RoutingDataset, baseline: SkillCatalog, candidate: SkillCatalog,
                    selector: Selector, policy: Optional[GatePolicy] = None,
                    pinned_digest: Optional[str] = None,
                    baseline_execution: float = 1.0, candidate_execution: float = 1.0,
                    *, check_reverse: bool = False) -> GateResult:
    """Accept a description candidate only if nothing regresses on the held-out split.

    Refuses (never silently passes) when split integrity fails, the evaluated
    split is not the required held-out split, the pinned digest differs, or the
    candidate changes anything besides descriptions.
    """
    policy = policy or GatePolicy()
    reasons: list[str] = []
    if policy.require_split != 'test' or not all(0 <= x <= 1 for x in (baseline_execution, candidate_execution)):
        return GateResult(False, ['require test split and valid execution rates'], {})
    full_integrity = check_integrity(dataset, baseline)
    if not full_integrity.ok:
        return GateResult(False, ["split integrity failed: " + "; ".join(full_integrity.errors[:5])], {})
    held = dataset.split(policy.require_split)
    if not held.examples:
        return GateResult(False, [f"no examples in required split {policy.require_split!r}"], {})
    if pinned_digest and held.digest() != pinned_digest:
        return GateResult(False, [f"held-out digest {held.digest()} != pinned {pinned_digest}"], {})
    contract = validate_candidate(baseline, candidate, policy.max_description_chars)
    if contract:
        return GateResult(False, contract, {})
    try:
        cmp_ = compare(held, baseline, candidate, selector)
    except _UnboundReplay as exc:
        return GateResult(False, [str(exc)], {})
    b, c = cmp_.baseline, cmp_.candidate
    victim_losses = sum(len(v) for v in cmp_.victims.values())
    captured = sum(len(v) for v in cmp_.captured.values())
    # Do not let abstention gains or a better executor hide lost discovery.
    support = Counter(e.expected for e in held.examples if e.expected is not None)
    positives = sum(support.values())
    negatives = b.n - positives
    before, after = sum(b.skill_hits.values()), sum(c.skill_hits.values())
    bprod = before / max(1, positives) * baseline_execution
    cprod = after / max(1, positives) * candidate_execution
    edited = {s: [support[s], b.skill_hits.get(s, 0), c.skill_hits.get(s, 0)]
              for s in cmp_.changed_skills}
    for skill, (n, old, new) in edited.items():
        if not n:
            reasons.append(f"{skill}: missing held-out positive coverage")
        elif not new:
            reasons.append(f"{skill}: zero correct positive routes")
        elif new < old:
            reasons.append(f"{skill}: positive hits dropped from {old} to {new}")
    if after < before:
        reasons.append("positive routing accuracy dropped")
    checks = {
        "positive_n": positives, "positive_hits": [before, after],
        "edited_support_and_hits": edited,
        "held_out_digest": held.digest(), "n": len(held.examples),
        "wins": len(cmp_.wins), "losses": len(cmp_.losses), "mcnemar_p": cmp_.mcnemar_p,
        "victim_losses": victim_losses, "captured": captured,
        "abstention_recall": [b.abstention_recall, c.abstention_recall],
        "false_load_rate": [b.false_load_rate, c.false_load_rate],
        "unknown_rate": c.unknown_rate,
        "tokens": [b.catalog_tokens, c.catalog_tokens],
        "discovery_x_execution": [round(bprod, 4), round(cprod, 4)],
    }
    if len(cmp_.losses) - len(cmp_.wins) > policy.max_net_losses:
        reasons.append(f"net regressions {len(cmp_.losses) - len(cmp_.wins)} > {policy.max_net_losses}")
    if victim_losses > policy.max_victim_losses:
        reasons.append(f"untouched skills lost {victim_losses} queries: {dict(cmp_.victims)}")
    if captured > policy.max_captured:
        reasons.append(f"edited skills captured {captured} foreign queries: {dict(cmp_.captured)}")
    if negatives and (b.abstention_hits - c.abstention_hits) / negatives > policy.max_abstention_drop:
        reasons.append("abstention recall dropped")
    if negatives and (c.false_loads - b.false_loads) / negatives > policy.max_false_load_increase:
        reasons.append("false-load rate increased")
    if c.unknowns / c.n > policy.max_unknown_rate:
        reasons.append(f"unknown/hallucinated selections {c.unknowns}/{c.n}")
    if c.catalog_tokens - b.catalog_tokens > policy.max_token_increase:
        reasons.append(f"catalog tokens +{c.catalog_tokens - b.catalog_tokens} > budget {policy.max_token_increase}")
    if cprod - bprod < policy.min_execution_product_delta - 1e-12:
        reasons.append("discovery x execution product regressed")
    if check_reverse:
        # Both catalogs move together; never pool the same requests as extra votes.
        reverse = regression_gate(held, SkillCatalog(baseline.entries[::-1]),
                                  SkillCatalog(candidate.entries[::-1]), selector, policy,
                                  pinned_digest, baseline_execution, candidate_execution)
        checks['reverse'] = reverse.checks
        reasons.extend(f'reverse: {reason}' for reason in reverse.reasons)
    return GateResult(not reasons, reasons, checks)
