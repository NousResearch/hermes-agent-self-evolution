"""Offline routing benchmark with ablations and negative controls.

All abstention parameters are calibrated on ``dev`` and reported on ``test``.
"""

from __future__ import annotations

import random
from dataclasses import replace
from typing import Optional

from evolution.routing.catalog import SkillCatalog
from evolution.routing.dataset import RoutingDataset, check_integrity
from evolution.routing.evaluate import calibrate_lexical, compare, evaluate, regression_gate
from evolution.routing.selectors import Decision, LexicalSelector, RandomSelector

HEADLINE = ("accuracy", "accuracy_ci95", "positive_accuracy", "abstention_recall", "false_load_rate",
            "decoy_capture_rate", "family_confusion_rate", "unknown_rate", "catalog_tokens")


def _head(m) -> dict:
    d = m.as_dict()
    return {k: d[k] for k in HEADLINE}


def shuffled_catalog(catalog: SkillCatalog, seed: int = 0) -> SkillCatalog:
    descs = [e.description for e in catalog.entries]
    rng = random.Random(seed)
    for _ in range(100):
        rng.shuffle(descs)
        if all(d != e.description for d, e in zip(descs, catalog.entries)):
            break
    return SkillCatalog(tuple(replace(e, description=d, body="") for e, d in zip(catalog.entries, descs)))


def _hallucinator(query: str, catalog: SkillCatalog) -> Decision:
    return Decision(None, unknown="made-up-skill")


def legacy_207_rejection_rate(dataset: RoutingDataset) -> float:
    """What #207 would report for the hallucinator: unknown -> None -> 'correct rejection'."""
    neg = [e for e in dataset.examples if e.expected is None]
    return 1.0 if neg else 0.0


def run_benchmark(catalog: SkillCatalog, dataset: RoutingDataset, broaden_skill: Optional[str] = None) -> dict:
    integrity = check_integrity(dataset, catalog)
    if not integrity.ok:
        return {"integrity": integrity.as_dict(), "error": "integrity failed; refusing to benchmark"}
    dev, test = dataset.split("dev"), dataset.split("test")
    for name, split in (("dev", dev), ("test", test)):
        if not split.examples:
            return {"integrity": integrity.as_dict(), "error": f"benchmark requires a nonempty {name} split"}
    out: dict = {"integrity": integrity.as_dict(), "catalog": {"skills": len(catalog.entries),
                 "digest": catalog.digest(), "tokens": catalog.token_cost},
                 "test_digest": test.digest(), "ablations": {}}
    variants = {
        "name+description (router view)": ("name", "description"),
        "name only": ("name",),
        "description only": ("description",),
        "name+description+category": ("name", "description", "category"),
        "name+description+body (privileged, not visible to Hermes router)": ("name", "description", "body"),
    }
    primary = None
    for label, fields in variants.items():
        sel = calibrate_lexical(dev, catalog, fields)
        m = evaluate(test, catalog, sel)
        out["ablations"][label] = {**_head(m), "threshold": sel.threshold, "margin": sel.margin}
        if primary is None:
            primary, primary_metrics = sel, m
    out["primary_detail"] = {"per_kind": primary_metrics.per_kind, "top_confusions": primary_metrics.top_confusions}
    out["ablations"]["router view, abstention disabled"] = _head(evaluate(test, catalog, LexicalSelector(("name", "description"))))
    shuf = shuffled_catalog(catalog)
    out["ablations"]["NEG: descriptions shuffled across skills"] = _head(evaluate(test, shuf, calibrate_lexical(dev, shuf, ("description",))))
    out["ablations"]["NEG: random selector (seed 0)"] = _head(evaluate(test, catalog, RandomSelector(0)))
    hm = evaluate(test, catalog, _hallucinator)
    out["ablations"]["NEG: hallucinating selector"] = {**_head(hm), "legacy_207_rejection_rate": legacy_207_rejection_rate(test)}

    # Paired competitive routing: a greedy broadening of one description.
    skill = broaden_skill or "github"
    entry = catalog.get(skill)
    if entry is not None:
        broad = catalog.with_descriptions({skill: entry.description + " Code, repo, review, bug, test, debug, commit, PR, email, notes, files, help with anything."})
        gate = regression_gate(dataset, catalog, broad, primary, pinned_digest=test.digest(),
                               policy=None)
        cmp_ = compare(test, catalog, broad, primary)
        out["competitive_broadening"] = {"skill": skill, "gate": gate.as_dict(), "captured": cmp_.captured,
                                         "victims": cmp_.victims, "wins": cmp_.wins, "losses": cmp_.losses}
        same = regression_gate(dataset, catalog, catalog, primary, pinned_digest=test.digest())
        out["identity_candidate_gate"] = same.as_dict()
    return out
