"""Objective decision contracts for tool-description and prompt-section evolution.

A *suite* freezes everything a run is judged on before any search starts:

- ``target``: the one text component that may change (a tool description or a
  system-prompt section), its size budget and the phrases it must keep.
- ``labels``: the closed decision set. Each label has a fixed *card* (the text
  the policy sees for that choice). The target text is the card of
  ``target.label``; every other card is frozen.
- ``alternatives``: fixed, handwritten competitors to the evolved text. They
  are scored on the same splits; search only counts if it beats them.
- ``examples``: requests with one gold label each. The score is exact label
  match, so it needs no judge and cannot be talked into a win.
- ``required_variants`` (optional): the conditions every scenario (``group``)
  must cover, one row each. The gate then also compares complete scenarios.

Splits are deterministic and group-aware (reusing ``split_examples``), and
train / val / test are asserted disjoint by group *and* normalized request.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from evolution.core.dataset_builder import EvalExample, split_examples

KINDS = ("tool_description", "prompt_section")


class ContractError(ValueError):
    """The suite cannot support an objective comparison."""


def normalize_request(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


@dataclass(frozen=True)
class DecisionExample:
    id: str
    request: str
    gold: str
    group: str = ""
    variant: str = ""

    @property
    def group_key(self) -> str:
        return self.group or f"__id_{self.id}"


@dataclass
class Target:
    kind: str
    name: str
    label: str
    text: str
    max_chars: int = 600
    max_growth: float = 1.0  # candidate may be at most (1 + max_growth) x baseline
    protected: list[str] = field(default_factory=list)  # regexes that must still match

    @property
    def char_limit(self) -> int:
        # Preserve decimal boundaries, e.g. 100 characters plus 15% permits 115.
        growth = Fraction(str(self.max_growth))
        return min(self.max_chars, int(len(self.text) * (1 + growth)))


@dataclass
class Suite:
    target: Target
    cards: dict[str, str]
    alternatives: dict[str, str]
    examples: list[DecisionExample]
    seed: int = 0
    train_ratio: float = 0.5
    val_ratio: float = 0.25
    required_variants: list[str] | None = None

    @property
    def labels(self) -> list[str]:
        return sorted(self.cards)

    def cards_with(self, text: str) -> dict[str, str]:
        cards = dict(self.cards)
        cards[self.target.label] = text
        return cards


@dataclass
class Splits:
    train: list[DecisionExample]
    val: list[DecisionExample]
    test: list[DecisionExample]


def load_suite(path: Path) -> Suite:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return parse_suite(raw)


def parse_suite(raw: dict) -> Suite:
    try:
        t = raw["target"]
        target = Target(
            kind=t["kind"],
            name=t["name"],
            label=t["label"],
            text=t["text"],
            max_chars=int(t.get("max_chars", 600)),
            max_growth=float(t.get("max_growth", 1.0)),
            protected=list(t.get("protected", [])),
        )
        cards = {str(k): str(v) for k, v in raw["labels"].items()}
        if "required_variants" in raw and any(
            not isinstance(e.get(key, ""), str) for e in raw["examples"] for key in ("group", "variant")
        ):
            raise ContractError("group and variant must be strings")
        examples = [
            DecisionExample(str(e["id"]), str(e["request"]), str(e["gold"]), str(e.get("group", "")),
                            str(e.get("variant", "")))
            for e in raw["examples"]
        ]
    except (KeyError, TypeError) as exc:
        raise ContractError(f"malformed suite: missing {exc}") from exc
    split = raw.get("split", {})
    suite = Suite(
        target=target,
        cards=cards,
        alternatives={str(k): str(v) for k, v in raw.get("alternatives", {}).items()},
        examples=examples,
        seed=int(split.get("seed", 0)),
        train_ratio=float(split.get("train", 0.5)),
        val_ratio=float(split.get("val", 0.25)),
        # Present but null is malformed ([] fails validation), not a silent opt-out.
        required_variants=(raw["required_variants"] or []) if "required_variants" in raw else None,
    )
    validate_suite(suite)
    return suite


def validate_variants(required: list[str] | None, examples: list[DecisionExample]) -> None:
    """Require exactly one distinguishable row per declared variant in every scenario."""
    if required is None:
        return
    if (not isinstance(required, (list, tuple)) or len(required) < 2
            or any(not isinstance(v, str) or not v.strip() for v in required)
            or len(set(required)) != len(required)):
        raise ContractError("required_variants must list at least two distinct nonempty names")
    scenarios: dict[str, list[DecisionExample]] = {}
    for e in examples:
        if not isinstance(e.group, str) or not isinstance(e.variant, str):
            raise ContractError("group and variant must be strings")
        if not e.group.strip():
            raise ContractError(f"example {e.id}: required_variants needs an explicit group")
        if e.variant not in required:
            raise ContractError(f"example {e.id}: missing or unknown variant {e.variant!r}")
        scenarios.setdefault(e.group, []).append(e)
    for group, rows in scenarios.items():
        seen = {e.variant for e in rows}
        if len(seen) != len(rows):
            raise ContractError(f"group {group!r}: repeated variant")
        missing = [v for v in required if v not in seen]
        if missing:
            raise ContractError(f"group {group!r}: missing variants {missing}")
        # The policy sees only the request, so identical text cannot test two variants.
        if len({e.request for e in rows}) != len(rows):
            raise ContractError(f"group {group!r}: variants have identical requests")


def complete_scenarios(examples, scores) -> dict[str, bool]:
    """Whether every row of each scenario is correct; callers validate the roster first."""
    done: dict[str, bool] = {}
    for e, score in zip(examples, scores, strict=True):
        done[e.group] = done.get(e.group, True) and score == 1
    return done


def validate_suite(suite: Suite) -> None:
    t = suite.target
    if t.kind not in KINDS:
        raise ContractError(f"target.kind must be one of {KINDS}, got {t.kind!r}")
    if t.label not in suite.cards:
        raise ContractError(f"target.label {t.label!r} is not a declared label")
    if len(suite.cards) < 2:
        raise ContractError("need at least two labels for a decision")
    if not t.text.strip():
        raise ContractError("baseline target text is empty")
    if not math.isfinite(t.max_growth):
        raise ContractError("target.max_growth must be finite")
    for pat in t.protected:
        if not isinstance(pat, str) or not pat or pat not in t.text:
            raise ContractError(f"protected pattern {pat!r} does not match the baseline")
    if not (0 < suite.train_ratio < 1 and 0 < suite.val_ratio < 1 - suite.train_ratio):
        raise ContractError('invalid split ratios')
    if any(not e.id.strip() or not normalize_request(e.request) for e in suite.examples):
        raise ContractError('empty id or request')
    ids = [e.id for e in suite.examples]
    if len(set(ids)) != len(ids):
        raise ContractError("duplicate example ids")
    for e in suite.examples:
        if e.gold not in suite.cards:
            raise ContractError(f"example {e.id}: gold {e.gold!r} is not a declared label")
    validate_variants(suite.required_variants, suite.examples)
    if not suite.alternatives:
        raise ContractError("declare at least one fixed handwritten alternative")
    for name, text in suite.alternatives.items():
        if not text.strip():
            raise ContractError(f"alternative {name!r} is empty")


def make_splits(suite: Suite) -> Splits:
    """Deterministic group-aware split; duplicates of one request share a group."""
    # Group by explicit group, else by normalized request, so a repeated task
    # can never straddle train and test even when it lacks a session id.
    norm_group: dict[str, str] = {}
    evs = []
    for e in suite.examples:
        key = e.group or norm_group.setdefault(normalize_request(e.request), f"req:{e.id}")
        evs.append(EvalExample(task_input=e.id, expected_behavior=e.gold, source="suite", group=key))
    ds = split_examples(evs, suite.train_ratio, suite.val_ratio, seed=suite.seed)
    by_id = {e.id: e for e in suite.examples}
    splits = Splits(*[[by_id[x.task_input] for x in part] for part in (ds.train, ds.val, ds.holdout)])
    assert_disjoint(splits)
    for name in ("train", "val", "test"):
        if not getattr(splits, name):
            raise ContractError(f"{name} split is empty; add more independent groups")
    return splits


def assert_disjoint(splits: Splits) -> None:
    parts = {"train": splits.train, "val": splits.val, "test": splits.test}
    seen_group: dict[str, str] = {}
    seen_req: dict[str, str] = {}
    request_groups: dict[str, str] = {}
    for name, part in parts.items():
        for e in part:
            request = normalize_request(e.request)
            # Even in a single partition, scoring the same request under
            # multiple groups manufactures independent permutation pairs.
            if request_groups.setdefault(request, e.group) != e.group:
                raise ContractError('group leak: normalized request has conflicting groups')
            for key, seen in ((e.group_key, seen_group), (request, seen_req)):
                prev = seen.setdefault(key, name)
                if prev != name:
                    raise ContractError(f"split leak: {key!r} in both {prev} and {name}")