"""Labelled routing queries with explicit no-skill labels and split integrity."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from evolution.routing.catalog import SkillCatalog

SPLITS = ("train", "dev", "test")
KINDS = ("positive", "hard_negative", "no_skill")
_WORD = re.compile(r"[a-z0-9]+")


def normalize(text: str) -> str:
    return " ".join(_WORD.findall(text.lower()))


@dataclass
class RoutingExample:
    """One user request. ``expected`` None means: load no skill (abstain).

    kind:
      positive       - a skill clearly applies.
      hard_negative  - deliberately sits near a *decoy* skill's vocabulary; the
                       correct answer is ``expected`` (a sibling) or None.
      no_skill       - generic request that should load nothing.
    """

    id: str
    query: str
    expected: Optional[str]
    split: str = "test"
    kind: str = "positive"
    decoy: Optional[str] = None
    source: str = "golden"
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RoutingExample":
        # Validate structure and label types before any coercion, membership test or
        # hashing downstream, so malformed rows raise ValueError (CLI exit 2) instead
        # of TypeError. null expected/decoy stays a valid abstain label.
        if not isinstance(d, dict):
            raise ValueError(f"row must be a JSON object, got {type(d).__name__}")
        for key in ("expected", "decoy"):
            value = d.get(key)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{key} must be a string or null, got {type(value).__name__}")
        for key, default in (("split", "test"), ("kind", "positive")):
            value = d.get(key, default)
            if not isinstance(value, str):
                raise ValueError(f"{key} must be a string, got {type(value).__name__}")
        return cls(
            id=str(d["id"]), query=str(d["query"]), expected=d.get("expected"),
            split=d.get("split", "test"), kind=d.get("kind", "positive"),
            decoy=d.get("decoy"), source=d.get("source", "golden"), notes=d.get("notes", ""),
        )


@dataclass
class RoutingDataset:
    examples: list[RoutingExample] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> "RoutingDataset":
        out = []
        for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    out.append(RoutingExample.from_dict(json.loads(line)))
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"{path}:{n}: bad routing example: {exc}") from exc
        return cls(out)

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("".join(json.dumps(e.to_dict(), ensure_ascii=False) + "\n" for e in self.examples))

    def split(self, name: str) -> "RoutingDataset":
        return RoutingDataset([e for e in self.examples if e.split == name])

    def digest(self) -> str:
        """Content hash; gates pin this so a test split can't be silently edited."""
        # Leakage detection normalizes text; a replay pin must not. Selectors see
        # literal queries, and seeded shuffles depend on the original row order.
        rows = [e.to_dict() for e in self.examples]
        payload = json.dumps(rows, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


@dataclass
class IntegrityReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    counts: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, "counts": self.counts}


def _check_near_duplicates(by_split, splits, threshold, rep):
    """Exact Jaccard prefix join; preserve the original nested-loop error order."""
    rows = {s: [(e, _tokens(e.query)) for e in by_split[s]] for s in splits}
    freq = Counter(t for group in rows.values() for _, tokens in group for t in tokens)

    def prefix(tokens):
        # A qualifying pair's first shared token must leave a suffix (including
        # itself) large enough for all matches. Divide as in verification to
        # avoid a ceil(threshold * n) rounding error at an exact boundary.
        n = len(tokens)
        for i, t in enumerate(sorted(tokens, key=lambda t: (freq[t], t))):
            if (n - i) / n < threshold:
                break
            yield t

    for j, a in enumerate(splits):
        for b in splits[j + 1:]:
            postings = defaultdict(list)
            for k, (_, ty) in enumerate(rows[b]):
                for t in prefix(ty):
                    postings[t].append(k)
            for x, tx in rows[a]:
                if not tx:
                    continue
                # At threshold zero even disjoint nonempty sets qualify.
                candidates = (sorted({k for t in prefix(tx) for k in postings.get(t, ())})
                              if threshold > 0 else range(len(rows[b])))
                for k in candidates:
                    y, ty = rows[b][k]
                    if (ty and len(tx & ty) / len(tx | ty) >= threshold
                            and normalize(x.query) != normalize(y.query)):
                        rep.errors.append(f"near-duplicate across splits: {x.id}({a}) ~ {y.id}({b})")


def check_integrity(
    dataset: RoutingDataset,
    catalog: Optional[SkillCatalog] = None,
    near_dup_jaccard: float = 0.8,
    blind: bool = True,
) -> IntegrityReport:
    """Split integrity + label validity + (optional) blinding checks.

    Errors: duplicate ids, unknown split/kind, label not in catalog, kind/label
    contradictions, exact or near-duplicate queries across splits.
    Blinding (positives only; error when ``blind``): a query that literally contains a skill
    name, or whose content words are mostly copied from the expected skill's
    description, measures string matching rather than routing.
    """
    rep = IntegrityReport()
    names = catalog.names if catalog is not None else frozenset()
    ids: set[str] = set()
    by_split: dict[str, list[RoutingExample]] = {}
    for e in dataset.examples:
        if e.id in ids:
            rep.errors.append(f"duplicate id {e.id}")
        ids.add(e.id)
        if e.split not in SPLITS:
            rep.errors.append(f"{e.id}: unknown split {e.split!r}")
        if e.kind not in KINDS:
            rep.errors.append(f"{e.id}: unknown kind {e.kind!r}")
        if e.kind == "no_skill" and e.expected is not None:
            rep.errors.append(f"{e.id}: no_skill example must have expected=null")
        if e.kind == "positive" and e.expected is None:
            rep.errors.append(f"{e.id}: positive example needs an expected skill")
        if e.kind == "hard_negative" and not e.decoy:
            rep.errors.append(f"{e.id}: hard_negative needs a decoy skill")
        if e.decoy is not None and e.decoy == e.expected:
            rep.errors.append(f"{e.id}: decoy equals expected")
        if catalog is not None:
            for label, what in ((e.expected, "expected"), (e.decoy, "decoy")):
                if label is not None and label not in names:
                    rep.errors.append(f"{e.id}: {what} skill {label!r} not in catalog")
        by_split.setdefault(e.split, []).append(e)

    # Cross-split leakage.
    seen: dict[str, tuple[str, str]] = {}
    for e in dataset.examples:
        key = normalize(e.query)
        if key in seen and seen[key][1] != e.split:
            rep.errors.append(f"{e.id}: identical query also in split {seen[key][1]} ({seen[key][0]})")
        seen.setdefault(key, (e.id, e.split))
    splits = sorted(by_split)
    if len(splits) > 1:
        _check_near_duplicates(by_split, splits, near_dup_jaccard, rep)

    if catalog is not None:
        stop = {"a", "an", "the", "to", "and", "or", "of", "for", "in", "on", "my", "me", "i", "it", "with", "via", "from", "is", "this", "that", "can", "you"}
        name_patterns = [(name, re.compile(rf"(?<![a-z0-9]){re.escape(normalize(name))}(?![a-z0-9])"))
                         for name in names if len(name) > 3]
        overlaps = []
        for e in dataset.examples:
            if e.kind != "positive":
                continue  # hard negatives may name a decoy/sibling on purpose
            q = normalize(e.query)
            for name, pattern in name_patterns:
                if pattern.search(q):
                    msg = f"{e.id}: query names skill {name!r} verbatim (unblinded)"
                    (rep.errors if blind else rep.warnings).append(msg)
            if e.expected and e.expected in names:
                qt = _tokens(e.query) - stop
                dt = _tokens(catalog.get(e.expected).description) - stop
                ov = len(qt & dt) / max(1, len(qt))
                overlaps.append(ov)
                if ov > 0.5:
                    msg = f"{e.id}: {ov:.0%} of query words copied from expected description"
                    (rep.errors if blind else rep.warnings).append(msg)
        rep.counts["mean_description_overlap"] = round(sum(overlaps) / max(1, len(overlaps)), 4)

    rep.counts.update({
        "examples": len(dataset.examples),
        **{f"split_{s}": len(v) for s, v in sorted(by_split.items())},
        **{f"kind_{k}": sum(1 for e in dataset.examples if e.kind == k) for k in KINDS},
    })
    if catalog is not None:
        covered = {e.expected for e in dataset.examples if e.expected and e.split == "test"}
        missing = sorted(set(catalog.names) - covered)
        rep.counts["test_skill_coverage"] = f"{len(covered)}/{len(catalog.names)}"
        if missing:
            rep.warnings.append(f"{len(missing)} skills have no test positive: {', '.join(missing[:10])}")
    return rep


def examples_from_events(events: Iterable[dict], source: str = "sessiondb") -> list[RoutingExample]:
    """Session signals -> *reviewable* examples (salvaged from #207).

    Only explicit corrections (``/skill`` typed by the user) and explicit
    no-skill signals become labels; everything else is skipped, never guessed.
    A bare ``/`` or ``/ `` is ignored instead of crashing.
    """
    out = []
    for i, ev in enumerate(events):
        query = ev.get("query") or ev.get("user_message")
        if not query:
            continue
        expected = ev.get("manual_skill")
        cmd = (ev.get("manual_command") or "").strip()
        if not expected and cmd.startswith("/"):
            parts = cmd[1:].split()
            expected = parts[0] if parts else None
        if expected:
            out.append(RoutingExample(id=f"{source}-{i}", query=query, expected=expected, split="train",
                                      kind="positive", source=source, notes="manual correction; review before use"))
        elif ev.get("should_load_skill") is False:
            out.append(RoutingExample(id=f"{source}-{i}", query=query, expected=None, split="train",
                                      kind="no_skill", source=source, notes="explicit no-skill signal"))
    return out