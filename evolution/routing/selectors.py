"""Selectors map (query, catalog) -> Decision.

A decision is one of three things, and they are never conflated:
  * a skill in the catalog      -> ``selected=name``
  * an explicit abstention      -> ``selected=None, abstained=True``
  * an unknown/hallucinated name -> ``selected=None, unknown=raw``  (always wrong)

#207 collapsed the third case into the second, so a model that invented skill
names scored as perfectly abstaining on no-skill queries.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional, Protocol

from evolution.routing.catalog import SkillCatalog
from evolution.routing.dataset import RoutingDataset

ABSTAIN_TOKENS = {"none", "no skill", "no_skill", "null", "abstain", "n/a", "no"}
_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Decision:
    selected: Optional[str]
    abstained: bool = False
    unknown: Optional[str] = None
    scores: tuple = field(default=(), compare=False)  # top-k (name, score)

    # Forwarding wrappers can hide the selector type, but not the returned evidence.
    replayed: bool = field(default=False, compare=False, repr=False, kw_only=True)

    @property
    def outcome_label(self) -> str:
        if self.unknown is not None:
            return "UNKNOWN"
        return self.selected if self.selected is not None else "NONE"


class Selector(Protocol):
    def __call__(self, query: str, catalog: SkillCatalog) -> Decision: ...


def parse_selection(raw: object, catalog: SkillCatalog) -> Decision:
    """Strict parser for free-text selector output (e.g. from an LLM).

    Accepts the exact name, optionally wrapped in quotes/backticks or prefixed
    with ``/``. Case-insensitive match only when unambiguous. Anything else is
    UNKNOWN, including an empty string, a bare ``/`` and multi-name answers.
    """
    text = "" if raw is None else str(raw).strip()
    text = text.strip("`'\" \t\n.")
    if text.lower() in ABSTAIN_TOKENS:
        return Decision(None, abstained=True)
    if text.startswith("/"):
        text = text[1:].strip()
    if not text:
        return Decision(None, unknown=str(raw))
    if text in catalog.names:
        return Decision(text)
    folded = [n for n in catalog.names if n.lower() == text.lower()]
    if len(folded) == 1:
        return Decision(folded[0])
    return Decision(None, unknown=str(raw))


def _stem(tok: str) -> str:
    for suf in ("ings", "ing", "ers", "ies", "ed", "es", "er", "s"):
        if len(tok) > len(suf) + 3 and tok.endswith(suf):
            return tok[: -len(suf)] + ("y" if suf == "ies" else "")
    return tok


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _WORD.findall(text.lower()) if t not in _STOP]


_STOP = set("a an the to and or of for in on my me i it with via from is this that can you your be "
            "please need want help some all any what how do does use using into out up get".split())


class LexicalSelector:
    """Deterministic BM25 router with calibrated abstention.

    ``fields`` controls what the router can see: ``name``, ``description``,
    ``category``, ``body``. Hermes' real router sees only name+description; the
    others exist for ablations. Abstains when the top score is below
    ``threshold`` or the relative margin to the runner-up is below ``margin``.
    """

    def __init__(self, fields=("name", "description"), threshold: float = 0.0,
                 margin: float = 0.0, k1: float = 1.2, b: float = 0.75):
        self.fields = tuple(fields)
        self.threshold = threshold
        self.margin = margin
        self.k1, self.b = k1, b
        self._cache = {}
        self._last = None
        # Local to this selector: never retain queries in a process-wide cache.
        self._terms = {}

    def _tokens(self, text):
        if len(text) > 512:
            return tokenize(text)
        terms = self._terms.get(text)
        if terms is None:
            terms = tokenize(text)
            if len(self._terms) >= 512:
                self._terms.clear()
            self._terms[text] = terms
        return terms

    def __getstate__(self):
        return {**vars(self), '_terms': {}}

    def __setstate__(self, state):
        # Older pickles contain five-field indexes and no term cache.
        self.__dict__.update(state, _terms={}, _cache={}, _last=None)

    def _index(self, catalog: SkillCatalog):
        # A grading batch reuses one frozen catalog. Avoid hashing every entry.
        last = self._last
        if last is not None and last[0] is catalog and last[1] == self.fields:
            return last[2]
        key = (catalog, self.fields)
        index = self._cache.get(key)
        if index is None:
            names, lengths = [], []
            postings = {}
            for i, e in enumerate(catalog.entries):
                parts = []
                if "name" in self.fields:
                    parts.append(e.name.replace("-", " "))
                if "description" in self.fields:
                    parts.append(e.description)
                if "category" in self.fields:
                    parts.append(e.category.replace("-", " "))
                if "body" in self.fields:
                    parts.append(e.body)
                tokens = self._tokens(" ".join(parts))
                names.append(e.name)
                lengths.append(len(tokens))
                for term, count in Counter(tokens).items():
                    postings.setdefault(term, []).append((i, count))
            n = len(names)
            avg = sum(lengths) / max(1, n)
            idf = {t: math.log(1 + (n - len(rows) + 0.5) / (len(rows) + 0.5))
                   for t, rows in postings.items()}
            index = names, lengths, postings, idf, avg, sorted(names)[:3]
            if len(self._cache) >= 16:
                self._cache.clear()
            self._cache[key] = index
        self._last = catalog, self.fields, index
        return index

    def _rank(self, query, catalog, *, partial):
        names, lengths, postings, idf, avg, first = self._index(catalog)
        scores = {} if partial else [0.0] * len(names)
        # Preserve per-document addition order, including duplicate terms.
        for t in self._tokens(query):
            for i, f in postings.get(t, ()):
                dl = lengths[i]
                if partial and i not in scores:
                    scores[i] = 0.0
                scores[i] += idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / avg))
        if partial:
            # Positive contributions only: the first three alphabetical names
            # suffice to fill any vacant places with zero-score ties.
            out = [(names[i], value) for i, value in scores.items()]
            if len(out) < 3:
                seen = {name for name, _ in out}
                out.extend((name, 0.0) for name in first if name not in seen)
        else:
            out = list(zip(names, scores))
        out.sort(key=lambda x: (-x[1], x[0]))
        return out

    def scores(self, query: str, catalog: SkillCatalog) -> list[tuple[str, float]]:
        return self._rank(query, catalog, partial=False)

    def __call__(self, query: str, catalog: SkillCatalog) -> Decision:
        if type(self) is LexicalSelector and self.k1 == 1.2 and self.b == 0.75:
            return self.decide(self._rank(query, catalog, partial=True))
        return self.decide(self.scores(query, catalog))

    def decide(self, ranked):
        top = tuple((n, round(s, 4)) for n, s in ranked[:3])
        if not ranked or ranked[0][1] <= 0:
            return Decision(None, abstained=True, scores=top)
        best, s1 = ranked[0]
        s2 = ranked[1][1] if len(ranked) > 1 else 0.0
        if s1 < self.threshold or (s1 - s2) / s1 < self.margin:
            return Decision(None, abstained=True, scores=top)
        return Decision(best, scores=top)


def parse_prediction_row(line: str) -> dict:
    """Reject conflicting fields before JSON decoding can discard evidence."""
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key in prediction")
        return obj

    row = json.loads(line, object_pairs_hook=unique)
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object per prediction")
    return row


class PredictionsSelector:
    """Replay recorded raw outputs (JSONL: {"id"| "query", "output"}) offline.

    Lets any external router (an LLM run elsewhere) be scored here with the
    strict parser and no network access. A query with no recorded output is
    UNKNOWN, not an abstention.

    Rows may also say what they answered, in the fields ``routing.order`` records:
    ``dataset``, ``catalog``, ``arm``, ``model`` and ``requested``. ``replay`` checks them.
    """

    def __init__(self, rows: dict[str, str]):
        self.rows = rows
        self._id_outputs: dict[str, dict[str, str]] = {}
        self._saved: dict[tuple[str, str], dict] = {}  # ("id" or "query", value) -> loaded row

    @classmethod
    def load(cls, path: Path, examples=()) -> "PredictionsSelector":
        by_id = {e.id: e.query for e in examples}
        counts = Counter(by_id.values())
        replay = cls({})
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = parse_prediction_row(line)
            if "id" in d:
                query = by_id[d["id"]]
                outputs = replay._id_outputs.setdefault(query, {})
                if d.get("query", query) != query or d["id"] in outputs:
                    raise ValueError("duplicate or inconsistent prediction")
                outputs[d["id"]] = d["output"]
                replay._saved["id", d["id"]] = d
                if counts[query] > 1:
                    continue
            else:
                query = d["query"]
                if counts[query] > 1:
                    raise ValueError("ambiguous prediction for repeated query: supply an id")
            # Keep direct selector(query, catalog) calls working for unique queries.
            if query in replay.rows:
                raise ValueError("duplicate or inconsistent prediction")
            replay.rows[query] = d["output"]
            if "id" not in d:
                replay._saved["query", query] = d
        return replay

    def provenance(self, examples, catalog: SkillCatalog) -> dict:
        """Refuse scored rows recorded for other requests, another listing, or mixed arms or models."""
        from evolution.routing.shortlist import trace_model

        keys = [("id", e.id) if e.query in self._id_outputs else ("query", e.query) for e in examples]
        rows = [self._saved[k] for k in keys if k in self._saved]
        report = {}
        for name, now in (("dataset", RoutingDataset(list(examples)).digest()), ("catalog", catalog.digest())):
            report[f"{name}_bound"] = bound = any(name in row for row in rows)
            if bound and any(row.get(name) != now for row in rows):
                raise ValueError(f"predictions were not all recorded for this {name} ({now})")
        arms = [row.get("arm") for row in rows]
        if any(arm != arms[0] for arm in arms):
            raise ValueError("predictions mix experimental arms")
        return dict(report, arm=arms[0] if arms else None, model=trace_model(rows))

    def replay(self, examples, catalog: SkillCatalog) -> list[Decision]:
        """Match saved outputs to requests even when the same text occurs twice."""
        self.provenance(examples, catalog)
        # load(path) can receive query-only predictions before seeing the dataset.
        seen = set()
        decisions = []
        for example in examples:
            query = example.query
            if query in self.rows and query not in self._id_outputs:
                if query in seen:
                    raise ValueError("ambiguous prediction for repeated query: supply an id")
                seen.add(query)
            decisions.append(self._for_example(example, catalog))
        return decisions

    def _for_example(self, example, catalog: SkillCatalog) -> Decision:
        outputs = self._id_outputs.get(example.query)
        if outputs is None:
            return self(example.query, catalog)
        return self._recorded(outputs, example.id, catalog)

    def __call__(self, query: str, catalog: SkillCatalog) -> Decision:
        return self._recorded(self.rows, query, catalog)

    @staticmethod
    def _recorded(rows, key, catalog):
        if key not in rows:
            return Decision(None, unknown="<missing prediction>", replayed=True)
        return replace(parse_selection(rows[key], catalog), replayed=True)


def selection_prompt(query: str, catalog: SkillCatalog) -> str:
    return (
        "Pick the single skill whose description best matches the request, or answer NONE "
        "if no skill applies. Reply with the exact skill name only.\n\n"
        f"Skills:\n{catalog.listing()}\n\nRequest: {query}\nSkill:"
    )


def text_selector(complete: Callable[[str], str]) -> Selector:
    """Wrap any text-completion function (e.g. a DSPy/LiteLLM call made by the
    caller) into a strictly-parsed selector. No model is called here."""

    def select(query: str, catalog: SkillCatalog) -> Decision:
        return parse_selection(complete(selection_prompt(query, catalog)), catalog)

    return select


class RandomSelector:
    """Seeded chance baseline (negative control)."""

    def __init__(self, seed: int = 0, abstain_rate: float = 0.2):
        import random
        self.rng = random.Random(seed)
        self.abstain_rate = abstain_rate

    def __call__(self, query: str, catalog: SkillCatalog) -> Decision:
        if self.rng.random() < self.abstain_rate:
            return Decision(None, abstained=True)
        return Decision(self.rng.choice(sorted(catalog.names)))