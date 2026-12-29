"""Evaluation dataset generation for hermes-agent-self-evolution.

Sources:
A) Synthetic generation — LLM reads a skill/tool/prompt and generates test cases
B) SessionDB mining — extract real usage patterns and score with LLM-as-judge
C) Golden sets — hand-curated JSONL files (native or structured input/expected/judge)

Offline CLI: ``python -m evolution.core.dataset_builder audit|compare-sampling PATH``
"""

from array import array
from collections import Counter, defaultdict
import json
import math
import random
import re
from pathlib import Path
from dataclasses import dataclass, field, replace
from typing import Optional

from evolution.core.config import EvolutionConfig


@dataclass
class EvalExample:
    """A single evaluation example."""
    task_input: str  # What the user asks
    expected_behavior: str  # Rubric — what a good response looks like
    difficulty: str = "medium"  # easy, medium, hard
    category: str = "general"  # Category for stratified eval
    source: str = "synthetic"  # synthetic, sessiondb, golden
    # Examples sharing a group (e.g. turns mined from one conversation) are
    # always placed in the same split, so near-duplicates can't leak from
    # train into holdout. Empty = the example is its own group.
    group: str = ""
    # Stable identifier and skill association for curated (golden) cases.
    case_id: str = ""
    skill: str = ""

    def to_dict(self) -> dict:
        d = {
            "task_input": self.task_input,
            "expected_behavior": self.expected_behavior,
            "difficulty": self.difficulty,
            "category": self.category,
            "source": self.source,
        }
        for key in ("group", "case_id", "skill"):
            if getattr(self, key):
                d[key] = getattr(self, key)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "EvalExample":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class EvalDataset:
    """Train/val/holdout split of evaluation examples."""
    train: list[EvalExample] = field(default_factory=list)
    val: list[EvalExample] = field(default_factory=list)
    holdout: list[EvalExample] = field(default_factory=list)

    @property
    def all_examples(self) -> list[EvalExample]:
        return self.train + self.val + self.holdout

    def save(self, path: Path):
        """Save dataset splits to JSONL files."""
        path.mkdir(parents=True, exist_ok=True)
        for split_name, split_data in [("train", self.train), ("val", self.val), ("holdout", self.holdout)]:
            with open(path / f"{split_name}.jsonl", "w", encoding="utf-8") as f:
                for ex in split_data:
                    f.write(json.dumps(ex.to_dict()) + "\n")

    @classmethod
    def load(cls, path: Path) -> "EvalDataset":
        """Load dataset splits from JSONL files."""
        dataset = cls()
        for split_name in ["train", "val", "holdout"]:
            split_file = path / f"{split_name}.jsonl"
            if split_file.exists():
                examples = []
                with open(split_file, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            examples.append(EvalExample.from_dict(json.loads(line)))
                setattr(dataset, split_name, examples)
        return dataset

    def to_dspy_examples(self, split: str = "train") -> list["dspy.Example"]:
        """Convert a split to DSPy Example objects."""
        data = getattr(self, split)
        return [
            dspy.Example(
                task_input=ex.task_input,
                expected_behavior=ex.expected_behavior,
            ).with_inputs("task_input")
            for ex in data
        ]


def split_examples(
    examples: list[EvalExample],
    train_ratio: float = 0.5,
    val_ratio: float = 0.25,
    seed: int = 0,
) -> EvalDataset:
    """Deterministic, group-aware train/val/holdout split.

    Examples with the same ``group`` always land in the same split. Groups are
    shuffled with ``seed`` (never the global RNG), the first three groups seed
    train/val/holdout so each is non-empty whenever there are at least three
    groups, and every remaining group goes to the split furthest below its
    target size — so ungrouped data hits the requested ratios closely.
    """
    groups: dict[str, list[EvalExample]] = {}
    for i, ex in enumerate(examples):
        key = f"group:{ex.group}" if ex.group else f"__example_{i}"
        groups.setdefault(key, []).append(ex)

    ordered = [groups[k] for k in sorted(groups)]
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=len, reverse=True)  # place big groups while there is room

    dataset = EvalDataset()
    splits = (dataset.train, dataset.val, dataset.holdout)
    n = len(examples)
    holdout_ratio = max(0.0, 1.0 - train_ratio - val_ratio)
    targets = (n * train_ratio, n * val_ratio, n * holdout_ratio)
    for split, group in zip(splits, ordered[:3]):
        split.extend(group)
    for group in ordered[3:]:
        idx = max(range(3), key=lambda i: (targets[i] - len(splits[i]), -i))
        splits[idx].extend(group)
    return dataset


_CASE_LIST_KEYS = ("test_cases", "cases", "examples", "items", "data")


def _looks_like_case(value) -> bool:
    return isinstance(value, dict) and ("task_input" in value or "expected_behavior" in value)


def _cases_from_value(value) -> Optional[list]:
    """Unwrap one decoded JSON value into a list of raw cases, or None."""
    if isinstance(value, list):
        # A bare list counts only if it holds objects (or is empty), so a list
        # of tags or a "[easy]" bracket in prose is never mistaken for cases.
        return value if not value or any(isinstance(c, dict) for c in value) else None
    if not isinstance(value, dict):
        return None
    if _looks_like_case(value):  # a single case (common when num_cases=1)
        return [value]
    for key in _CASE_LIST_KEYS:  # named keys win over incidental lists
        if isinstance(value.get(key), list):
            return value[key]
    for v in value.values():  # otherwise only a list that actually holds cases
        if isinstance(v, list) and any(_looks_like_case(c) for c in v):
            return v
    return None


def _extract_json_array(text: str) -> Optional[list]:
    """Pull a JSON array of test cases out of free-form LLM output.

    Handles clean JSON, ```json fences, prose before/after the JSON, wrapper
    objects such as {"tags": [...], "test_cases": [...]} (named case keys take
    precedence over unrelated lists) and a bare single-case object.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    decoder = json.JSONDecoder()
    skip_until = 0
    for i, ch in enumerate(text):
        if i < skip_until or ch not in "[{":
            continue
        try:
            value, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        cases = _cases_from_value(value)
        if cases is not None:
            return cases
        skip_until = end  # never re-read a list nested inside a rejected value
    return None


def _as_text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


# ---------------------------------------------------------------------------
# Structured (golden) cases
# ---------------------------------------------------------------------------

VALID_DIFFICULTIES = ("easy", "medium", "hard")


class GoldenCaseError(ValueError):
    """A golden dataset row is malformed; message names the file and line."""


def _render_value(value) -> str:
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _render_rubric(value, title: str) -> str:
    """Render a structured expected/judge object as reviewable rubric text.

    Nothing is dropped: must_include/must_avoid/criteria become bullet lists and
    every other key is kept as ``key: value`` so exact targets (severity,
    impact_score, counts) survive conversion.
    """
    if isinstance(value, str):
        return f"{title}: {value.strip()}"
    if isinstance(value, list):
        return "\n".join([f"{title}:"] + [f"- {_render_value(v)}" for v in value])
    lines = [f"{title}:"]
    labels = {"must_include": "Must include", "must_avoid": "Must avoid", "criteria": "Criteria"}
    for key, item in value.items():
        if key in labels and isinstance(item, list):
            lines.append(f"{labels[key]}:")
            lines.extend(f"  - {_render_value(v)}" for v in item)
        else:
            lines.append(f"- {key}: {_render_value(item)}")
    return "\n".join(lines)


def _nonempty(value) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    return isinstance(value, (dict, list)) and bool(value)


def normalize_case(row, where: str = "row") -> EvalExample:
    """Convert one golden row into an EvalExample, or raise GoldenCaseError.

    Accepts the native shape (task_input/expected_behavior) and the structured
    case shape used by curated suites: ``{"id", "skill", "category", "input",
    "expected", "judge", "difficulty"?, "group"?}`` where input/expected/judge
    may be strings or JSON objects.
    """
    if not isinstance(row, dict):
        raise GoldenCaseError(f"{where}: expected a JSON object, got {type(row).__name__}")

    task = row.get("task_input", row.get("input"))
    if not _nonempty(task):
        raise GoldenCaseError(f"{where}: missing task_input/input")
    task_text = task.strip() if isinstance(task, str) else json.dumps(task, ensure_ascii=False)

    expected = row.get("expected_behavior", row.get("expected"))
    judge = row.get("judge")
    for name, value in (("expected", expected), ("judge", judge)):
        if value is not None and not isinstance(value, (str, dict, list)):
            raise GoldenCaseError(f"{where}: {name} must be a string, object or list")
    if not _nonempty(expected) and not _nonempty(judge):
        raise GoldenCaseError(f"{where}: missing expected_behavior/expected/judge")
    if isinstance(expected, dict):
        inc = {str(v).strip().lower() for v in expected.get("must_include") or [] if isinstance(v, str)}
        avoid = {str(v).strip().lower() for v in expected.get("must_avoid") or [] if isinstance(v, str)}
        both = sorted(inc & avoid)
        if both:
            raise GoldenCaseError(f"{where}: must_include and must_avoid contradict: {both}")

    # Rendering "Expected: ..." would hide the prefix from the metric gate.
    if isinstance(expected, str) and expected.lstrip().startswith(("exact:", "json:")):
        if _nonempty(judge):
            raise GoldenCaseError(f"{where}: separate exact: or json: answers from judge criteria")
        judge = None
    if isinstance(expected, str) and judge is None:
        rubric = expected.strip()
    else:
        parts = []
        if _nonempty(expected):
            parts.append(_render_rubric(expected, "Expected"))
        if _nonempty(judge):
            parts.append(_render_rubric(judge, "Judge"))
        rubric = "\n\n".join(parts)

    def text_field(name: str, default: str = "") -> str:
        value = row.get(name)
        if value is None:
            return default
        if not isinstance(value, str):
            raise GoldenCaseError(f"{where}: {name} must be a string")
        return value.strip() or default

    difficulty = text_field("difficulty", "medium").lower()
    if difficulty not in VALID_DIFFICULTIES:
        raise GoldenCaseError(f"{where}: difficulty must be one of {VALID_DIFFICULTIES}, got {difficulty!r}")
    category = text_field("category")
    if not category and isinstance(expected, dict) and isinstance(expected.get("category"), str):
        category = expected["category"].strip()
    return EvalExample(
        task_input=task_text,
        expected_behavior=rubric,
        difficulty=difficulty,
        category=category or "general",
        source=text_field("source", "golden"),
        group=text_field("group"),
        case_id=text_field("id") or text_field("case_id"),
        skill=text_field("skill"),
    )


def _read_jsonl(path: Path) -> list[tuple[int, object]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append((lineno, json.loads(line)))
            except json.JSONDecodeError as e:
                raise GoldenCaseError(f"{path}:{lineno}: invalid JSON ({e.msg})") from None
    return rows


# ---------------------------------------------------------------------------
# Similarity, leakage and diversity
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"\w+", re.UNICODE)
NEAR_DUPLICATE = 0.9
EXPECTED_BEHAVIOR_MIN_TOKENS = 4
LEAKAGE_WARNING_KINDS = frozenset({
    "near_duplicate",
    "duplicate_expected_behavior",
    "near_duplicate_expected_behavior",
})
_UNSET = object()


def task_vote_key(text: str) -> str:
    """Identity used by skill optimization, including punctuation-only tasks."""
    return " ".join(re.findall(r"\w+", text.casefold())) or text.strip()


def _repeated_tasks(dataset: EvalDataset) -> list[dict]:
    first = {}
    repeats = []
    for split in ("train", "val", "holdout"):
        for index, row in enumerate(getattr(dataset, split), 1):
            origin = first.setdefault(task_vote_key(row.task_input), (split, index))
            if origin != (split, index):
                repeats.append({"first_split": origin[0], "first": origin[1], "split": split, "repeat": index})
    return repeats


def _norm(text: str) -> str:
    return " ".join(_TOKEN.findall(text.lower()))


def _tokens(text: str) -> frozenset:
    return frozenset(_TOKEN.findall(text.lower()))


def _similarity(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _near_pairs(tokens: list[frozenset], threshold: float):
    """Exact Jaccard join via prefix filtering (Xiao et al., WWW 2008, Lemma 1)."""
    if not 0 <= threshold <= 1:
        raise ValueError("similarity threshold must be in [0, 1]")
    frequency = Counter(word for row in tokens for word in row)
    index = defaultdict(list)
    for i, row in enumerate(tokens):
        # The first common token must leave room for >= threshold * len(row)
        # shared tokens in BOTH sets. Round down conservatively at float ties.
        required = math.ceil(math.nextafter(threshold * len(row), 0.0))
        size = len(row) - required + 1
        prefix = sorted(row, key=lambda w: (frequency[w], w))[:size] or [None]
        candidates = sorted({j for w in prefix for j in index[w]}) if threshold else range(i)
        for j in candidates:
            score = _similarity(tokens[j], row)
            if score >= threshold:
                yield j, i, score
        for word in prefix:
            index[word].append(i)


def _case_references(examples):
    ids = {ex.case_id: i for i, ex in enumerate(examples) if len(ex.case_id) >= 4}
    if ids:
        pattern = re.compile(r"(?<![\w-])(" + "|".join(map(re.escape, sorted(ids, key=len, reverse=True))) + r")(?![\w-])")
        for j, ex in enumerate(examples):
            for m in pattern.finditer(ex.task_input):
                if ids[m.group(1)] != j:
                    yield ids[m.group(1)], j


def link_related(examples: list[EvalExample], threshold: Optional[float] = NEAR_DUPLICATE) -> list[EvalExample]:
    """Return copies whose ``group`` ties together cases that would leak.

    Cases are linked (union-find) when they share an explicit group, have the
    same normalized input, are near-duplicates (token Jaccard >= threshold), or
    one case's input mentions another case's id (e.g. a review case that cites
    the rule case it depends on). Linked cases get one shared group so
    ``split_examples`` keeps them in a single split. Pass None to skip fuzzy links.
    """
    n = len(examples)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    first: dict[tuple, int] = {}
    for i, ex in enumerate(examples):
        for key in ((("g", ex.group),) if ex.group else ()) + (("t", _norm(ex.task_input)),):
            if key in first:
                union(first[key], i)
            else:
                first[key] = i
    if threshold is not None:
        toks = [_tokens(ex.task_input) for ex in examples]
        for i, j, _ in _near_pairs(toks, threshold):
            union(i, j)
    for i, j in _case_references(examples):
        union(i, j)

    members: dict[int, list[int]] = {}
    for i in range(n):
        members.setdefault(find(i), []).append(i)
    reserved = {ex.group for ex in examples if ex.group}
    names = {}
    out = []
    for i, ex in enumerate(examples):
        root = find(i)
        if len(members[root]) > 1:
            # A bridge row may join two different explicit groups. Give the
            # whole connected component the same identity, even across sources.
            if root not in names:
                explicit = {examples[j].group for j in members[root] if examples[j].group}
                name = f"linked:{root}"
                while name in reserved:
                    name += ":"
                names[root] = next(iter(explicit)) if len(explicit) == 1 else name
            out.append(replace(ex, group=names[root]))
        else:
            out.append(ex)
    return out


def _cross_split_matches(named, threshold):
    normalized = [_norm(ex.task_input) for _, ex in named]
    toks = [frozenset(text.split()) for text in normalized]
    for i, j, sim in _near_pairs(toks, threshold):
        if named[i][0] != named[j][0] and normalized[i] != normalized[j]:
            yield i, j, sim


def split_overlap_counts(dataset: EvalDataset) -> dict[str, int]:
    """Count near-matching pairs without storing findings or emitting task text."""
    named = [(s, ex) for s in ("train", "val", "holdout") for ex in getattr(dataset, s)]
    counts = {"train/val": 0, "train/holdout": 0, "val/holdout": 0}
    for i, j, _ in _cross_split_matches(named, NEAR_DUPLICATE):
        counts[f"{named[i][0]}/{named[j][0]}"] += 1
    return counts


def _expected_behavior_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return str(value)


def _norm_expected(value) -> str:
    return " ".join(_TOKEN.findall(_expected_behavior_text(value).casefold()))


def _cross_split_expected_matches(named, threshold: float, min_tokens: int):
    """Yield exact and near-duplicate cross-split expected_behavior matches."""
    if isinstance(min_tokens, bool) or not isinstance(min_tokens, int) or min_tokens < 1:
        raise ValueError("min_expected_tokens must be a positive integer")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError("expected similarity threshold must be in [0, 1]")

    groups: dict[str, list[int]] = {}
    for idx, (_, ex) in enumerate(named):
        norm = _norm_expected(ex.expected_behavior)
        if len(frozenset(norm.split())) < min_tokens:
            continue
        groups.setdefault(norm, []).append(idx)

    for idxs in groups.values():
        first = idxs[0]
        first_split = named[first][0]
        for idx in idxs[1:]:
            if named[idx][0] != first_split:
                yield "duplicate_expected_behavior", first, idx, 1.0

    unique_norms = list(groups)
    unique_toks = [frozenset(norm.split()) for norm in unique_norms]
    near_matches = []
    for u, v, sim in _near_pairs(unique_toks, threshold):
        for i in groups[unique_norms[u]]:
            for j in groups[unique_norms[v]]:
                if named[i][0] != named[j][0]:
                    lo, hi = (i, j) if i < j else (j, i)
                    near_matches.append((lo, hi, sim))
    for i, j, sim in sorted(near_matches):
        yield "near_duplicate_expected_behavior", i, j, sim


def audit_leakage(
    dataset: EvalDataset,
    threshold: Optional[float] = NEAR_DUPLICATE,
    *,
    expected_threshold: Optional[float] = _UNSET,
    min_expected_tokens: int = EXPECTED_BEHAVIOR_MIN_TOKENS,
) -> list[dict]:
    """List cross-split leaks: shared ids/groups, inputs, and expected_behavior rubrics.

    ``kind`` is one of duplicate_id, shared_group, duplicate_input, case_reference (errors)
    or near_duplicate, duplicate_expected_behavior, near_duplicate_expected_behavior
    (warnings: shared rubrics or lexical overlap are not proof of leakage on their own).
    Pass threshold=None for hard errors only, without running similarity or rubric checks.
    """
    named = [(s, ex) for s in ("train", "val", "holdout") for ex in getattr(dataset, s)]
    # Keep match values local: the CLI prints findings even on validation failure.
    starts = {"train": 0, "val": len(dataset.train), "holdout": len(dataset.train) + len(dataset.val)}

    def location(i: int) -> str:
        split = named[i][0]
        return f"{split}:{i - starts[split] + 1}"

    findings = []
    seen: dict[tuple, int] = {}
    for i, (split, ex) in enumerate(named):
        keys = [("duplicate_input", _norm(ex.task_input))]
        if ex.case_id:
            keys.append(("duplicate_id", ex.case_id))
        if ex.group:
            keys.append(("shared_group", ex.group))
        for key in keys:
            first = seen.setdefault(key, i)
            other = named[first][0]
            if other != split:
                findings.append({"kind": key[0], "key": f"{location(first)} / {location(i)}",
                                 "splits": sorted({other, split})})
    for i, j in _case_references([ex for _, ex in named]):
        if named[i][0] != named[j][0]:
            findings.append({"kind": "case_reference", "key": f"{location(i)} / {location(j)}",
                             "splits": sorted((named[i][0], named[j][0]))})
    if threshold is not None:
        for i, j, sim in _cross_split_matches(named, threshold):
            findings.append({"kind": "near_duplicate", "key": f"{location(i)} / {location(j)}",
                             "splits": sorted({named[i][0], named[j][0]}), "similarity": round(sim, 3)})
    resolved_expected = threshold if expected_threshold is _UNSET else expected_threshold
    if resolved_expected is not None:
        for kind, i, j, sim in _cross_split_expected_matches(named, resolved_expected, min_expected_tokens):
            findings.append({"kind": kind, "key": f"{location(i)} / {location(j)}",
                             "splits": sorted({named[i][0], named[j][0]}), "similarity": round(sim, 3)})
    return findings


def leakage_errors(findings: list[dict], *, fail_on_expected: bool = False) -> list[dict]:
    warnings = LEAKAGE_WARNING_KINDS
    if fail_on_expected:
        warnings = warnings - {"duplicate_expected_behavior", "near_duplicate_expected_behavior"}
    return [f for f in findings if f["kind"] not in warnings]


def dedupe_near_duplicates(examples: list[EvalExample], threshold: float = NEAR_DUPLICATE) -> list[EvalExample]:
    """Keep the first example of every near-duplicate cluster (order preserving)."""
    kept: list[tuple[frozenset, EvalExample]] = []
    for ex in examples:
        t = _tokens(ex.task_input)
        if all(_similarity(t, k) < threshold for k, _ in kept):
            kept.append((t, ex))
    return [ex for _, ex in kept]


def diversity_report(examples: list[EvalExample]) -> dict:
    """Cheap, model-free diversity metrics for a set of cases."""
    return _diversity_report(examples, _pair_distance(examples))


def _pair_distance(examples, *, reuse=False):
    tokens = {ex.task_input: _tokens(ex.task_input) for ex in examples}
    # At most 256 * 255 / 2 doubles per comparison. Larger pools still reuse tokens.
    if not reuse or len(examples) > 256:
        return lambda a, b: 1 - _similarity(tokens[a.task_input], tokens[b.task_input])

    indices = {text: i for i, text in enumerate(tokens)}
    table = [array("d", [-1.0]) * i for i in range(len(tokens))]

    def distance(a, b):
        i, j = indices[a.task_input], indices[b.task_input]
        if i == j:
            return 0.0
        if i < j:
            i, j = j, i
        if table[i][j] < 0:
            table[i][j] = 1 - _similarity(tokens[a.task_input], tokens[b.task_input])
        return table[i][j]

    return distance


def _diversity_report(examples, distance):
    n = len(examples)
    cats: dict[str, int] = {}
    for ex in examples:
        cats[ex.category] = cats.get(ex.category, 0) + 1
    entropy = -sum((c / n) * math.log(c / n) for c in cats.values()) if n else 0.0
    norm_entropy = entropy / math.log(len(cats)) if len(cats) > 1 else 0.0
    dists = [distance(examples[i], examples[j]) for i in range(n) for j in range(i + 1, n)]
    return {
        "n": n,
        "categories": len(cats),
        "category_entropy": round(norm_entropy, 4),
        "difficulties": sorted({ex.difficulty for ex in examples}),
        "mean_pairwise_distance": round(sum(dists) / len(dists), 4) if dists else 0.0,
        "min_pairwise_distance": round(min(dists), 4) if dists else 0.0,
        "near_duplicate_pairs": sum(d <= 1 - NEAR_DUPLICATE for d in dists),
    }


def select_diverse(examples: list[EvalExample], k: int, seed: int = 0) -> list[EvalExample]:
    """Seeded, category-stratified max-min selection of ``k`` examples.

    Categories are visited round-robin (in a seed-shuffled order) and, within a
    category, the candidate farthest (token Jaccard) from everything already
    picked wins; ties fall back to the seed-shuffled order. Deterministic for a
    given seed and uses its own RNG, never the global one. This is the seeded
    alternative to model-generated randomness proposed in issue #44.
    """
    if k <= 0 or not examples:
        return []
    return _select_diverse(examples, k, seed, _pair_distance(examples))


def _select_diverse(examples, k, seed, distance):
    rng = random.Random(seed)
    order = list(range(len(examples)))
    rng.shuffle(order)
    buckets: dict[str, list[int]] = {}
    for i in order:
        buckets.setdefault(examples[i].category, []).append(i)
    cat_order = list(buckets)
    chosen: list[int] = []
    min_dist = {i: 1.0 for i in order}
    while len(chosen) < min(k, len(examples)):
        for cat in cat_order:
            if len(chosen) >= k or not buckets[cat]:
                continue
            best = max(buckets[cat], key=lambda i: min_dist[i])  # first max wins: seeded tie-break
            buckets[cat].remove(best)
            chosen.append(best)
            for i in min_dist:
                min_dist[i] = min(min_dist[i], distance(examples[i], examples[best]))
    return [examples[i] for i in chosen]


def compare_sampling(examples: list[EvalExample], k: int, trials: int = 50) -> dict:
    """Average diversity of ``select_diverse`` vs uniform ``random.sample`` over seeds."""
    k = min(k, len(examples))
    keys = ("categories", "category_entropy", "mean_pairwise_distance", "min_pairwise_distance", "near_duplicate_pairs")

    def avg(reports):
        return {key: round(sum(r[key] for r in reports) / len(reports), 4) for key in keys}

    distance = _pair_distance(examples if k > 0 else [], reuse=trials > 1)
    diverse = [_diversity_report(_select_diverse(examples, k, seed, distance), distance) for seed in range(trials)]
    baseline = [_diversity_report(random.Random(seed).sample(examples, k), distance) for seed in range(trials)]
    return {"k": k, "trials": trials, "pool": len(examples), "diverse": avg(diverse), "random": avg(baseline)}


# ---------------------------------------------------------------------------
# Golden loader
# ---------------------------------------------------------------------------

class GoldenDatasetLoader:
    """Load hand-curated evaluation datasets from JSONL files."""

    @staticmethod
    def read_examples(path: Path, skill: Optional[str] = None, allow_empty: bool = False) -> list[EvalExample]:
        """Read and validate every row of one golden JSONL file."""
        examples = []
        ids: dict[str, int] = {}
        for lineno, row in _read_jsonl(path):
            ex = normalize_case(row, f"{path}:{lineno}")
            if ex.case_id:
                if ex.case_id in ids:
                    raise GoldenCaseError(f"{path}:{lineno}: duplicate id {ex.case_id!r} (first on line {ids[ex.case_id]})")
                ids[ex.case_id] = lineno
            if skill and ex.skill and ex.skill != skill:
                raise GoldenCaseError(f"{path}:{lineno}: case is for skill {ex.skill!r}, not {skill!r}")
            examples.append(ex)
        if not examples and not allow_empty:
            raise GoldenCaseError(f"{path}: no cases")
        return examples

    @staticmethod
    def load(path: Path, skill: Optional[str] = None, seed: int = 0, strict: bool = True,
             *, require_complete_splits: bool = False) -> EvalDataset:
        """Load a golden dataset. If no splits exist, auto-split the single file.

        Single files are split group-aware after linking related cases, so
        duplicates and cross-referencing cases never straddle train/holdout.
        Pre-split directories are audited; with ``strict`` any hard leak
        (shared id/group, case reference or identical input across splits) raises.
        """
        path = Path(path)
        names = ("train", "val", "holdout")
        if require_complete_splits and path.is_dir():
            # Even a dangling split symlink signals a saved assignment. Never
            # replace it with a different split reconstructed from golden.jsonl.
            files = {f"{name}.jsonl" for name in names}
            saved = files.intersection(p.name for p in path.iterdir())
            if saved and saved != files:
                missing = ", ".join(sorted(files - saved))
                raise GoldenCaseError(f"Incomplete current split directory: missing {missing}")
            use_splits = bool(saved)
        else:
            use_splits = path.is_dir() and (path / "train.jsonl").exists()
        if use_splits:
            dataset = EvalDataset()
            for name in names:
                split_file = path / f"{name}.jsonl"
                if require_complete_splits or split_file.exists():
                    setattr(dataset, name, GoldenDatasetLoader.read_examples(split_file, skill, allow_empty=True))
            errors = audit_leakage(dataset, threshold=None)
            if strict and errors:
                raise GoldenCaseError(f"{path}: train/val/holdout leak: {errors[:3]}")
            # Preserve assignments. Reconstruct hard dependencies for paired
            # inference; lexical overlap across fixed splits remains advisory.
            if not errors:
                linked = iter(link_related(dataset.all_examples, threshold=None))
                for split in (dataset.train, dataset.val, dataset.holdout):
                    split[:] = [next(linked) for _ in split]
            return dataset

        golden_file = path if path.suffix == ".jsonl" else path / "golden.jsonl"
        if not golden_file.exists():
            raise FileNotFoundError(f"No golden dataset found at {golden_file}")
        examples = link_related(GoldenDatasetLoader.read_examples(golden_file, skill))
        return split_examples(examples, seed=seed)


def _previous_exposure(dataset: EvalDataset, previous: Path, skill: Optional[str]) -> list[dict]:
    """Compare the holdout to actual past development rows, never a reconstructed split."""
    def keys(row):
        yield "task", task_vote_key(row.task_input)
        if row.case_id:
            yield "id", row.case_id
        # link_related generates these from row positions, not durable identities.
        if row.group and not re.fullmatch(r"linked:[0-9]+:*", row.group):
            yield "group", row.group

    seen = {}
    for split in ("train", "val"):
        path = previous / f"{split}.jsonl"
        rows = GoldenDatasetLoader.read_examples(path, skill, allow_empty=True)
        for index, row in enumerate(rows, 1):
            for key in keys(row):
                seen.setdefault(key, f"{split}:{index}")
    if not seen or not dataset.holdout:
        raise GoldenCaseError("History audit needs previous development rows and a current holdout")
    return [{"holdout": i, "previous": seen[key], "kind": key[0]}
            for i, row in enumerate(dataset.holdout, 1) for key in keys(row) if key in seen]


def _main(argv: Optional[list[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m evolution.core.dataset_builder",
                                     description="Validate golden datasets offline.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="validate, split, and report leakage/diversity")
    a.add_argument("path", type=Path)
    a.add_argument("--skill")
    a.add_argument("--previous", type=Path, action="append", help="check holdout against a saved train/val directory")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument(
        "--expected-threshold",
        type=float,
        default=NEAR_DUPLICATE,
        help="Jaccard threshold for cross-split expected_behavior overlap (default: 0.9)",
    )
    a.add_argument(
        "--min-expected-tokens",
        type=int,
        default=EXPECTED_BEHAVIOR_MIN_TOKENS,
        help="minimum distinct tokens in expected_behavior to check for cross-split overlap (default: 4)",
    )
    a.add_argument(
        "--fail-on-expected-leak",
        action="store_true",
        help="exit nonzero when cross-split expected_behavior overlap is found",
    )
    c = sub.add_parser("compare-sampling", help="seeded diverse selection vs random baseline")
    c.add_argument("path", type=Path)
    c.add_argument("--k", type=int, default=12)
    c.add_argument("--trials", type=int, default=50)
    args = parser.parse_args(argv)

    histories = getattr(args, "previous", None) or []
    try:
        if len(histories) > 1:
            raise GoldenCaseError("Use --previous once per audit; run separately for each history")
        dataset = GoldenDatasetLoader.load(args.path, getattr(args, "skill", None),
                                           seed=getattr(args, "seed", 0),
                                           require_complete_splits=bool(histories))
        if histories:
            exposure = _previous_exposure(dataset, histories[0], args.skill)
        if args.cmd == "audit":
            findings = audit_leakage(
                dataset,
                expected_threshold=args.expected_threshold,
                min_expected_tokens=args.min_expected_tokens,
            )
    except (GoldenCaseError, ValueError, OSError) as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 1
    if args.cmd == "compare-sampling":
        print(json.dumps(compare_sampling(dataset.all_examples, args.k, args.trials), indent=2))
        return 0
    repeats = _repeated_tasks(dataset)
    report = {
        "ok": not leakage_errors(findings, fail_on_expected=args.fail_on_expected_leak) and not repeats,
        "repeated_tasks": repeats,
        "splits": {s: len(getattr(dataset, s)) for s in ("train", "val", "holdout")},
        "linked_groups": len({ex.group for ex in dataset.all_examples if ex.group}),
        "diversity": diversity_report(dataset.all_examples),
        "leakage": findings,
    }
    if histories:
        report["previous_exposure"] = exposure
        report["ok"] = report["ok"] and not exposure
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(_main())


# Only the library API uses DSPy. Keep the signature and its import below the
# offline CLI exit so audit and compare-sampling need only the standard library.
import dspy  # noqa: E402


from evolution.core.models import BudgetedLM, TrackedChainOfThought  # noqa: E402


class SyntheticDatasetError(ValueError):
    """The generator answered, but its output cannot form an evaluation dataset."""


class SyntheticDatasetBuilder:
    """Generate evaluation datasets using a strong LLM.

    Reads the target artifact (skill file, tool description, etc.)
    and generates realistic (task_input, expected_behavior) pairs.
    """

    class GenerateTestCases(dspy.Signature):
        """Generate realistic evaluation test cases for an agent skill or tool.

        Given the full text of a skill/tool description, generate diverse test cases
        that would exercise different aspects of the skill. Each test case should include:
        - A realistic task_input (what a user would actually ask)
        - An expected_behavior rubric (what a good response should contain/do, NOT exact text)
        - A difficulty level (easy, medium, hard)
        - A category (what aspect of the skill this tests)
        - A group string shared by variants of the same source scenario, not by
          unrelated tasks in the same category. Use an empty string for standalone cases.
        """
        artifact_text: str = dspy.InputField(desc="The full text of the skill/tool/prompt being tested")
        artifact_type: str = dspy.InputField(desc="Type: 'skill', 'tool_description', or 'prompt_section'")
        num_cases: int = dspy.InputField(desc="Number of test cases to generate")
        test_cases: str = dspy.OutputField(desc="JSON array of test cases, each with: task_input, expected_behavior, difficulty, category, group")

    def __init__(self, config: EvolutionConfig, *, lm=None):
        self.config = config
        self.lm = lm
        self.generator = TrackedChainOfThought(self.GenerateTestCases)

    def generate(
        self,
        artifact_text: str,
        artifact_type: str = "skill",
        num_cases: Optional[int] = None,
    ) -> EvalDataset:
        """Generate a full eval dataset with train/val/holdout splits."""

        n = num_cases or self.config.eval_dataset_size

        # Configure DSPy to use the judge model for generation
        lm = self.lm if self.lm is not None else dspy.LM(self.config.judge_model)

        with dspy.context(lm=lm):
            result = self.generator(
                artifact_text=artifact_text,
                artifact_type=artifact_type,
                num_cases=n,
            )

        def invalid_cases(message):
            error = SyntheticDatasetError(message)
            if isinstance(lm, BudgetedLM):
                lm.budget.record_failure(lm.role, error)
            return error

        cases_raw = _extract_json_array(result.test_cases)
        if cases_raw is None:
            raise invalid_cases("Could not parse test cases from LLM output")

        examples = []
        for c in cases_raw:
            if not isinstance(c, dict):
                continue
            task_input = _as_text(c.get("task_input"))
            expected = _as_text(c.get("expected_behavior"))
            if not task_input or not expected:
                continue
            if c.get("group") is not None and not isinstance(c["group"], str):
                raise invalid_cases("Synthetic case group must be a string")
            difficulty = _as_text(c.get("difficulty")).lower()
            examples.append(EvalExample(
                task_input=task_input,
                expected_behavior=expected,
                difficulty=difficulty if difficulty in ("easy", "medium", "hard") else "medium",
                category=_as_text(c.get("category")) or "general",
                source="synthetic",
                group=_as_text(c.get("group")),
            ))
        if not examples:
            raise invalid_cases("LLM returned no usable test cases (each needs task_input and expected_behavior)")
        # Generators collapse onto near-identical scenarios; keep the first of
        # each near-duplicate cluster so one scenario can't sit in train and
        # holdout at once.
        # A discarded duplicate can connect two declared families. Link first,
        # keeping legacy ungrouped output on the original split path.
        if any(ex.group for ex in examples):
            examples = link_related(examples)
        examples = dedupe_near_duplicates(examples)

        return split_examples(examples, self.config.train_ratio, self.config.val_ratio)
