"""Objective grading for arXiv retrieval tasks, split by paper.

Salvaged from the arXiv verifier proposed in PR #150 and reworked:

* Facts come from a local paper list (normally parsed from an arXiv Atom
  response saved to disk), not from constants or live queries.
* Every paper lands in exactly one split, so a title lookup cannot train on
  a paper whose ID lookup is in the hidden set.
* Author grading requires the full name (or initials plus surname), so the
  surname "He" no longer matches the English word "he".
* Naming other known papers' IDs, titles, authors or years counts as hedging
  and earns no credit. Title answers must match in full.
* Grading uses only regex and normalization. It never calls a model or the
  network and never executes the graded text.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

KINDS = ("arxiv-id", "title", "first-author", "year")
ATOM = "{http://www.w3.org/2005/Atom}"
# A trailing full stop ends a sentence; only a digit after it extends the number.
ID_RE = re.compile(r"(?<!\d)(?<!\d\.)(\d{4}\.\d{4,5})(?:v\d+)?(?!\d|\.\d)")
YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
NEW_ID = re.compile(r"\d{4}\.\d{4,5}")


class VerificationError(ValueError):
    """Integrity failure. Callers must reject the run, not score it."""


@dataclass(frozen=True)
class Paper:
    arxiv_id: str
    title: str
    first_author: str
    year: int

    def check(self) -> None:
        if not NEW_ID.fullmatch(self.arxiv_id):
            raise VerificationError(f"unsupported arXiv id {self.arxiv_id!r}")
        if (not self.title.strip() or len(self.first_author.split()) < 2
                or len(_author_key(self.first_author).split()) < 2):
            raise VerificationError(f"incomplete metadata for {self.arxiv_id}")
        yymm = self.arxiv_id[:4]
        if 2000 + int(yymm[:2]) != self.year or not 1 <= int(yymm[2:]) <= 12:
            raise VerificationError(
                f"{self.arxiv_id}: year {self.year} disagrees with the YYMM prefix")


def parse_atom(data: bytes) -> list[Paper]:
    """Parse a saved arXiv Atom response. Rejects DTDs and entities."""
    if b"<!DOCTYPE" in data.upper() or b"<!ENTITY" in data.upper():
        raise VerificationError("Atom input must not declare a DTD or entities")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise VerificationError(f"invalid Atom XML: {exc}") from None
    papers = []
    for entry in root.findall(f"{ATOM}entry"):
        raw_id = (entry.findtext(f"{ATOM}id") or "").rstrip("/").rsplit("/", 1)[-1]
        author = entry.find(f"{ATOM}author/{ATOM}name")
        published = entry.findtext(f"{ATOM}published") or ""
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T.*", published) or author is None:
            raise VerificationError(f"entry {raw_id!r} lacks a date or author")
        papers.append(Paper(
            arxiv_id=re.sub(r"v\d+$", "", raw_id),
            title=" ".join((entry.findtext(f"{ATOM}title") or "").split()),
            first_author=" ".join((author.text or "").split()),
            year=int(published[:4]),
        ))
    return validate_papers(papers)


def validate_papers(papers) -> list[Paper]:
    out = [p if isinstance(p, Paper) else Paper(**p) for p in papers]
    for p in out:
        p.check()
    ids = [p.arxiv_id for p in out]
    titles = [title_key(p.title) for p in out]
    if not all(titles):
        raise VerificationError("title is empty after grading normalization")
    if len(set(ids)) != len(ids) or len(set(titles)) != len(titles):
        raise VerificationError("duplicate papers in fact list")
    if len(out) < 3:
        raise VerificationError("need at least three papers")
    return sorted(out, key=lambda p: p.arxiv_id)


def load_papers(path: Path) -> list[Paper]:
    path = Path(path)
    data = path.read_bytes()
    if data.lstrip().startswith(b"<"):
        return parse_atom(data)
    try:
        parsed = json.loads(data)
    except ValueError as exc:
        raise ValueError(f"invalid paper JSON in {path}: {exc}") from exc
    return validate_papers(parsed)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def title_key(text: str) -> str:
    """The same equivalence relation for fact validation, scoring and leak checks."""
    return normalize(text).replace(" ", "")


def task_id(paper_id: str, kind: str) -> str:
    return hashlib.sha256(f"{paper_id}\0{kind}".encode()).hexdigest()[:16]


def question(p: Paper, kind: str) -> str:
    if kind == "arxiv-id":
        return f'Find the arXiv ID of the paper titled "{p.title}".'
    if kind == "title":
        return f"What is the exact title of arXiv paper {p.arxiv_id}?"
    if kind == "first-author":
        return f'Who is the first author of the paper "{p.title}" (arXiv {p.arxiv_id})?'
    if kind == "year":
        return f"In which year was arXiv paper {p.arxiv_id} first submitted?"
    raise VerificationError(f"unknown kind {kind!r}")


def answer(p: Paper, kind: str) -> str:
    return {"arxiv-id": p.arxiv_id, "title": p.title,
            "first-author": p.first_author, "year": str(p.year)}[kind]


def tasks_for(papers) -> list[dict]:
    return [dict(id=task_id(p.arxiv_id, k), paper=p.arxiv_id, kind=k,
                 question=question(p, k), answer=answer(p, k))
            for p in papers for k in KINDS]


def split_by_paper(papers, *, seed: int, hidden_fraction: float = 1 / 3,
                   val_fraction: float = 0.2) -> dict[str, list[Paper]]:
    """Assign whole papers to train, val and hidden. Never shares a paper."""
    if not 0 < hidden_fraction < 1 or not 0 <= val_fraction < 1 - hidden_fraction:
        raise VerificationError("invalid split fractions")
    order = sorted(papers, key=lambda p: p.arxiv_id)
    random.Random(seed).shuffle(order)
    n = len(order)
    n_hidden = max(1, round(n * hidden_fraction))
    n_val = round(n * val_fraction)
    if n - n_hidden - n_val < 1:
        raise VerificationError("not enough papers for a disjoint split")
    split = {"hidden": order[:n_hidden], "val": order[n_hidden:n_hidden + n_val],
             "train": order[n_hidden + n_val:]}
    assert_disjoint({k: [p.arxiv_id for p in v] for k, v in split.items()})
    return split


def assert_disjoint(groups: dict[str, list[str]]) -> None:
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = set(groups[a]) & set(groups[b])
            if shared:
                raise VerificationError(f"paper leakage between {a} and {b}: {sorted(shared)}")


def _author_key(text: str) -> str:
    # Keep the established accent-insensitive Latin spelling without erasing
    # other scripts or their meaningful combining marks.
    chars = []
    latin = False
    for char in unicodedata.normalize("NFKD", text.casefold()):
        if unicodedata.category(char).startswith("M"):
            if not latin and chars and chars[-1] != " ":
                chars.append(char)
        else:
            latin = unicodedata.name(char, "").startswith("LATIN ")
            chars.append(char if char.isalnum() else " ")
    return " ".join(unicodedata.normalize("NFC", "".join(chars)).split())


def _name_forms(name: str) -> list[str]:
    parts = _author_key(name).split()
    if len(parts) < 2:
        raise VerificationError("incomplete normalized first author")
    first, last = parts[0], parts[-1]
    initials = " ".join(x[0] for x in parts[:-1])
    return [" ".join(parts), f"{first} {last}", f"{first[0]} {last}",
            f"{initials} {last}", f"{last} {first}"]


def _hedge(correct: bool, others: list[str], what: str, expected: str):
    if not correct:
        found = f" (response named {others[:3]})" if others else ""
        return 0.0, f"wrong or missing {what}; expected {expected!r}{found}"
    if others:
        return 0.0, f"correct {what} hedged with others {others[:3]}"
    return 1.0, f"correct {what}"


def grade(task: dict, output: str, universe) -> tuple[float, str]:
    """Return (binary correctness, feedback)."""
    return _grade(task, output, universe, {})


def _grade(task, output, universe, forms):
    if not isinstance(output, str) or not output.strip():
        return 0.0, "empty response"
    kind, expected = task["kind"], task["answer"]
    if kind == "arxiv-id":
        ids = set(ID_RE.findall(output))
        return _hedge(expected in ids, sorted(ids - {expected}), "arXiv id", expected)
    if kind == "year":
        years = set(YEAR_RE.findall(ID_RE.sub(" ", output)))
        return _hedge(expected in years, sorted(years - {expected}), "year", expected)
    if kind == "title":
        want = title_key(expected)
        # Permit hyphen/spacing variation, not a substring of an answer dump.
        ok = bool(want) and want == title_key(output)
        return _hedge(ok, [], "title", expected)
    if kind == "first-author":
        padded = f" {_author_key(output)} "

        def mentions(name):
            if name not in forms:
                forms[name] = _name_forms(name)
            return any(f" {form} " in padded for form in forms[name])

        extra = [p.first_author for p in universe if p.arxiv_id != task["paper"]
                 and mentions(p.first_author) and _author_key(p.first_author) != _author_key(expected)]
        return _hedge(mentions(expected), extra, "first author", expected)
    raise VerificationError(f"unknown kind {kind!r}")


def papers_json(papers) -> list[dict]:
    return [asdict(p) for p in papers]
