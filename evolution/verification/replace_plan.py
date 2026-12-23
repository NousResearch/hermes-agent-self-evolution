"""Derive edit footprints for exact, unique, single-line search-replace. Never edits a file."""

from .interaction_plan import _rows, plan

MAX_TEXTS = 64  # per line; more possibilities than this are treated as unknown


def footprints(text, edits, *, filename):
    """Return ``(sites, edit rows)`` for :func:`plan`; sites are line numbers.

    Track every text each line can hold under any subset of the earlier edits. An edit's
    guard is the lines whose anchor count can vary; it can write a line that may hold the
    anchor exactly once. An anchor that could be absent makes the edit unknown, because
    the real tool then tries looser matching. Everything after an unknown edit is unknown.
    """
    if not isinstance(text, str):
        raise ValueError("expected text as a string")
    for row in _rows(edits, {"id", "old", "new"}, "edits"):
        if not isinstance(row["old"], str) or not isinstance(row["new"], str) or not row["old"].strip():
            raise ValueError("expected old as nonblank text and new as text")
        if row["old"] == row["new"]:
            raise ValueError("old and new are identical")
    lines = [{line} for line in text.split("\n")]
    sites = [str(i + 1) for i in range(len(lines))]
    rows = []
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("expected a nonempty filename")
    # Whole-file validation (e.g. duplicate TOML keys) can change whether an
    # unrelated line may be written. Opt in only known plain-text targets.
    known = filename.lower().endswith((".txt", ".md")) and "\r" not in text
    for row in edits:
        old, new = row["old"], row["new"]
        known = known and not any(c in old + new for c in "\n\r\\")
        if known:
            counts = [{v.count(old) for v in texts} for texts in lines]
            known = sum(map(min, counts)) >= 1
        if known:
            rows.append({"id": row["id"], "reads": [],
                         "guard": [s for s, c in zip(sites, counts) if len(c) > 1],
                         "writes": [s for s, c in zip(sites, counts) if 1 in c]})
            lines = [texts | {v.replace(old, new) for v in texts if v.count(old) == 1} for texts in lines]
            known = max(map(len, lines)) <= MAX_TEXTS
        else:
            rows.append({"id": row["id"], "reads": "unknown", "writes": "unknown", "guard": "unknown"})
    return sites, rows


def replace_plan(*, filename, text, edits, requirements):
    """Plan builds for ordered search-replace edits; requirements read line numbers of ``text``."""
    sites, rows = footprints(text, edits, filename=filename)
    return plan(sites=sites, edits=rows, requirements=requirements)
