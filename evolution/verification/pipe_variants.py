"""Derive code-span and separator controls from trusted Markdown cell fixtures."""


def expand(cells):
    """Return proposed row -> cells checks. Empty means no supported seed."""
    if not isinstance(cells, (list, tuple)) or not cells:
        return {}
    cells = list(cells)
    targets = []
    for i, cell in enumerate(cells):
        if not isinstance(cell, str) or cell != cell.strip() or "\n" in cell or "\r" in cell:
            return {}
        if "`" not in cell:
            if "|" in cell.replace(r"\|", "") or "\\\\" in cell:
                return {}
            continue
        if cell.count("`") != 2 or not cell.startswith("`") or not cell.endswith("`"):
            return {}
        parts = cell[1:-1].split("|")
        if "\\" in cell or not all(part and part == part.strip() for part in parts):
            return {}
        if len(parts) > 1:
            targets.append((i, parts))

    panel = {}
    for i, parts in targets:
        code = "`" + " | ".join(parts) + "`"
        for replacement in ([code], parts):
            expected = cells[:i] + replacement + cells[i + 1:]
            panel["| " + " | ".join(expected) + " |"] = expected
    return panel
