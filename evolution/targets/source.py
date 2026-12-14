"""Read-only extraction of target text from hermes-agent source via AST.

Supports ``NAME = {"description": "...", ...}`` (tool schemas, also nested
under ``"function"``) and ``NAME = "..."`` string constants (prompt sections).
Source is parsed, never imported or executed. Write-back is deliberately not
provided: this lane emits candidate text for review, not source edits.
"""

from __future__ import annotations

import ast
from pathlib import Path


class SourceError(ValueError):
    pass


def _literal_text(node: ast.AST) -> str | None:
    try:
        value = ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError):
        return None
    return value if isinstance(value, str) else None


def _description(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Dict):
        return None
    for k, v in zip(node.keys, node.values):
        key = k.value if isinstance(k, ast.Constant) else None
        if key == "description":
            return _literal_text(v)
        if key == "function":
            found = _description(v)
            if found is not None:
                return found
    return None


def extract_text(path: Path, symbol: str) -> str:
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else (
            [node.target] if isinstance(node, ast.AnnAssign) and node.value is not None else [])
        if not any(isinstance(t, ast.Name) and t.id == symbol for t in targets):
            continue
        text = _literal_text(node.value)
        if text is None:
            text = _description(node.value)
        if text is None:
            raise SourceError(f"{symbol} in {path} is neither a string constant nor a schema with a literal description")
        return text
    raise SourceError(f"{symbol} not found at module level in {path}")
