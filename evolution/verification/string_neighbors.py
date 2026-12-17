"""Suggest synthetic inputs, not expected answers, from whitespace-sensitive edits."""
import ast
from collections import Counter
import re


_SPACE_METHODS = {"strip", "rstrip", "lstrip", "isspace", "split", "rsplit", "splitlines"}


def _signals(source):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Compare) and any(
            isinstance(term, ast.Constant) and isinstance(term.value, str)
            and term.value.isspace() for term in (node.left, *node.comparators)
        ):
            yield ast.dump(node)
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        method = node.func.attr
        if method in _SPACE_METHODS:
            yield ast.dump(node)
        elif (method in {"compile", "finditer", "match", "search", "sub", "fullmatch",
                          "startswith", "endswith"}
              and node.args and isinstance(node.args[0], ast.Constant)):
            pattern = node.args[0].value
            if isinstance(pattern, str) and (r"\s" in pattern or any(c.isspace() for c in pattern)):
                yield ast.dump(node)


def neighbors(before, after, seed, *, limit):
    """Yield a deterministic prefix of distinct edits; use only on synthetic text."""
    if type(limit) is not int or limit < 1:
        raise ValueError("expected a positive input limit")
    if Counter(_signals(before)) == Counter(_signals(after)):
        return
    seen = {seed}
    for variant in _variants(seed):
        if variant not in seen:
            seen.add(variant)
            yield variant
            if len(seen) > limit:
                return


def _variants(seed):
    spaces = (" ", "\t", "", "\u00a0", "\u3000", "\n", "\r\n")
    for space in spaces:
        yield re.sub(r"\s+", space, seed)
    for run in re.finditer(r"\s+|\S+", seed):
        start, end = run.span()
        if run[0].isspace():
            for space in spaces:
                yield seed[:start] + space + seed[end:]
        else:
            for pos in (start, end):
                for space in spaces:
                    if space:
                        yield seed[:pos] + space + seed[pos:]
