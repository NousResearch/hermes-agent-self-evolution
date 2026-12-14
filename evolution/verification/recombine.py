"""Propose Python repair variants without importing or executing any input."""
import ast
from itertools import combinations


def _values(source):
    # AST columns are UTF-8 bytes. Use actual byte positions for non-ASCII files.
    lines = source.encode().split(b'\n')
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line) + 1)
    values = {}
    def record(key, value):
        start = offsets[value.lineno - 1] + value.col_offset
        end = offsets[value.end_lineno - 1] + value.end_col_offset
        values.setdefault(key, []).append((start, end))

    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                record(target.id, node.value)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for call in ast.walk(node):
                if not isinstance(call, ast.Call) or not call.args:
                    continue
                arg = call.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    record(f'{node.name}:{ast.unparse(call.func)}:0', arg)
    return values


def proposals(base: str, current: str, donor: str, *, limit: int):
    """Yield (restored names, source) for stale values in a modified donor.

    Try single restores in source order, then a joint restore. The limit bounds
    attempts, not just successes. Results are untrusted proposals, not patches
    approved for use. Run independent checks in isolation before comparison.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError('positive attempt limit required')
    if base == donor or current == donor:
        return
    if any('\r' in s for s in (base, current, donor)):
        raise ValueError('normalize newlines to LF first')
    old, live, patch = map(_values, (base, current, donor))
    original, latest, data = map(str.encode, (base, current, donor))
    stale = []
    for name, spans in patch.items():
        if len(live.get(name, [])) != 1 or name not in old:
            continue
        replacement = latest[slice(*live[name][0])]
        if ':' not in name and (len(spans) != 1 or len(old[name]) != 1):
            continue
        # A call can occur more than once. Require exactly one unchanged
        # argument across both versions, never align by occurrence number.
        old_values = {original[a:b] for a, b in old[name]}
        matches = [(a, b) for a, b in spans if data[a:b] in old_values]
        if len(matches) == 1:
            start, end = matches[0]
            if data[start:end] != replacement:
                stale.append((name, start, end, replacement))
    stale.sort(key=lambda item: item[1])
    for size in sorted({1, len(stale)} - {0}):
        for group in combinations(stale, size):
            if not limit:
                return
            limit -= 1
            result = data
            for _, start, end, replacement in reversed(group):
                result = result[:start] + replacement + result[end:]
            if result == latest:
                continue
            text = result.decode()
            try:
                compile(text, '<proposal>', 'exec', dont_inherit=True)
            except SyntaxError:
                continue
            yield tuple(item[0] for item in group), text