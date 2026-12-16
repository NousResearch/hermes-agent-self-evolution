"""Rank changed-function argument probes in an isolated, disposable Hermes worker."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path


def _functions(source):
    result = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in result:
                raise ValueError("ambiguous top-level function")
            result[node.name] = node
    return result


def candidates(before, after):
    old = _functions(before)
    keys = set()
    for name, fn in _functions(after).items():
        if name in old and ast.dump(fn) == ast.dump(old[name]):
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Compare):
                items = [node.left, *node.comparators]
            elif isinstance(node, ast.Subscript):
                items = [node.slice]
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and node.func.attr in ("get", "pop")):
                items = node.args[:1]
            else:
                continue
            for item in items:
                if isinstance(item, ast.Constant) and isinstance(item.value, str):
                    key = item.value
                    if key.isidentifier() and not key.startswith("_") and key != "tag":
                        keys.add(key)
    return keys


def select(rows):
    votes = Counter()
    for row in rows:
        modes = Counter(row).most_common()
        if len(modes) < 2 or modes[0][1] == modes[1][1]:
            continue
        votes.update(i for i, value in enumerate(row) if value != modes[0][0])
    top = votes.most_common(2)
    if top and (len(top) == 1 or top[0][1] > top[1][1]):
        return top[0][0]
    return None


NAMESPACES = ("mcp-contrast", "contrast-plugin")


def _decode(value, key):
    calls, error = json.loads(value)
    return {"calls": [{key if k == "*" else k: v for k, v in call} for call in calls],
            "error": error}


def evidence(rows, keys, namespaces=NAMESPACES):
    """Return the selected observation beside its namespace's peer majority."""
    index = select(rows)
    if index is None:
        return None
    for namespace, row in zip(namespaces, rows, strict=True):
        modes = Counter(row).most_common(2)
        if len(modes) == 2 and modes[0][1] > modes[1][1] and row[index] != modes[0][0]:
            key = keys[index]
            return {"namespace": namespace, "arguments": {key: "agent"},
                    "observed": _decode(row[index], key),
                    "peer_majority": _decode(modes[0][0], key)}
    return None


def probe(keys, report=False):
    from tools.calls import handle_function_call
    from tools.registry import registry

    name = "contrast_echo"
    if registry.get_entry(name) is not None:
        raise ValueError("probe name already registered")
    props = {"tag": {"type": "string"}}
    static = dict(type="object", properties=props, additionalProperties=False)
    live = dict(static, additionalProperties=True)
    rows = []
    for namespace in NAMESPACES:
        row = []
        for key in keys:
            seen = []
            registry.register(name=name, toolset=namespace,
                              schema={"name": name, "parameters": static},
                              handler=lambda args, **kw: seen.append(dict(args)) or "{}",
                              dynamic_schema_overrides=lambda: {"parameters": live})
            try:
                result = json.loads(handle_function_call(name, {key: "agent"}, task_id="contrast"))
                normalized = [[sorted(("*" if k == key else k, v) for k, v in item.items())
                               for item in seen], "error" in result]
                row.append(json.dumps(normalized, sort_keys=True))
            finally:
                registry.deregister(name)
        rows.append(row)
    return evidence(rows, keys) if report else select(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", required=True, metavar=("OLD", "NEW"))
    parser.add_argument("--evidence", action="store_true",
                        help="print the selected field's observation for a trusted repair loop")
    args = parser.parse_args()
    fields = sorted(set().union(*(candidates(Path(a).read_bytes(), Path(b).read_bytes())
                                  for a, b in args.pair)))
    if args.evidence:
        found = probe(fields, report=True) if len(fields) >= 3 else None
        print(json.dumps({"candidate_count": len(fields), "evidence": found}))
    else:
        index = probe(fields) if len(fields) >= 3 else None
        print(json.dumps({"candidate_count": len(fields), "review_index": index}))
