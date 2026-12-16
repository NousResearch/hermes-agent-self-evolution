"""Locate likely serialization and compatibility checks without importing targets."""

import ast


def sites(source, module, symbol):
    """List direct named-import call sites. Hints only, not binding or reach proof."""
    tree = ast.parse(source)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    scopes = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    bindings = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and not node.level and node.module == module:
            scope = parents[node]
            while not isinstance(scope, scopes):
                scope = parents[scope]
            bindings.update((scope, alias.asname or alias.name)
                            for alias in node.names if alias.name == symbol)
    found = []
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            continue
        parent = parents[call]
        role = ("comparison" if isinstance(parent, ast.Compare) else
                "interpolation" if isinstance(parent, ast.FormattedValue) else "other")
        owner = None
        while True:
            if isinstance(parent, scopes):
                owner = owner or getattr(parent, "name", "<module>")
                if (parent, call.func.id) in bindings:
                    found.append((call.lineno, owner, role))
                    break
            if parent not in parents:
                break
            parent = parents[parent]
    return sorted(found)
