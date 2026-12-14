"""Optional single-file pytest ordering for fast historical failure reproduction."""
import ast
from pathlib import Path


def pytest_addoption(parser):
    parser.addoption('--changed-first-from', type=Path, help='Previous test file for ordering only')


def _definitions(path):
    tree = ast.parse(path.read_bytes())
    definitions = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    definitions[node.name, method.name] = ast.dump(method)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            definitions[None, node.name] = ast.dump(node)
    return definitions


def pytest_collection_modifyitems(config, items):
    prior = config.getoption('changed_first_from')
    if prior is None or not items:
        return
    paths = {item.path for item in items}
    if len(paths) != 1:
        return
    try:
        before = _definitions(prior)
        after = _definitions(paths.pop())
    except (OSError, SyntaxError, ValueError, RecursionError):
        return
    changed = {key for key, value in after.items() if before.get(key) != value}

    def unchanged(item):
        cls = getattr(item, 'cls', None)
        return (getattr(cls, '__name__', None), getattr(item, 'originalname', None)) not in changed

    items.sort(key=unchanged)
