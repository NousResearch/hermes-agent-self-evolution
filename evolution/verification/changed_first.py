"""Optional pytest ordering that reproduces a likely failure sooner. It never drops a test."""
import argparse
import ast
import json
from pathlib import Path, PurePosixPath

import pytest


def _changed_line(text):
    path, _, span = text.rpartition(':')
    first, _, last = span.partition('-')
    try:
        first, last = int(first), int(last or first)
    except ValueError:
        first = last = 0
    if not path or not 1 <= first <= last:
        raise argparse.ArgumentTypeError(f'expected FILE:LINE or FILE:FIRST-LAST, got {text!r}')
    return str(PurePosixPath(path)), first, last


def pytest_addoption(parser):
    parser.addoption('--changed-first-from', type=Path, help='Previous test file for ordering only')
    parser.addoption('--changed-line', type=_changed_line, action='append', default=[], metavar='FILE:FIRST-LAST',
                     help='Changed source lines, numbered as in the line map; ordering only')
    parser.addoption('--changed-line-map', type=Path, help='JSON {node ID: [[source file, line], ...]}')


def _tiers(nodes, changed, lines=None):
    files = {node.split('::')[0] for node in nodes}
    named, spans = set(), {}
    for path, first, last in changed:
        source = PurePosixPath(path)
        same = [PurePosixPath(f) for f in files if PurePosixPath(f).name == f'test_{source.name}']
        near = [f for f in same if f.parent.name == source.parent.name]
        named.update(map(str, near or same))
        spans.setdefault(path, []).append((first, last))
    mapped = {node for node, hits in (lines or {}).items()
              if any(first <= line <= last for path, line in hits for first, last in spans.get(path, ()))}
    # Both signals, then the map alone, then the name alone, then everything else.
    return {node: 2 * (node not in mapped) + (node.split('::')[0] not in named) for node in nodes}


def rank(nodes, changed, lines=None):
    """Order node IDs for (file, first, last) source edits. Ties, and duplicates, keep their order."""
    nodes = list(nodes)
    nodes.sort(key=_tiers(nodes, changed, lines).__getitem__)
    return nodes


def _line_map(path):
    try:
        lines = json.loads(path.read_bytes())
        if all(type(name) is str and type(line) is int for hits in lines.values() for name, line in hits):
            return lines
    except (AttributeError, OSError, TypeError, ValueError, RecursionError):
        pass
    return None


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


@pytest.hookimpl(trylast=True)  # Rank only the tests left after built-in deselection.
def pytest_collection_modifyitems(config, items):
    changed = config.getoption('changed_line')
    if changed:
        lines = _line_map(config.getoption('changed_line_map'))
        nodes = {item.nodeid for item in items}
        if lines is not None and nodes.isdisjoint(lines):
            lines = None
        tiers = _tiers(nodes, changed, lines)
        items.sort(key=lambda item: tiers[item.nodeid])
        counts = [sum(tiers[item.nodeid] in group for item in items) for group in ((0, 1), (2,), (3,))]
        config._changed_first = ('changed-first: {} mapped, {} named, {} other'.format(*counts)
                                 + (' (no usable line map)' if lines is None else ''))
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


def pytest_report_collectionfinish(config):
    return getattr(config, '_changed_first', None)
